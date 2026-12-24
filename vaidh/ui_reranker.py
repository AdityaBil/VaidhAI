"""Reranker tab — clean summary KPIs and 3 focused sub-tabs."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from . import config
from .ui_common import format_dict_bullets, format_filters, humanize_label, load_json, section_header, short_hash


def _render_rank_card(title: str, items: list[dict]) -> str:
    rows_html = []
    for i, item in enumerate(items[:5], start=1):
        rank = item.get("rank", i)
        doc_id = html.escape(str(item.get("document_id", item.get("passage_id", "—"))))
        pid = str(item.get("passage_id", ""))
        suffix = html.escape(pid.split("#")[-1]) if "#" in pid else ""
        score = item.get("score")
        score_txt = f" · {score:.3f}" if isinstance(score, (int, float)) else ""
        label_txt = f" · {html.escape(str(item.get('label')))}" if item.get("label") is not None else ""
        rows_html.append(
            f"<div class='vaidh-rank-row'><strong>#{rank}</strong> {doc_id}"
            + (f" <span style='color:#64748B'>({suffix}{score_txt}{label_txt})</span>" if suffix or score_txt or label_txt else "")
            + "</div>"
        )
    return f"<div class='vaidh-rank-card'><h5>{html.escape(title)}</h5>{''.join(rows_html)}</div>"


def render() -> None:
    section_header(
        "Passage Reranker",
        "Pairwise L2 ranker over 7 features (zclean7) with 6-fold case-family CV.",
        badge="Task 3",
    )
    summary = load_json(config.RERANKER_DIR / "pairs_summary.json", "Checked-pair summary", "python scripts/03_make_checked_pairs.py")
    val = load_json(config.RERANKER_DIR / "validation_results.json", "Validation results", "python scripts/05_train_reranker.py")
    frozen = load_json(config.RERANKER_DIR / "freeze_manifest.json", "Frozen model manifest", "python scripts/05_train_reranker.py")
    public = load_json(config.RERANKER_DIR / "public_eval_results.json", "Public reranker evaluation", "python scripts/05_train_reranker.py")

    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Checked pairs", summary["rows"])
        c2.metric("Questions", summary["distinct_questions"])
        c3.metric("Hard negatives", summary["hard_negative_rows"])
        c4.metric("Train / val families", f"{summary['train_families']} / {summary['validation_families']}")

    st.write("")
    sub_pub, sub_val, sub_pairs = st.tabs(["Public comparison", "Validation & models", "Training pairs"])

    with sub_pub:
        if public:
            rows = [
                {"Method": humanize_label(method), "Recall@5": m["recall_at_5"], "MRR@5": m["mrr_at_5"]}
                for method, m in public["metrics"].items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

            pref_cfg = public["preferred_configuration"]
            pref_m = public["metrics"].get(pref_cfg, {})
            hyb_m = public["metrics"].get("hybrid_baseline", {})
            st.success(
                f"Validation selected **{humanize_label(pref_cfg)}** · "
                f"MRR@5: {hyb_m.get('mrr_at_5')} (Hybrid) → {pref_m.get('mrr_at_5')} · "
                f"Recall@5: {hyb_m.get('recall_at_5')} → {pref_m.get('recall_at_5')}"
            )
            st.caption("Public queries are never used for hyperparameter or model selection.")

            short_names = {
                "hybrid_baseline": "Hybrid",
                "full_with_hard_negatives": "With HN",
                "no_hard_negatives": "No HN",
            }
            per_q = []
            for pq in public["per_query"]:
                row = {"Query": pq["query_id"], "Pool": pq["pool_size"]}
                for m in pq["methods"]:
                    label = short_names.get(m, humanize_label(m))
                    row[f"{label} R@5"] = pq["methods"][m]["passage_score"]["recall_at_5"]
                    row[f"{label} MRR@5"] = pq["methods"][m]["passage_score"]["mrr_at_5"]
                per_q.append(row)
            st.dataframe(per_q, use_container_width=True, hide_index=True)

            qsel = st.selectbox("Compare top-5 ordering for query", [pq["query_id"] for pq in public["per_query"]], key="rr_qsel")
            pq = next(x for x in public["per_query"] if x["query_id"] == qsel)
            st.caption(f"{pq['question']} · {format_filters(pq['filters'])} · Pool: {pq['pool_size']}")

            col1, col2, col3 = st.columns(3)
            for col, m, label in [
                (col1, "hybrid_baseline", "Hybrid baseline"),
                (col2, "full_with_hard_negatives", "With hard negatives"),
                (col3, "no_hard_negatives", "No hard negatives"),
            ]:
                with col:
                    st.markdown(_render_rank_card(label, pq["methods"][m]["top5_ranking"]), unsafe_allow_html=True)

            with st.expander("Raw top-5 tables"):
                for m in ("hybrid_baseline", "full_with_hard_negatives", "no_hard_negatives"):
                    st.markdown(f"**{humanize_label(m)}**")
                    st.dataframe(pq["methods"][m]["top5_ranking"], use_container_width=True, hide_index=True)
            with st.expander("Matching rule & notes"):
                st.markdown(format_dict_bullets(public["matching_rule"]))
                st.caption(
                    "Q06 and Q10 score 0 on passage match when retrieved chunks miss the declared 50%-overlap rule "
                    "with reference spans."
                )

    with sub_val:
        if val:
            st.markdown("**Held-out validation grid**")
            rows = []
            for name, cfg in val["configs"].items():
                for g in cfg["grid_results"]:
                    row = {"Config": humanize_label(name), "C": g["C"], "Train rows": g["train_rows"]}
                    if "cv_mrr_at_5" in g:
                        row["6-fold CV MRR@5"] = g["cv_mrr_at_5"]
                    row["Val MRR@5"] = g["mean_validation_mrr_at_5"]
                    rows.append(row)
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.success(
                f"Preferred: **{humanize_label(val['preferred_config_selected_on_validation'])}** "
                f"(C={val['configs']['full_with_hard_negatives']['selected_C']} with hard negatives; "
                f"C={val['configs']['no_hard_negatives']['selected_C']} without). {val['preferred_reason']}"
            )
            st.caption(val["configs"]["no_hard_negatives"]["description"])
            with st.expander("Per-validation-question ranking"):
                for name, cfg in val["configs"].items():
                    st.markdown(f"**{humanize_label(name)}**")
                    for qid, qd in cfg["selected_per_question"].items():
                        ranks = ", ".join(
                            f"{r['passage_id'].split('#')[-1]}:{r['label']}@{r['rank']}({r['score']})"
                            for r in qd["ranking"]
                        )
                        st.caption(f"{qid} (MRR@5={qd['mrr_at_5']}): {ranks}")

        if frozen:
            st.markdown("**Frozen models**")
            rows = [
                {
                    "Config": humanize_label(name),
                    "C": m["C"],
                    "Train rows": m["train_rows"],
                    "Model SHA-256": short_hash(m["model_sha256"]),
                    "Excluded val Qs": ", ".join(m["validation_questions_excluded"]),
                }
                for name, m in frozen["models"].items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("Model files, coefficients & features"):
                st.caption(f"Objective: {frozen['model_type']}")
                st.caption("Features: " + ", ".join(frozen["features"]))
                st.markdown(
                    "**Method & paper references:** "
                    "[Joachims (2002), Optimizing Search Engines using Clickthrough Data](http://www.cs.cornell.edu/People/tj/publications/joachims_02c.pdf) "
                    "(pairwise preference ranking) · "
                    "[Xiao et al. (2023), C-Pack / BGE (arXiv:2309.07597)](https://arxiv.org/abs/2309.07597) "
                    "(frozen embedding encoder)."
                )
                st.json(frozen["models"])

    with sub_pairs:
        if summary:
            st.caption(
                f"Train: {summary['train_rows']} rows / {summary['train_questions']} Qs · "
                f"Val: {summary['validation_rows']} rows / {summary['validation_questions']} Qs · "
                f"Method: {summary['checking_method']}"
            )
            with st.expander("Exclusions & split notes"):
                for ex in summary["exclusions"]:
                    st.write(f"- {ex}")
            if config.CHECKED_PAIRS_PATH.exists():
                pairs = pd.read_json(config.CHECKED_PAIRS_PATH, lines=True)
                cols = [
                    "row_id", "question_id", "question", "document_id", "offset_start", "offset_end",
                    "label", "hard_negative", "reason", "family_label", "question_split", "passage_id",
                ]
                st.dataframe(pairs[cols], use_container_width=True, hide_index=True)
