"""Reranker tab: checked pairs, validation settings, frozen models and public comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import config
from .ui_common import load_json, section_header


def render() -> None:
    section_header(
        "Trained Passage Reranker",
        "Pairwise L2 ranker over 7 non-collinear features (zclean7), 6-fold case-family CV, and frozen public comparison.",
        badge="Task 3",
    )
    summary = load_json(config.RERANKER_DIR / "pairs_summary.json", "Checked-pair summary", "python scripts/03_make_checked_pairs.py")
    val = load_json(config.RERANKER_DIR / "validation_results.json", "Validation results", "python scripts/05_train_reranker.py")
    frozen = load_json(config.RERANKER_DIR / "freeze_manifest.json", "Frozen model manifest", "python scripts/05_train_reranker.py")
    public = load_json(config.RERANKER_DIR / "public_eval_results.json", "Public reranker evaluation", "python scripts/05_train_reranker.py")
    if summary:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Checked pairs (rows)", summary["rows"])
        c2.metric("Distinct questions", summary["distinct_questions"])
        c3.metric("Train families", summary["train_families"])
        c4.metric("Validation families", summary["validation_families"])
        c5.metric("Hard-negative rows", summary["hard_negative_rows"])
        st.caption(f"Train: {summary['train_rows']} rows / {summary['train_questions']} questions. Validation (held-out families): "
                   f"{summary['validation_rows']} rows / {summary['validation_questions']} questions. Checking method: {summary['checking_method']}")
        st.caption("Exclusions: " + " | ".join(summary["exclusions"]))
        pairs = pd.read_json(config.CHECKED_PAIRS_PATH, lines=True)
        cols = ["row_id", "question_id", "question", "passage_id", "document_id", "offset_start", "offset_end",
                "label", "hard_negative", "reason", "family_label", "question_split"]
        st.dataframe(pairs[cols], use_container_width=True, hide_index=True)

    if val:
        st.markdown("### Held-out validation selection (MRR@5 averaged over held-out questions)")
        rows = []
        for name, cfg in val["configs"].items():
            for g in cfg["grid_results"]:
                row = {"configuration": name, "C": g["C"], "train_rows": g["train_rows"]}
                if "cv_mrr_at_5" in g:
                    row["6-fold CV MRR@5"] = g["cv_mrr_at_5"]
                row["mean validation MRR@5"] = g["mean_validation_mrr_at_5"]
                rows.append(row)
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.write(f"**Selected C:** full_with_hard_negatives = {val['configs']['full_with_hard_negatives']['selected_C']}; "
                 f"no_hard_negatives = {val['configs']['no_hard_negatives']['selected_C']}.")
        st.success(f"Preferred configuration selected on validation MRR@5: **{val['preferred_config_selected_on_validation']}**. {val['preferred_reason']}")
        st.caption("Ablation (one data choice): " + val["configs"]["no_hard_negatives"]["description"])
        with st.expander("Per-validation-question ranking at selected settings"):
            for name, cfg in val["configs"].items():
                st.markdown(f"**{name}**")
                for qid, qd in cfg["selected_per_question"].items():
                    st.write(f"{qid}: MRR@5={qd['mrr_at_5']} — ranking: " +
                             ", ".join(f"{r['passage_id'].split('#')[-1]}:{r['label']}@{r['rank']}({r['score']})" for r in qd["ranking"]))

    if frozen:
        st.markdown("### Frozen models (both refitted on training rows only before public evaluation)")
        rows = []
        for name, m in frozen["models"].items():
            rows.append({"configuration": name, "C": m["C"], "train_rows": m["train_rows"], "model_file": m["model_file"],
                         "sha256": m["model_sha256"], "coefficients": m["coefficients"],
                         "validation questions excluded": ", ".join(m["validation_questions_excluded"])})
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption("Features: " + ", ".join(frozen["features"]) + ". Objective: " + frozen["model_type"] + ".")

    if public:
        st.markdown("### Public evaluation on the 10 supplied cases (same Hybrid pool of up to 20 for every method)")
        rows = []
        for method, m in public["metrics"].items():
            rows.append({"method": method, "Recall@5": m["recall_at_5"], "MRR@5": m["mrr_at_5"]})
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.write(f"Preferred shown as **Hybrid + reranker**: `{public['preferred_configuration']}` (selected by validation only: {public['preferred_selected_by']}).")
        st.caption(public["matching_rule"])
        per_q = []
        for pq in public["per_query"]:
            row = {"query": pq["query_id"], "pool_size": pq["pool_size"]}
            for m in pq["methods"]:
                row[f"{m} R@5"] = pq["methods"][m]["passage_score"]["recall_at_5"]
                row[f"{m} MRR@5"] = pq["methods"][m]["passage_score"]["mrr_at_5"]
            per_q.append(row)
        st.dataframe(per_q, use_container_width=True, hide_index=True)
        qsel = st.selectbox("Show result orders for query", [pq["query_id"] for pq in public["per_query"]], key="rr_qsel")
        pq = next(x for x in public["per_query"] if x["query_id"] == qsel)
        st.write(f"Question: {pq['question']} | filters: {pq['filters']} | pool size: {pq['pool_size']}")
        for m in ("hybrid_baseline", "full_with_hard_negatives", "no_hard_negatives"):
            st.markdown(f"**{m}** — top 5:")
            st.dataframe(pq["methods"][m]["top5_ranking"], use_container_width=True, hide_index=True)
        pref_cfg = public["preferred_configuration"]
        pref_m = public["metrics"].get(pref_cfg, {})
        hyb_m = public["metrics"].get("hybrid_baseline", {})
        st.info(
            f"Validation selected `{pref_cfg}`. Public MRR@5: Hybrid = {hyb_m.get('mrr_at_5')}, "
            f"`{pref_cfg}` = {pref_m.get('mrr_at_5')} (Recall@5: {hyb_m.get('recall_at_5')} vs {pref_m.get('recall_at_5')}). "
            "Public queries are never used to select hyperparameters or configurations. Q06 and Q10 score 0 on passage match "
            "when retrieved chunks do not hit the declared 50%-overlap rule with the reference spans."
        )
