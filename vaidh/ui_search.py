"""Search & Answer tab — clean query bar with results, benchmarks, and graph sub-tabs."""
from __future__ import annotations

import streamlit as st

from . import config
from .answering import generate_answer
from .evaluation import PASSAGE_MATCH_RULE, load_queries, query_filters, query_question
from .graph import graph_retrieve
from .reranker import rerank_with_saved
from .search import DenseUnavailable
from .ui_common import (
    format_dict_bullets,
    format_filters,
    format_inline_summary,
    humanize_label,
    load_json,
    render_answer_box,
    section_header,
    show_citation,
)
from .utils import read_json


def _citation_from_chunk(chunk: dict, index: int) -> dict:
    return {
        "index": index, "chunk_id": chunk["chunk_id"], "document_id": chunk["document_id"],
        "title": chunk.get("title"), "document_type": chunk.get("document_type"), "court": chunk.get("court"),
        "decision_date": chunk.get("decision_date"), "offset_start": chunk["offset_start"],
        "offset_end": chunk["offset_end"], "text_sha256": chunk.get("text_sha256"), "page": chunk.get("page"),
        "source_link": chunk.get("source_link"), "retrieval_source": chunk.get("retrieval_source", "search"),
        "graph_path": chunk.get("graph_path"),
    }


def render(engine, access, client: str) -> None:
    section_header(
        "Search Public Legal Library",
        "Hybrid BM25 + BGE-Base retrieval with optional graph expansion, reranking, and extractive citations.",
        badge="Task 2",
    )

    queries = load_queries()
    q_by_id = {q["query_id"]: q for q in queries}

    with st.container(border=True):
        mode = st.radio(
            "Question source",
            ["Supplied (Q01–Q10)", "Custom question"],
            horizontal=True,
            label_visibility="collapsed",
            key="search_mode",
        )
        qid = None
        if mode.startswith("Supplied"):
            q_labels = [f"{k}: {query_question(q_by_id[k])}" for k in q_by_id]
            q_pick = st.selectbox("Select query", q_labels, key="supplied_qid")
            qid = list(q_by_id.keys())[q_labels.index(q_pick)]
            q = q_by_id[qid]
            question = query_question(q)
            flt = query_filters(q)
            note = "Petition-derived, fixed · Public law only · " if qid == "Q10" else ""
            st.caption(f"{note}{format_filters(flt)} · Scope: {q['corpus_scope']}")
        else:
            question = st.text_input("Ask a question about the public legal library", placeholder="e.g. What does Section 74 say about penalty?", key="typed_question")
            with st.expander("Filters"):
                f1, f2, f3 = st.columns(3)
                court = f1.selectbox("Court", ["(none)", "Supreme Court of India"], key="typed_court")
                date_to = f2.text_input("Date on/before (YYYY-MM-DD)", key="typed_date")
                dtype = f3.selectbox("Document type", ["(none)", "judgment", "statutory_extract"], key="typed_type")
                flt = {
                    "court": None if court == "(none)" else court,
                    "date_to": date_to.strip() or None,
                    "doc_type": None if dtype == "(none)" else dtype,
                }

        r1, r2 = st.columns([1.2, 2])
        method = r1.selectbox("Method", ["hybrid", "sparse", "dense"], key="search_method")
        top_k = r2.slider("Top results", 5, 20, 10, key="search_topk")

        b1, b2, b3 = st.columns([1.2, 1.4, 1.2])
        use_graph = b1.checkbox("Follow graph links", value=False, key="use_graph")
        use_rerank = b2.checkbox("Apply preferred reranker", value=False, key="use_rerank")
        run_clicked = b3.button("Run search", type="primary", use_container_width=True, key="run_search_btn")

    if run_clicked:
        if not question.strip():
            st.warning("Type a question or select a supplied query.")
        else:
            run = {"question": question, "filters": flt, "qid": qid, "method": method}
            base = None
            try:
                res = engine.search(
                    question, method=method, court=flt["court"], date_to=flt["date_to"],
                    doc_type=flt["doc_type"], top_k=max(top_k, 10), use_cache=False,
                )
                base = res["results"]
                run["filter_notes"] = res["filter_notes"]
            except DenseUnavailable as exc:
                st.error(f"Search step failed: `{exc.failed_step}` — {exc.message} Detail: {exc.detail}")
                if method in ("hybrid", "dense"):
                    res = engine.search(
                        question, method="sparse", court=flt["court"], date_to=flt["date_to"],
                        doc_type=flt["doc_type"], top_k=max(top_k, 10), use_cache=False,
                    )
                    base = res["results"]
                    run["filter_notes"] = res["filter_notes"]
                    st.warning("Dense was unavailable; showing Sparse baseline instead.")
                    run["method"] = "sparse_fallback"
            run["base_results"] = base or []
            run["graph_info"] = None
            if use_graph and run["base_results"]:
                g = graph_retrieve(
                    engine, question, run["base_results"], court=flt["court"],
                    date_to=flt["date_to"], doc_type=flt["doc_type"], top_k=max(top_k, 10),
                )
                run["graph_info"] = {
                    k: g[k] for k in ("graph_passages_added", "examined_paths", "blocked_links", "seed_documents", "fusion_rule")
                }
                run["results"] = g["results"]
                run["graph_enabled"] = True
            else:
                run["results"] = run["base_results"]
                run["graph_enabled"] = False
            run["reranked"] = False
            if use_rerank and run["results"]:
                try:
                    pool = run["results"][: config.HYBRID_POOL_SIZE]
                    reranked = rerank_with_saved(engine, question, pool)
                    run["results"] = reranked[:max(top_k, 10)]
                    run["reranked"] = True
                    manifest_path = config.RERANKER_DIR / "freeze_manifest.json"
                    run["reranker_name"] = (
                        read_json(manifest_path).get("preferred_config", "no_hard_negatives")
                        if manifest_path.exists()
                        else "no_hard_negatives"
                    )
                except Exception as exc:
                    st.error(f"Reranker failed: {type(exc).__name__} — {exc}. Showing un-reranked results.")
            run["answer"] = generate_answer(question, run["results"], graph_enabled=run["graph_enabled"])
            st.session_state["search_run"] = run

    st.write("")
    sub_ans, sub_eval, sub_graph = st.tabs(["Answer & passages", "Evaluation", "Knowledge graph"])

    with sub_ans:
        run = st.session_state.get("search_run")
        if not run:
            st.caption("Select a query above and click **Run search** to view an extractive answer and cited passages.")
        else:
            st.caption(
                f"Method: **{humanize_label(run.get('method'))}** · Query: `{run.get('qid') or 'custom'}` · "
                f"Graph: {'on' if run.get('graph_enabled') else 'off'} · Reranked: {'yes' if run.get('reranked') else 'no'}"
            )
            ans = run["answer"]
            if ans["status"] == "insufficient_evidence":
                render_answer_box(ans["answer"] + " " + ans.get("caveat", ""), is_warning=True)
            else:
                render_answer_box(ans["answer"], is_warning=False)
                if ans.get("limiting_evidence"):
                    st.markdown("**Limiting or contradicting evidence**")
                    for lim in ans["limiting_evidence"]:
                        st.write(f"- “{lim['text']}” [{lim['citation_index']}] — {lim['note']}")
                if ans.get("caveat"):
                    st.caption(ans["caveat"])
                if ans.get("citations"):
                    st.markdown("**Citations**")
                    for cit in ans["citations"]:
                        show_citation(cit)

            notes = run.get("filter_notes") or {}
            st.caption(
                f"Matched {notes.get('matching_chunks')} passages · Excluded {notes.get('excluded_chunks')} "
                f"(missing metadata: {format_inline_summary(notes.get('missing_metadata_excluded'))})"
            )

            if run.get("graph_info") is not None:
                gi = run["graph_info"]
                seeds_txt = ", ".join(str(x) for x in (gi.get("seed_documents") or [])) or "none"
                with st.expander(f"Graph expansion ({gi['graph_passages_added']} passages added)", expanded=True):
                    st.caption(f"Fusion: {gi['fusion_rule']} · Seeds: {seeds_txt}")
                    for p in gi["examined_paths"][:3]:
                        st.markdown(f"**{p['path_description']}** → `{p['retrieved_chunk_id']}`")
                        for e in p["edges"]:
                            st.caption(
                                f"`{e['edge_id']}` ({e['type']}) · `{e['evidence_document_id']}` "
                                f"{e['evidence_offset_start']}–{e['evidence_offset_end']}: “{e['evidence_exact_text']}”"
                            )
                    if gi["blocked_links"]:
                        st.markdown("**Blocked links**")
                        for b in gi["blocked_links"][:5]:
                            st.caption(f"`{b['seed_document_id']}` → `{b['target_document_id']}`: {b['reason']}")
                    if not gi["examined_paths"] and not gi["blocked_links"]:
                        st.caption("No additional graph-linked passages entered the top results.")

            st.markdown("**Ranked passages**")
            for r in run["results"][:top_k]:
                src = humanize_label(r.get("retrieval_source", "search"))
                score_tag = f" · rerank {r['reranker_score']:.3f}" if r.get("reranker_score") is not None else ""
                title = f"#{r['rank']} · {r.get('document_id')} — {r.get('title')} ({r.get('decision_date') or 'no date'}, {src}{score_tag})"
                with st.expander(title):
                    page_txt = r.get("page") if r.get("page") is not None else "n/a"
                    st.caption(f"`{r['chunk_id']}` · offsets {r['offset_start']}–{r['offset_end']} · page {page_txt}")
                    if r.get("graph_path"):
                        st.caption("Path: " + " → ".join(f"{p['source']} -[{p['type']}]-> {p['target']}" for p in r["graph_path"]))
                    st.write(r["text"])
                    st.button(
                        "Use as answer source",
                        key=f"use_src_{r['chunk_id']}_{r['rank']}",
                        on_click=lambda c=r: st.session_state.update({"selected_source": c}),
                    )
            if st.session_state.get("selected_source"):
                st.markdown("**Selected source**")
                show_citation(_citation_from_chunk(st.session_state["selected_source"], 1), key_prefix="sel")

    with sub_eval:
        metrics = load_json(config.SEARCH_EVAL_DIR / "search_metrics.json", "Search metrics", "python scripts/04_evaluate_search.py")
        if metrics:
            table = []
            for m in ("sparse", "dense", "hybrid"):
                if m in metrics["methods"]:
                    d = metrics["methods"][m]
                    table.append({
                        "Method": humanize_label(m),
                        "Recall@5": d["recall_at_5"],
                        "MRR@5": d["mrr_at_5"],
                        "Doc R@5": d["document_recall_at_5"],
                        "Doc MRR@5": d["document_mrr_at_5"],
                        "Avg sec": d["mean_query_seconds"],
                    })
            st.dataframe(table, use_container_width=True, hide_index=True)
            with st.expander("Matching rule"):
                st.markdown(format_dict_bullets(PASSAGE_MATCH_RULE))

            rows = []
            for q in queries:
                row = {"Query": q["query_id"]}
                for m in ("sparse", "dense", "hybrid"):
                    pq = next(x for x in metrics["methods"][m]["per_query"] if x["query_id"] == q["query_id"])
                    row[f"{m} doc"] = pq["document_score"]["first_document_id"]
                    row[f"{m} R@5"] = pq["passage_score"]["recall_at_5"]
                    row[f"{m} MRR@5"] = pq["passage_score"]["mrr_at_5"]
                rows.append(row)
            with st.expander("Per-question results"):
                st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("Inspect ordered results (JSON)"):
                c1, c2 = st.columns(2)
                msel = c1.selectbox("Method", ["sparse", "dense", "hybrid"], key="eval_method_sel")
                qsel = c2.selectbox("Query", [q["query_id"] for q in queries], key="eval_q_sel")
                pq = next(x for x in metrics["methods"][msel]["per_query"] if x["query_id"] == qsel)
                st.json({
                    "question": pq["question"],
                    "filters": pq["filters"],
                    "filter_notes": pq["filter_notes"],
                    "top_results": pq["top_results"],
                    "passage_score": pq["passage_score"],
                })

        fdemo = load_json(config.SEARCH_EVAL_DIR / "filter_demo.json", "Filter demo", "python scripts/04_evaluate_search.py")
        if fdemo:
            with st.expander("Filter demonstration (Q01 date filter & Q06 word match)"):
                st.markdown("**Q01 without date filter**")
                if isinstance(fdemo["without_date_filter_top5"], list) and fdemo["without_date_filter_top5"] and isinstance(fdemo["without_date_filter_top5"][0], dict):
                    st.dataframe(fdemo["without_date_filter_top5"], use_container_width=True, hide_index=True)
                else:
                    st.write(format_inline_summary(fdemo["without_date_filter_top5"]))
                st.markdown("**Q01 with date filter**")
                if isinstance(fdemo["with_date_filter_top5"], list) and fdemo["with_date_filter_top5"] and isinstance(fdemo["with_date_filter_top5"][0], dict):
                    st.dataframe(fdemo["with_date_filter_top5"], use_container_width=True, hide_index=True)
                else:
                    st.write(format_inline_summary(fdemo["with_date_filter_top5"]))
                st.info(fdemo["explanation"])
                st.markdown("**Q06 sparse word-match example**")
                top3 = fdemo["sparse_word_match_example"]["top3"]
                if isinstance(top3, list) and top3 and isinstance(top3[0], dict):
                    st.dataframe(top3, use_container_width=True, hide_index=True)
                else:
                    st.write(format_inline_summary(top3))
                st.caption(fdemo["sparse_word_match_example"]["note"])

    with sub_graph:
        ge = load_json(config.GRAPH_DIR / "graph_evaluation.json", "Graph evaluation", "python scripts/04_evaluate_search.py")
        graph = load_json(config.GRAPH_DIR / "graph.json", "Graph", "python scripts/04_evaluate_search.py")
        if ge:
            st.markdown("**Graph off vs on (Hybrid fixed)**")
            st.dataframe([ge["summary"]], use_container_width=True, hide_index=True)
            rows = []
            for qid_k, c in ge["cases"].items():
                rows.append({
                    "Query": qid_k,
                    "Off R@5": c["graph_off"]["passage_score"]["recall_at_5"],
                    "Off MRR@5": c["graph_off"]["passage_score"]["mrr_at_5"],
                    "On R@5": c["graph_on"]["passage_score"]["recall_at_5"],
                    "On MRR@5": c["graph_on"]["passage_score"]["mrr_at_5"],
                    "Added": c["graph_on"]["graph_passages_added"],
                    "Blocked": len(c["graph_on"]["blocked_links"]),
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.caption(
                "Why scores stayed unchanged: Q09 seeds from a statutory extract (no outgoing edges); "
                "Q04's linked judgment (`sc-ab2a746e4d3deaf9`) is already inside Hybrid's top 5; "
                "Q10's top-5 seed (`sc-ab2a746e4d3deaf9`) has no outgoing edges in this 12-record graph."
            )
            with st.expander("Answer comparison: graph disabled vs enabled (Q09, Q04, Q10)"):
                for qid_k, c in ge["cases"].items():
                    ans_off = c["graph_off"].get("answer")
                    ans_on = c["graph_on"].get("answer")
                    st.markdown(f"**{qid_k}** — {c['question']}")
                    if ans_off and ans_on:
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.caption("Graph off")
                            render_answer_box(ans_off["answer"], is_warning=ans_off["status"] == "insufficient_evidence")
                        with col_b:
                            st.caption("Graph on")
                            render_answer_box(ans_on["answer"], is_warning=ans_on["status"] == "insufficient_evidence")
                    else:
                        st.caption("Re-run `python scripts/04_evaluate_search.py` to populate saved answer comparisons.")
            with st.expander("Examined paths & blocked links"):
                for qid_k, c in ge["cases"].items():
                    st.markdown(f"**{qid_k}** — {c['question']}")
                    st.caption(format_filters(c["filters"]))
                    off_txt = " · ".join(f"#{r['rank']} {r['document_id']} (@{r['offset_start']})" for r in c["graph_off"]["top5"])
                    on_txt = " · ".join(
                        f"#{r['rank']} {r['document_id']} (@{r['offset_start']}, {humanize_label(r.get('retrieval_source', 'search'))})"
                        for r in c["graph_on"]["top5"]
                    )
                    st.caption(f"Off: {off_txt}")
                    st.caption(f"On: {on_txt}")
                    for p in c["graph_on"]["examined_paths"][:2]:
                        st.caption(f"Path: {p['path_description']} → `{p['retrieved_chunk_id']}`")
                        for e in p.get("edges", []):
                            st.caption(
                                f"Evidence `{e['evidence_document_id']}` "
                                f"[{e['evidence_offset_start']}–{e['evidence_offset_end']}]: "
                                f"{e['evidence_exact_text'][:220]}"
                            )
                    if c["graph_on"]["blocked_links"]:
                        for b in c["graph_on"]["blocked_links"][:4]:
                            st.caption(f"Blocked: `{b.get('seed_document_id')}` → `{b.get('target_document_id')}` ({b.get('reason')})")
                demo = ge.get("examined_path_demo")
                if demo:
                    st.divider()
                    st.markdown(f"**Diagnostic path demonstration ({demo['query_id']})** — separate from 3-case scores")
                    st.caption(demo["note"])
                    if demo.get("strict_filter_blocked_links"):
                        b0 = demo["strict_filter_blocked_links"][0]
                        st.caption(
                            f"Strict filters (`{format_filters(demo.get('strict_filters'))}`): "
                            f"`{b0.get('seed_document_id')}` → `{b0.get('target_document_id')}` blocked ({b0.get('reason')})."
                        )
                    for p in demo.get("unfiltered_examined_paths", [])[:2]:
                        st.markdown(f"Path (unfiltered): **{p['path_description']}** → `{p['retrieved_chunk_id']}`")
                        for e in p.get("edges", []):
                            st.caption(
                                f"Edge `{e['edge_id']}` (`{e['evidence_document_id']}` "
                                f"{e['evidence_offset_start']}–{e['evidence_offset_end']}): “{e['evidence_exact_text'][:240]}”"
                            )
        if graph:
            with st.expander(f"Full graph ({graph['record_count']} records · {len(graph['nodes'])} nodes · {len(graph['edges'])} edges)"):
                edge_txt = format_inline_summary(graph.get("edge_counts_by_type"))
                st.caption(f"Edge types: {edge_txt} · Chosen cases: {', '.join(graph['chosen_cases'])}")
                st.caption(f"Records: {', '.join(str(x) for x in graph.get('record_ids', []))}")
                if graph.get("entity_resolution"):
                    st.markdown("**Entity resolution**")
                    st.markdown(format_dict_bullets(graph["entity_resolution"]))
                rows = [{
                    "Edge": e["edge_id"],
                    "Type": e["type"],
                    "Source": e["source"],
                    "Target": e["target"],
                    "Evidence doc": e["evidence"]["document_id"],
                    "Offsets": f"{e['evidence']['offset_start']}–{e['evidence']['offset_end']}",
                    "Text": e["evidence"]["exact_text"][:220],
                } for e in graph["edges"]]
                st.dataframe(rows, use_container_width=True, hide_index=True)
                st.caption(graph["metadata_note"])
