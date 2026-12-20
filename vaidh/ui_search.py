"""Search & Answer tab: Sparse/Dense/Hybrid + graph + reranker + cited answer + evaluation tables."""
from __future__ import annotations

import streamlit as st

from . import config
from .answering import generate_answer
from .evaluation import (PASSAGE_MATCH_RULE, load_queries, query_filters, query_question)
from .graph import graph_retrieve, load_graph
from .reranker import PREFERRED_NAME, rerank_with_saved
from .search import DenseUnavailable
from .ui_common import load_json, render_answer_box, section_header, show_citation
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
        "Search the Shared Public Legal Library",
        "Hybrid BM25 + BGE-Base retrieval, optional knowledge-graph expansion, pairwise reranker, and extractive cited answers.",
        badge="Task 2",
    )
    try:
        cov = engine.coverage()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Indexed records", cov["records"])
        c2.metric("Indexed words", f"{cov['words']:,}")
        c3.metric("Sparse passages", f"{cov['sparse']['indexed_chunks']:,}")
        c4.metric("Dense passages", f"{cov['dense']['indexed_chunks']:,}")
        st.caption(f"Dense backend: {cov['dense']['backend']}. Hybrid: {cov['hybrid']['method']}.")
    except Exception as exc:
        st.error(f"Coverage unavailable: {exc}")

    queries = load_queries()
    q_by_id = {q["query_id"]: q for q in queries}
    mode = st.radio("Question source", ["Supplied query (Q01–Q10)", "Type a question"], horizontal=True, key="search_mode")
    qid = None
    if mode.startswith("Supplied"):
        q_labels = [f"{k}: {query_question(q_by_id[k])}" for k in q_by_id]
        q_pick = st.selectbox("Supplied question", q_labels, key="supplied_qid")
        qid = list(q_by_id.keys())[q_labels.index(q_pick)]
        q = q_by_id[qid]
        question = query_question(q)
        flt = query_filters(q)
        st.info(f"**Question ({'petition-derived, fixed' if qid == 'Q10' else 'supplied'}):** {question}\n\n"
                f"**Filters:** court={flt['court'] or 'any (null)'} | decision_date_to={flt['date_to'] or 'any (null)'} | "
                f"document_type={flt['doc_type'] or 'any (null)'} | scope={q['corpus_scope']}")
        if qid == "Q10":
            st.caption("Q10's question is derived from Client A's petition and stays fixed across Sparse, Dense, Hybrid and reranker runs. Only public law is searched.")
    else:
        question = st.text_input("Type a question about the public legal library", key="typed_question")
        c1, c2, c3 = st.columns(3)
        court = c1.selectbox("Court filter", ["(none)", "Supreme Court of India"], key="typed_court")
        date_to = c2.text_input("Decision date on/before (YYYY-MM-DD, blank = none)", key="typed_date")
        dtype = c3.selectbox("Document type filter", ["(none)", "judgment", "statutory_extract"], key="typed_type")
        flt = {"court": None if court == "(none)" else court,
               "date_to": date_to.strip() or None,
               "doc_type": None if dtype == "(none)" else dtype}

    c1, c2, c3, c4 = st.columns([1, 1.3, 1, 1.3])
    method = c1.selectbox("Search method", ["hybrid", "sparse", "dense"], key="search_method")
    use_graph = c2.checkbox("Follow graph links", value=False, key="use_graph")
    use_rerank = c3.checkbox("Apply frozen preferred reranker", value=False, key="use_rerank")
    top_k = c4.slider("Results to show", 5, 20, 10, key="search_topk")

    if st.button("Run search and build answer", type="primary", key="run_search_btn"):
        if not question.strip():
            st.warning("Type a question or select a supplied query.")
        else:
            run = {"question": question, "filters": flt, "qid": qid, "method": method}
            base = None
            degraded = None
            try:
                res = engine.search(question, method=method, court=flt["court"], date_to=flt["date_to"],
                                    doc_type=flt["doc_type"], top_k=max(top_k, 10), use_cache=False)
                base = res["results"]
                run["filter_notes"] = res["filter_notes"]
            except DenseUnavailable as exc:
                st.error(f"Search step failed: `{exc.failed_step}` — {exc.message} Detail: {exc.detail}")
                if method in ("hybrid", "dense"):
                    res = engine.search(question, method="sparse", court=flt["court"], date_to=flt["date_to"],
                                        doc_type=flt["doc_type"], top_k=max(top_k, 10), use_cache=False)
                    base = res["results"]
                    run["filter_notes"] = res["filter_notes"]
                    degraded = "Dense was unavailable, so the result shown is the Sparse baseline (clearly limited)."
                    st.warning(degraded)
                    run["method"] = "sparse_fallback"
            run["base_results"] = base or []
            run["graph_info"] = None
            if use_graph and run["base_results"]:
                g = graph_retrieve(engine, question, run["base_results"], court=flt["court"], date_to=flt["date_to"],
                                   doc_type=flt["doc_type"], top_k=max(top_k, 10))
                run["graph_info"] = {k: g[k] for k in ("graph_passages_added", "examined_paths", "blocked_links", "seed_documents", "fusion_rule")}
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
                    run["reranker_name"] = read_json(manifest_path).get("preferred_config", "no_hard_negatives") if manifest_path.exists() else "no_hard_negatives"
                except Exception as exc:
                    st.error(f"Reranker step failed: {type(exc).__name__} — {exc}. The un-reranked results are still shown.")
            run["answer"] = generate_answer(question, run["results"], graph_enabled=run["graph_enabled"])
            st.session_state["search_run"] = run

    run = st.session_state.get("search_run")
    if not run:
        st.info("Choose a supplied query or type a question, then press **Run search and build answer**.")
    else:
        st.caption(f"Last run: method={run.get('method')} | question_id={run.get('qid')} | graph={run.get('graph_enabled')} | reranked={run.get('reranked')}")
        st.markdown("### Short answer (extractive, with citations)")
        ans = run["answer"]
        if ans["status"] == "insufficient_evidence":
            render_answer_box(ans["answer"] + " " + ans.get("caveat", ""), is_warning=True)
        else:
            render_answer_box(ans["answer"], is_warning=False)
            if ans.get("limiting_evidence"):
                st.markdown("**Evidence that limits or contradicts the client's position / answer:**")
                for lim in ans["limiting_evidence"]:
                    st.write(f"- “{lim['text']}” [{lim['citation_index']}] — {lim['note']}")
            st.caption(ans.get("caveat", ""))
            st.markdown("**Citations (click to open the exact source passage):**")
            for cit in ans["citations"]:
                show_citation(cit)
        notes = run.get("filter_notes") or {}
        st.caption(f"Filter effect: {notes.get('matching_chunks')} matching passages, {notes.get('excluded_chunks')} excluded. "
                   f"Missing-metadata exclusions: {notes.get('missing_metadata_excluded') or 'none'}. "
                   "Statutory extracts have null court/date metadata: they are excluded by an explicit court/date filter and included when that filter is null.")

        if run.get("graph_info") is not None:
            gi = run["graph_info"]
            st.markdown("### Graph retrieval panel")
            st.write(f"Graph passages in top results: **{gi['graph_passages_added']}**. Fusion rule: {gi['fusion_rule']}. Seeds: {gi['seed_documents']}.")
            if gi["examined_paths"]:
                for p in gi["examined_paths"][:3]:
                    st.markdown(f"**Examined path:** {p['path_description']}  → retrieved `{p['retrieved_chunk_id']}`")
                    for e in p["edges"]:
                        st.write(f"- Edge `{e['edge_id']}` ({e['type']}), evidence from `{e['evidence_document_id']}` offsets {e['evidence_offset_start']}–{e['evidence_offset_end']}: “{e['evidence_exact_text']}”")
            if gi["blocked_links"]:
                st.write("Links blocked by active filters or metadata rules:")
                for b in gi["blocked_links"][:5]:
                    st.write(f"- `{b['seed_document_id']}` → `{b['target_document_id']}`: {b['reason']}")
            if not gi["examined_paths"] and not gi["blocked_links"]:
                st.info("No additional graph-linked passage reached the results for this question (links may already be in the top results, or the filter/document-type rule excludes them).")

        st.markdown("### Ranked passages")
        for r in run["results"][:top_k]:
            src = r.get("retrieval_source", "search")
            title = f"#{r['rank']} — {r.get('document_id')} | {r.get('title')} | {r.get('decision_date') or 'date missing'} | {src}"
            if r.get("reranker_score") is not None:
                title += f" | reranker={r['reranker_score']:.4f}"
            with st.expander(title):
                st.write(f"Chunk `{r['chunk_id']}` | offsets {r['offset_start']}–{r['offset_end']} | page {r.get('page') if r.get('page') is not None else 'not available'} | scores {r.get('scores')}")
                if r.get("graph_path"):
                    st.write("Graph path: " + " → ".join(f"{p['source']} -[{p['type']}]-> {p['target']}" for p in r["graph_path"]))
                st.write(r["text"])
                st.button("Select as answer source", key=f"use_src_{r['chunk_id']}_{r['rank']}",
                          on_click=lambda c=r: st.session_state.update({"selected_source": c}))
        if st.session_state.get("selected_source"):
            s = st.session_state["selected_source"]
            st.markdown("**Selected source passage:**")
            show_citation(_citation_from_chunk(s, 1), key_prefix="sel")

    st.divider()
    st.markdown("### Evaluation: Sparse vs Dense vs Hybrid on the 10 supplied cases")
    metrics = load_json(config.SEARCH_EVAL_DIR / "search_metrics.json", "Search metrics", "python scripts/04_evaluate_search.py")
    if metrics:
        table = []
        for m in ("sparse", "dense", "hybrid"):
            if m in metrics["methods"]:
                d = metrics["methods"][m]
                table.append({"method": m, "Recall@5": d["recall_at_5"], "MRR@5": d["mrr_at_5"],
                              "doc Recall@5": d["document_recall_at_5"], "doc MRR@5": d["document_mrr_at_5"],
                              "mean query seconds": d["mean_query_seconds"]})
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("Matching rule: " + str(PASSAGE_MATCH_RULE))
        rows = []
        for q in queries:
            row = {"query": q["query_id"]}
            for m in ("sparse", "dense", "hybrid"):
                pq = next(x for x in metrics["methods"][m]["per_query"] if x["query_id"] == q["query_id"])
                row[f"{m} first doc"] = pq["document_score"]["first_document_id"]
                row[f"{m} R@5"] = pq["passage_score"]["recall_at_5"]
                row[f"{m} MRR@5"] = pq["passage_score"]["mrr_at_5"]
            rows.append(row)
        with st.expander("Per-question results (first document ID, Recall@5, MRR@5)"):
            st.dataframe(rows, use_container_width=True, hide_index=True)
        with st.expander("Ordered results for one method/question"):
            msel = st.selectbox("Method", ["sparse", "dense", "hybrid"], key="eval_method_sel")
            qsel = st.selectbox("Query", [q["query_id"] for q in queries], key="eval_q_sel")
            pq = next(x for x in metrics["methods"][msel]["per_query"] if x["query_id"] == qsel)
            st.json({"question": pq["question"], "filters": pq["filters"], "filter_notes": pq["filter_notes"],
                     "top_results": pq["top_results"], "passage_score": pq["passage_score"]})

    fdemo = load_json(config.SEARCH_EVAL_DIR / "filter_demo.json", "Filter demo", "python scripts/04_evaluate_search.py")
    if fdemo:
        with st.expander("Filter demonstration: date filter excludes later decisions; misleading word match"):
            st.write("**Q01 without date filter (top 5):**", fdemo["without_date_filter_top5"])
            st.write("**Q01 with supplied date filter (top 5):**", fdemo["with_date_filter_top5"])
            st.write(fdemo["filter_notes"])
            st.info(fdemo["explanation"])
            st.write("**Sparse word-match example (Q06):**", fdemo["sparse_word_match_example"]["top3"])
            st.caption(fdemo["sparse_word_match_example"]["note"])

    # Graph evaluation
    ge = load_json(config.GRAPH_DIR / "graph_evaluation.json", "Graph evaluation", "python scripts/04_evaluate_search.py")
    graph = load_json(config.GRAPH_DIR / "graph.json", "Graph", "python scripts/04_evaluate_search.py")
    if graph:
        with st.expander(f"Knowledge graph ({graph['record_count']} public records, {len(graph['nodes'])} nodes, {len(graph['edges'])} edges)"):
            st.write("Records:", graph["record_ids"])
            st.write("Chosen cases:", graph["chosen_cases"])
            st.write("Edge counts:", graph["edge_counts_by_type"])
            st.write("Entity resolution:", graph["entity_resolution"])
            st.write(graph["metadata_note"])
            rows = [{"edge": e["edge_id"], "type": e["type"], "source": e["source"], "target": e["target"],
                     "evidence doc": e["evidence"]["document_id"], "offsets": f"{e['evidence']['offset_start']}–{e['evidence']['offset_end']}",
                     "supporting passage": e["evidence"]["exact_text"][:260]} for e in graph["edges"]]
            st.dataframe(rows, use_container_width=True, hide_index=True)
    if ge:
        st.markdown("**Graph off vs on (Hybrid fixed, same filters, three chosen cases including Q09)**")
        st.dataframe([ge["summary"]], use_container_width=True, hide_index=True)
        rows = []
        for qid, c in ge["cases"].items():
            rows.append({
                "query": qid, "off R@5": c["graph_off"]["passage_score"]["recall_at_5"], "off MRR@5": c["graph_off"]["passage_score"]["mrr_at_5"],
                "on R@5": c["graph_on"]["passage_score"]["recall_at_5"], "on MRR@5": c["graph_on"]["passage_score"]["mrr_at_5"],
                "graph passages added": c["graph_on"]["graph_passages_added"],
                "blocked links": len(c["graph_on"]["blocked_links"]),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)
        with st.expander("Graph off/on detail and examined paths"):
            for qid, c in ge["cases"].items():
                st.markdown(f"**{qid}** — {c['question']} (filters {c['filters']})")
                st.write("Off top5:", [(r["rank"], r["document_id"], r["offset_start"]) for r in c["graph_off"]["top5"]])
                st.write("On top5:", [(r["rank"], r["document_id"], r["offset_start"], r.get("retrieval_source")) for r in c["graph_on"]["top5"]])
                for p in c["graph_on"]["examined_paths"][:2]:
                    st.write(f"Path: {p['path_description']} → {p['retrieved_chunk_id']}")
                    for e in p["edges"]:
                        st.write(f"  evidence `{e['evidence_document_id']}` [{e['evidence_offset_start']}–{e['evidence_offset_end']}]: {e['evidence_exact_text'][:220]}")
                if c["graph_on"]["blocked_links"]:
                    st.write("Blocked:", c["graph_on"]["blocked_links"][:4])
