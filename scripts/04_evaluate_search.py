"""Task 2: evaluate Sparse/Dense/Hybrid on the 10 public cases; build and evaluate the small graph."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.evaluation import evaluate_methods_on_queries, load_queries, query_filters, query_question
from vaidh.graph import build_graph, evaluate_graph
from vaidh.search import SearchEngine


def main() -> None:
    engine = SearchEngine()
    metrics = evaluate_methods_on_queries(engine, methods=("sparse", "dense", "hybrid"), top_k=10,
                                          save_dir=config.SEARCH_EVAL_DIR)

    # Filter demonstration: a date filter removes later decisions; a misleading word match in Sparse.
    queries = {q["query_id"]: q for q in load_queries()}
    q1 = queries["Q01"]
    unfiltered = engine.search(query_question(q1), method="hybrid", top_k=10, use_cache=False)
    filtered = engine.search(query_question(q1), method="hybrid", court=q1["court"],
                             date_to=q1["decision_date_to"], doc_type=q1.get("document_type"),
                             top_k=10, use_cache=False)
    filter_demo = {
        "query_id": "Q01",
        "without_date_filter_top5": [{"document_id": r["document_id"], "decision_date": r.get("decision_date"),
                                      "title": r.get("title")} for r in unfiltered["results"][:5]],
        "with_date_filter_top5": [{"document_id": r["document_id"], "decision_date": r.get("decision_date"),
                                   "title": r.get("title")} for r in filtered["results"][:5]],
        "filter_notes": filtered["filter_notes"],
        "explanation": (
            "Q01 sets court=Supreme Court of India and decision_date_to=2005-12-31. Passages from later judgments "
            "are removed before ranking. Statutory extracts have null court/date metadata, so they are excluded by an "
            "explicit court/date filter and included only when that filter is null (for example Q09)."
        ),
    }
    # Misleading word match example: Sparse top result for Q06 before/after checking relevance
    q6 = queries["Q06"]
    sp6 = engine.search(query_question(q6), method="sparse", court=q6["court"], date_to=q6["decision_date_to"],
                        top_k=3, use_cache=False)
    filter_demo["sparse_word_match_example"] = {
        "query_id": "Q06",
        "top3": [{"rank": r["rank"], "document_id": r["document_id"], "title": r.get("title"),
                  "score": round(r["score"], 3), "snippet": r["text"][:180]} for r in sp6["results"]],
        "note": "Sparse matches query words such as 'arbitration' and 'limitation' and can rank a passage that mentions the words without answering the question. Reranking with the checked model or reading the passage is needed.",
    }
    config.SEARCH_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SEARCH_EVAL_DIR / "filter_demo.json", "w", encoding="utf-8") as f:
        json.dump(filter_demo, f, indent=2, ensure_ascii=False)

    graph = build_graph()
    graph_eval = evaluate_graph(engine)

    summary = {
        "coverage": engine.coverage(),
        "search_metrics": {m: {k: v for k, v in d.items() if k != "per_query"}
                           for m, d in metrics["methods"].items()},
        "first_documents": {
            m: {pq["query_id"]: pq["document_score"]["first_document_id"] for pq in d["per_query"]}
            for m, d in metrics["methods"].items()
        },
        "graph": {"records": graph["record_count"], "nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
                  "edge_counts": graph["edge_counts_by_type"], "evaluation": graph_eval["summary"],
                  "chosen_cases": config.GRAPH_CASE_QUERY_IDS},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
