"""Shared retrieval evaluation: fixed matching rule, Recall@5 and MRR@5."""
from __future__ import annotations

from typing import Any

from . import config
from .utils import read_jsonl, write_json

# Fixed before comparison and applied identically to every method:
# A returned chunk matches a reference passage when it has the same document_id AND
# the same source text_sha256 version, and the character overlap with the reference
# span is at least 50% of the shorter of (chunk, reference span), with at least 100
# overlapping characters. Each reference is counted once. Chunks are already distinct.
PASSAGE_MATCH_RULE = {
    "document": "same document_id and same source text_sha256 (exact version)",
    "offset_rule": "overlap >= max(100 chars, 50% of min(chunk_length, reference_span_length))",
    "dedup": "each reference counted once at its first matching rank; chunks are distinct",
    "cutoff": config.METRIC_CUTOFF,
    "metric": "Recall@5 = matched references in top 5 / total references; MRR@5 = 1 / rank of first useful result in top 5 (0 if none)",
}


def load_queries() -> list[dict[str, Any]]:
    return read_jsonl(config.QUERIES_PATH)


def load_references() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(config.REFERENCES_PATH):
        out[row["query_id"]] = row["relevant_passages"]
    return out


def query_question(query: dict[str, Any]) -> str:
    """Q10 always uses the fixed petition-derived question; methods must not alter it."""
    if query["query_id"] == "Q10":
        return config.PETITION_QUESTION
    return query["question"]


def query_filters(query: dict[str, Any]) -> dict[str, Any]:
    return {
        "court": query.get("court"),
        "date_to": query.get("decision_date_to"),
        "doc_type": query.get("document_type"),
    }


def chunk_matches_reference(chunk: dict[str, Any], ref: dict[str, Any]) -> bool:
    if chunk.get("document_id") != ref.get("document_id"):
        return False
    if chunk.get("text_sha256") != ref.get("text_sha256"):
        return False
    cs, ce = chunk["offset_start"], chunk["offset_end"]
    rs, re_ = ref["offset_start"], ref["offset_end"]
    overlap = max(0, min(ce, re_) - max(cs, rs))
    shorter = min(ce - cs, re_ - rs)
    return overlap >= max(100, 0.5 * shorter)


def score_passage_ranking(results: list[dict[str, Any]], refs: list[dict[str, Any]],
                          cutoff: int = config.METRIC_CUTOFF) -> dict[str, Any]:
    """Score one ranked passage list against known positive reference passages."""
    top = results[:cutoff]
    matched_refs: set[int] = set()
    first_useful_rank: int | None = None
    per_rank: list[dict[str, Any]] = []
    for rank, res in enumerate(top, start=1):
        matches = []
        for j, ref in enumerate(refs):
            if j in matched_refs:
                continue
            if chunk_matches_reference(res, ref):
                matched_refs.add(j)
                matches.append(j)
                if first_useful_rank is None:
                    first_useful_rank = rank
        per_rank.append({
            "rank": rank,
            "chunk_id": res.get("chunk_id"),
            "document_id": res.get("document_id"),
            "matched_reference_indices": matches,
            "retrieval_source": res.get("retrieval_source", "search"),
        })
    recall = len(matched_refs) / len(refs) if refs else 0.0
    mrr = (1.0 / first_useful_rank) if first_useful_rank else 0.0
    return {
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "matched_references": len(matched_refs),
        "total_references": len(refs),
        "first_useful_rank": first_useful_rank,
        "per_rank": per_rank,
    }


def score_document_ranking(results: list[dict[str, Any]], refs: list[dict[str, Any]],
                           cutoff: int = config.METRIC_CUTOFF) -> dict[str, Any]:
    """Optional document-level metric: deduplicate documents before top 5."""
    seen: set[str] = set()
    docs_top: list[dict[str, Any]] = []
    for res in results:
        did = res.get("document_id")
        if did in seen:
            continue
        seen.add(did)
        docs_top.append(res)
        if len(docs_top) == cutoff:
            break
    ref_docs = {r["document_id"] for r in refs}
    found = [d["document_id"] for d in docs_top if d["document_id"] in ref_docs]
    recall = len(set(found)) / len(ref_docs) if ref_docs else 0.0
    mrr = 0.0
    for rank, d in enumerate(docs_top, start=1):
        if d["document_id"] in ref_docs:
            mrr = 1.0 / rank
            break
    return {"doc_recall_at_5": round(recall, 4), "doc_mrr_at_5": round(mrr, 4),
            "first_document_id": docs_top[0]["document_id"] if docs_top else None,
            "distinct_documents_in_top_5": [d["document_id"] for d in docs_top]}


def evaluate_methods_on_queries(engine, methods: tuple[str, ...] = ("sparse", "dense", "hybrid"),
                                top_k: int = 10, save_dir=None) -> dict[str, Any]:
    """Run the ten public cases through each method and score the first five results."""
    queries = load_queries()
    references = load_references()
    out: dict[str, Any] = {"match_rule": PASSAGE_MATCH_RULE, "top_k": top_k, "methods": {}}
    for method in methods:
        per_query = []
        for q in queries:
            qid = q["query_id"]
            question = query_question(q)
            flt = query_filters(q)
            res = engine.search(question, method=method, court=flt["court"], date_to=flt["date_to"],
                                doc_type=flt["doc_type"], top_k=top_k, use_cache=False)
            ranking = res["results"]
            p = score_passage_ranking(ranking, references.get(qid, []))
            d = score_document_ranking(ranking, references.get(qid, []))
            per_query.append({
                "query_id": qid,
                "input_type": q["input_type"],
                "question": question,
                "filters": flt,
                "filter_notes": res["filter_notes"],
                "elapsed_seconds": res.get("elapsed_seconds"),
                "degraded": res.get("degraded"),
                "passage_score": p,
                "document_score": d,
                "top_results": [
                    {
                        "rank": r["rank"], "chunk_id": r["chunk_id"], "document_id": r["document_id"],
                        "title": r.get("title"), "offset_start": r["offset_start"], "offset_end": r["offset_end"],
                        "page": r.get("page"), "score": r["score"], "scores": r["scores"],
                        "document_type": r.get("document_type"), "court": r.get("court"),
                        "decision_date": r.get("decision_date"),
                        "retrieval_source": r.get("retrieval_source", "search"),
                    }
                    for r in ranking
                ],
            })
        n = len(per_query)
        out["methods"][method] = {
            "recall_at_5": round(sum(x["passage_score"]["recall_at_5"] for x in per_query) / n, 4),
            "mrr_at_5": round(sum(x["passage_score"]["mrr_at_5"] for x in per_query) / n, 4),
            "document_recall_at_5": round(sum(x["document_score"]["doc_recall_at_5"] for x in per_query) / n, 4),
            "document_mrr_at_5": round(sum(x["document_score"]["doc_mrr_at_5"] for x in per_query) / n, 4),
            "mean_query_seconds": round(sum((x["elapsed_seconds"] or 0) for x in per_query) / n, 4),
            "per_query": per_query,
        }
    if save_dir is not None:
        write_json(save_dir / "search_metrics.json", out)
    return out
