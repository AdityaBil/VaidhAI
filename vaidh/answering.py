"""Extractive, citation-linked short answers from retrieved passages."""
from __future__ import annotations

import re
from typing import Any

from . import config
from .utils import sentence_spans, tokenize

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been",
    "what", "which", "when", "where", "who", "whom", "how", "does", "do", "did", "can", "could", "should",
    "would", "may", "might", "must", "if", "that", "this", "these", "those", "it", "its", "as", "at", "by",
    "from", "with", "about", "into", "than", "then", "there", "their", "under", "after", "before", "between",
    "not", "no", "but", "so", "such", "any", "all", "only", "also", "more", "most", "other", "some",
}

LIMIT_CUES = [
    "not an absolute bar", "cannot reject", "cannot be said", "no evidence", "however", "but ",
    "unless", "subject to", "not entitled", "fails to prove", "failed to prove", "barred",
    "cannot claim", "not liable", "condition", "only if", "provided that", "exception",
    "must prove", "burden", "dispute", "denies", "disputed", "limited", "not necessarily",
]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def term_coverage(query: str, passage: str) -> float:
    q = set(content_tokens(query))
    if not q:
        return 0.0
    p = set(tokenize(passage))
    return len(q & p) / len(q)


def _citation_obj(chunk: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "title": chunk.get("title"),
        "document_type": chunk.get("document_type"),
        "court": chunk.get("court"),
        "decision_date": chunk.get("decision_date"),
        "offset_start": chunk["offset_start"],
        "offset_end": chunk["offset_end"],
        "text_sha256": chunk.get("text_sha256"),
        "page": chunk.get("page"),
        "source_link": chunk.get("source_link"),
        "retrieval_source": chunk.get("retrieval_source", "search"),
        "graph_path": chunk.get("graph_path"),
    }


def _score_sentence(sent: str, query_q: set[str], passage_rank: int) -> float:
    toks = set(content_tokens(sent))
    if not toks:
        return 0.0
    overlap = len(toks & query_q) / max(1, len(query_q))
    length_bonus = min(len(sent) / 220.0, 1.0)
    return overlap * 2.0 + length_bonus * 0.3 - 0.05 * (passage_rank - 1)


def generate_answer(question: str, results: list[dict[str, Any]], graph_enabled: bool = False) -> dict[str, Any]:
    """Select 3-5 source sentences with citations; say clearly when evidence is insufficient."""
    if not results:
        return {
            "status": "insufficient_evidence",
            "answer": "The supplied legal sources cannot answer this question with the current filters. No passage matched.",
            "sentences": [], "citations": [], "limiting_evidence": [],
            "caveat": "No answer was generated because retrieval returned no permitted passages.",
        }
    top = results[:6]
    # Evidence-strength guard: a passage must share query content or have meaningful dense similarity
    cosines = [r.get("scores", {}).get("dense_cosine") for r in top if isinstance(r.get("scores"), dict)]
    cosines = [c for c in cosines if c is not None]
    max_cos = max(cosines) if cosines else None
    max_cov = max(term_coverage(question, r["text"]) for r in top)
    sparse_any = any((r.get("scores", {}).get("bm25") or 0) > 0 for r in top)
    weak_evidence = (
        (max_cos is not None and max_cos < config.CANNOT_ANSWER_COSINE and max_cov < 0.35)
        or (max_cos is None and max_cov < 0.12)
    )
    if weak_evidence:
        return {
            "status": "insufficient_evidence",
            "answer": (
                "The supplied evidence cannot answer this question. The best retrieved passages have "
                "weak lexical overlap and low embedding similarity to the question."
            ),
            "sentences": [], "citations": [], "limiting_evidence": [],
            "caveat": f"Best term coverage {max_cov:.2f}; best dense cosine {max_cos if max_cos is not None else 'n/a'}; sparse match {sparse_any}.",
        }

    q_tokens = set(content_tokens(question))
    candidates: list[tuple[float, int, str, int]] = []  # (score, passage_rank, sentence, chunk_idx)
    citations: list[dict[str, Any]] = []
    used_chunks: dict[str, int] = {}
    for rank, r in enumerate(top, start=1):
        for _s, _e, sent in sentence_spans(r["text"]):
            sent_clean = re.sub(r"\s+", " ", sent).strip()
            if len(sent_clean) < 40 or len(sent_clean) > 420:
                continue
            if re.match(r"^(?:page\s+\d+|\d+\s*$)", sent_clean, re.I):
                continue
            # skip fragments that begin mid-word or mid-number at a chunk boundary
            if sent_clean[0].islower() or sent_clean[0] in ".,;:)]}":
                continue
            if sent_clean.count("(") != sent_clean.count(")") and sent_clean.endswith("("):
                continue
            sc = _score_sentence(sent_clean, q_tokens, rank)
            if sc <= 0:
                continue
            candidates.append((sc, rank, sent_clean, r.get("chunk_index", -1), r))
    candidates.sort(key=lambda x: (-x[0], x[1]))

    selected: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    used_citation_ids: set[str] = set()
    for sc, rank, sent, _ci, r in candidates:
        key = re.sub(r"\W+", " ", sent.lower()).strip()[:120]
        if key in seen_text:
            continue
        cid = r["chunk_id"]
        if cid in used_citation_ids and len(used_citation_ids) < 3:
            continue
        seen_text.add(key)
        if cid not in used_chunks:
            used_chunks[cid] = len(citations) + 1
            citations.append(_citation_obj(r, used_chunks[cid]))
        used_citation_ids.add(cid)
        selected.append({"text": sent, "citation_index": used_chunks[cid], "passage_rank": rank, "document_id": r["document_id"]})
        if len(selected) >= 5:
            break
    if len(selected) < 3:
        # allow additional sentences from the same top passage
        for sc, rank, sent, _ci, r in candidates:
            key = re.sub(r"\W+", " ", sent.lower()).strip()[:120]
            if key in seen_text:
                continue
            cid = r["chunk_id"]
            if cid not in used_chunks:
                used_chunks[cid] = len(citations) + 1
                citations.append(_citation_obj(r, used_chunks[cid]))
            used_citation_ids.add(cid)
            seen_text.add(key)
            selected.append({"text": sent, "citation_index": used_chunks[cid], "passage_rank": rank, "document_id": r["document_id"]})
            if len(selected) >= 3:
                break

    if not selected:
        return {
            "status": "insufficient_evidence",
            "answer": "The supplied evidence cannot answer this question. Retrieved passages did not contain a usable supporting sentence.",
            "sentences": [], "citations": [], "limiting_evidence": [],
            "caveat": "No supporting sentence was selected.",
        }

    answer_parts = [f"{s['text']} [{s['citation_index']}]" for s in selected]
    answer_text = " ".join(answer_parts)
    if len(selected) < 3:
        answer_text += " The retrieved sources provide only limited support for this question."

    # Limiting / opposing evidence: highest-ranked retrieved sentence with a limiting cue
    limiting: list[dict[str, Any]] = []
    selected_keys = {re.sub(r"\W+", " ", s["text"].lower()).strip()[:120] for s in selected}
    for rank, r in enumerate(results[:10], start=1):
        for _s, _e, sent in sentence_spans(r["text"]):
            sent_clean = re.sub(r"\s+", " ", sent).strip()
            key = re.sub(r"\W+", " ", sent_clean.lower()).strip()[:120]
            if key in selected_keys or len(sent_clean) < 45:
                continue
            if any(cue in sent_clean.lower() for cue in LIMIT_CUES) and term_coverage(question, sent_clean) > 0:
                cid = r["chunk_id"]
                if cid not in used_chunks:
                    used_chunks[cid] = len(citations) + 1
                    citations.append(_citation_obj(r, used_chunks[cid]))
                limiting.append({
                    "text": sent_clean,
                    "citation_index": used_chunks[cid],
                    "document_id": r["document_id"],
                    "passage_rank": rank,
                    "note": "Contains a condition, limit or contrary statement; read with the answer above.",
                })
                break
        if len(limiting) >= 2:
            break

    caveat = (
        "This is an extractive summary of retrieved supplied text, not legal advice or a certification of current law. "
        "Named laws/judgments in synthetic material may be fictional research leads."
    )
    if graph_enabled:
        graph_used = [c for c in citations if c.get("retrieval_source") == "graph"]
        if graph_used:
            caveat += " Graph-linked passages were used as evidence and are marked as graph passages."
        else:
            caveat += " Graph mode was on, but no graph-linked passage reached the top results."
    return {
        "status": "answered",
        "answer": answer_text,
        "sentences": selected,
        "citations": citations,
        "limiting_evidence": limiting,
        "caveat": caveat,
        "evidence_strength": {"max_term_coverage": round(max_cov, 3), "max_dense_cosine": max_cos, "sparse_match": sparse_any},
    }
