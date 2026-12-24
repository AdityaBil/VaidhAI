"""Task 2 part 2: small evidence-backed graph over 12 public records.

Every edge keeps an exact supporting passage and byte offsets from a supplied document.
Graph retrieval reuses the normal search engine and respects all query filters.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from . import config
from .search import SearchEngine, filter_mask, rrf_fuse
from .utils import get_logger, read_json, read_jsonl, sentence_spans, write_json

logger = get_logger("vaidh.graph", config.LOGS_DIR / "graph.log")

ACT_SPECS = [
    {
        "doc_id": "statute-contract-extract",
        "act_name": "Indian Contract Act",
        "short": "Contract Act",
        "aliases": [r"Indian Contract Act", r"Contract Act"],
        "section_re": re.compile(r"(?m)^\s*(\d{1,2}[A-Z]?)\.\s*([^\n]{3,120})"),
    },
    {
        "doc_id": "statute-arbitration-extract",
        "act_name": "Arbitration and Conciliation Act",
        "short": "Arbitration Act",
        "aliases": [r"Arbitration and Conciliation Act", r"Arbitration Act", r"Arbitration & Conciliation Act"],
        "section_re": re.compile(r"(?m)^\s*(\d{1,2}[A-Z]?)\.\s*([^\n]{3,120})"),
    },
    {
        "doc_id": "statute-limitation-extract",
        "act_name": "Limitation Act",
        "short": "Limitation Act",
        "aliases": [r"Limitation Act"],
        "section_re": re.compile(r"(?m)^\s*(\d{1,2}[A-Z]?)\.\s*([^\n]{3,120})"),
    },
]

# Distinctive party-name aliases chosen to avoid merging similar names (e.g. two "National Insurance" cases).
JUDGMENT_ALIASES = {
    "sc-796c056cd27c4167": ["Fateh Chand"],
    "sc-7e4e483983b04ca5": ["Maula Bux"],
    "sc-2438a5933b0f5db1": ["Saw Pipes"],
    "sc-efbf193a24e75f12": ["Kalathia"],
    "sc-4c4284c9c3e39208": ["Inder Singh Rekhi"],
    "sc-abaf0e20b5b849c1": ["Nortel Networks"],
    "sc-8fcec41b4f558d04": ["Satyabrata Ghose"],
    "sc-cda23a965265eca6": ["K.K. Modi"],
    "sc-ab2a746e4d3deaf9": ["Boghara Polyfab"],
}


def _sentence_containing(text: str, pos: int) -> tuple[int, int]:
    for s, e, _sent in sentence_spans(text):
        if s <= pos < e:
            return s, e
    return max(0, pos - 180), min(len(text), pos + 240)


def _parse_statute_sections(doc: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    text = doc["text"]
    matches = list(spec["section_re"].finditer(text))
    out = []
    for i, m in enumerate(matches):
        num = m.group(1)
        # ignore footnote lines ("1 Subs. by ...", "1. As to suits ...")
        title = m.group(2).strip()
        if re.match(r"^(?:Subs\.|Ins\.|Added|Rep\.|See|Omitted|As to\s+suits|Cf\.|Ibid\.)", title, re.I):
            continue
        if not re.match(r"^[A-Z\[]", title):
            continue
        # avoid false footnote numbers far out of sequence in Contract Act extract (starts at s. 72)
        if spec["doc_id"] == "statute-contract-extract" and num.isdigit() and int(num) < 70:
            continue
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else min(len(text), start + 900)
        end = min(end, start + 1100)
        out.append({
            "node_id": f"sec-{spec['doc_id'].replace('statute-', '').replace('-extract', '')}-{num}",
            "type": "section",
            "label": f"{spec['act_name']} s. {num}",
            "act_doc_id": spec["doc_id"],
            "section_number": num,
            "section_title": title,
            "statute_offset_start": start,
            "statute_offset_end": end,
            "statute_evidence": text[start:end],
        })
    return out


def build_graph() -> dict[str, Any]:
    """Extract supported nodes and edges from fixed public corpus records; save to artifacts/graph/graph.json."""
    config.ensure_dirs()
    docs = {d["document_id"]: d for d in read_jsonl(config.CORPUS_DOCS)}
    selected = [docs[i] for i in config.GRAPH_DOC_IDS if i in docs]
    assert len(selected) == len(config.GRAPH_DOC_IDS), "graph document missing from corpus"
    assert any(d["document_type"] == "statutory_extract" for d in selected)
    assert any(d["document_type"] == "judgment" for d in selected)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    section_nodes: list[dict[str, Any]] = []
    statute_docs = {d["document_id"]: d for d in selected if d["document_type"] == "statutory_extract"}

    for d in selected:
        nodes.append({
            "node_id": d["document_id"],
            "type": d["document_type"],
            "label": d["title"],
            "court": d.get("court"),
            "decision_date": d.get("decision_date"),
            "text_sha256": d["text_sha256"],
            "metadata_missing": {"court": d.get("court") is None, "decision_date": d.get("decision_date") is None},
        })

    # Section nodes parsed from the three statutory extracts (only sections used by judgments become linked).
    sections_by_act: dict[str, list[dict[str, Any]]] = {}
    for spec in ACT_SPECS:
        if spec["doc_id"] not in statute_docs:
            continue
        secs = _parse_statute_sections(statute_docs[spec["doc_id"]], spec)
        sections_by_act[spec["doc_id"]] = secs
        section_nodes.extend(secs)
    nodes.extend(section_nodes)

    # 1) Judgment -> section -> Act extract. A link needs an explicit section token (s./Section N)
    #    and the Act name close together in the same supporting passage. Year guards avoid linking
    #    the Arbitration Act, 1940 or Limitation Act, 1908 to the 1996/1963 supplied extracts.
    for d in selected:
        if d["document_type"] != "judgment":
            continue
        text = d["text"]
        for spec in ACT_SPECS:
            if spec["doc_id"] not in statute_docs:
                continue
            sec_map = {s["section_number"]: s for s in sections_by_act.get(spec["doc_id"], [])}
            if not sec_map:
                continue
            act_pattern = re.compile("|".join(spec["aliases"]), re.I)
            seen_sections: set[str] = set()
            for sm in re.finditer(r"(?:ss\.|s\.|Sections?|Sec\.)\s*(\d{1,2}[A-Za-z]*)", text):
                num = sm.group(1).rstrip("()")
                if num not in sec_map or num in seen_sections:
                    continue
                lo, hi = max(0, sm.start() - 110), min(len(text), sm.end() + 110)
                window = text[lo:hi]
                act_matches = list(act_pattern.finditer(window))
                if not act_matches:
                    continue
                # Reject a section token that explicitly names a different Act right after it
                # (e.g. "Section 5 of the Limitation Act, 1963" next to an Arbitration Act mention).
                lookahead = text[sm.end():sm.end() + 55]
                other_act = re.match(r"\s*(?:of\s+)?(?:the\s+)?([A-Z][A-Za-z& ]{2,45}Act)", lookahead)
                if other_act and not act_pattern.search(other_act.group(0)):
                    continue
                # Year guard: reject old Act editions when the supplied extract is a newer Act
                if spec["doc_id"] == "statute-arbitration-extract":
                    if "1940" in window and "1996" not in window and "Conciliation" not in window:
                        continue
                if spec["doc_id"] == "statute-limitation-extract":
                    if "1908" in window and "1963" not in window:
                        continue
                # Require the section token and Act name within 110 characters of each other (already true in window)
                sec = sec_map[num]
                ev_s, ev_e = _sentence_containing(text, sm.start())
                act_positions = [lo + am.start() for am in act_matches]
                if not any(ev_s <= p < ev_e for p in act_positions):
                    # extend evidence to cover the nearest Act mention and the section token
                    nearest = min(act_positions, key=lambda p: abs(p - sm.start()))
                    ev_s = max(0, min(ev_s, nearest - 60))
                    ev_e = min(len(text), max(ev_e, sm.end() + 80))
                evidence = text[ev_s:ev_e]
                if not re.search(rf"{num}", evidence) or not act_pattern.search(evidence):
                    continue
                seen_sections.add(num)
                eid_j = f"e-{d['document_id']}-mentions-{sec['node_id']}"
                edges.append({
                    "edge_id": eid_j,
                    "source": d["document_id"],
                    "target": sec["node_id"],
                    "type": "mentions_law_section",
                    "evidence": {
                        "document_id": d["document_id"],
                        "text_sha256": d["text_sha256"],
                        "offset_start": ev_s,
                        "offset_end": ev_e,
                        "exact_text": evidence,
                    },
                    "note": "A citation link shows the judgment mentions the provision, not that the court agreed with it or that the law is unchanged.",
                })
                edges.append({
                    "edge_id": f"e-{sec['node_id']}-is-in-{spec['doc_id']}",
                    "source": sec["node_id"],
                    "target": spec["doc_id"],
                    "type": "section_in_extract",
                    "evidence": {
                        "document_id": spec["doc_id"],
                        "text_sha256": statute_docs[spec["doc_id"]]["text_sha256"],
                        "offset_start": sec["statute_offset_start"],
                        "offset_end": sec["statute_offset_end"],
                        "exact_text": sec["statute_evidence"][:600],
                    },
                    "note": "Section heading and opening text are present in the supplied statutory extract.",
                })

    # 2) Judgment -> judgment citation links using distinctive case-name aliases.
    for src in selected:
        if src["document_type"] != "judgment":
            continue
        for tgt_id, aliases in JUDGMENT_ALIASES.items():
            if tgt_id == src["document_id"] or tgt_id not in docs:
                continue
            text = src["text"]
            hits: list[int] = []
            for alias in aliases:
                for m in re.finditer(re.escape(alias), text, re.I):
                    hits.append(m.start())
                    if len(hits) >= 1:
                        break
                if hits:
                    break
            if not hits:
                continue
            pos = hits[0]
            ev_s, ev_e = _sentence_containing(text, pos)
            if ev_e - ev_s < 170:
                # expand short fragments to a readable exact supporting passage around the matched name
                lo = max(0, pos - 120)
                hi = min(len(text), pos + 230)
                # snap to whitespace so the quote does not start/end mid-word
                while lo > 0 and not text[lo - 1].isspace():
                    lo -= 1
                while hi < len(text) and not text[hi].isspace():
                    hi += 1
                ev_s, ev_e = lo, hi
            evidence = text[ev_s:ev_e]
            edges.append({
                "edge_id": f"e-{src['document_id']}-cites-{tgt_id}",
                "source": src["document_id"],
                "target": tgt_id,
                "type": "mentions_case",
                "evidence": {
                    "document_id": src["document_id"],
                    "text_sha256": src["text_sha256"],
                    "offset_start": ev_s,
                    "offset_end": ev_e,
                    "exact_text": evidence,
                },
                "note": "Distinctive case-name match (manual alias list); a mention link does not mean the court agreed or that later law is unchanged.",
            })

    # Deduplicate edges by id
    uniq: dict[str, dict[str, Any]] = {}
    for e in edges:
        uniq.setdefault(e["edge_id"], e)
    edges = list(uniq.values())

    graph = {
        "record_count": len(selected),
        "record_ids": [d["document_id"] for d in selected],
        "statute_ids": [d["document_id"] for d in selected if d["document_type"] == "statutory_extract"],
        "judgment_ids": [d["document_id"] for d in selected if d["document_type"] == "judgment"],
        "chosen_cases": config.GRAPH_CASE_QUERY_IDS,
        "nodes": nodes,
        "edges": edges,
        "edge_counts_by_type": {
            t: sum(1 for e in edges if e["type"] == t) for t in sorted({e["type"] for e in edges})
        },
        "entity_resolution": {
            "judgment_aliases": JUDGMENT_ALIASES,
            "rule": "Judgments link only on a distinctive party-name phrase from the manual alias list; statutes link only when an Act name and a section number occur within 170 characters.",
            "ambiguity": "Generic names such as 'National Insurance' are not used; 'Boghara Polyfab' is used instead to avoid merging similar case names.",
        },
        "metadata_note": "The three statutory extracts have no court or decision_date in the supplied corpus (null = unknown). They are included when no court/date filter is set, and excluded when a court or date filter requires known metadata.",
    }
    write_json(config.GRAPH_DIR / "graph.json", graph)
    logger.info("Graph built: %s records, %s nodes, %s edges (%s)", graph["record_count"], len(nodes), len(edges), graph["edge_counts_by_type"])
    return graph


def load_graph() -> dict[str, Any]:
    return read_json(config.GRAPH_DIR / "graph.json")


def _doc_filter_check(chunk_meta: dict[str, Any], court: str | None, date_to: str | None, doc_type: str | None) -> tuple[bool, str]:
    """Graph links may not bypass query filters (including missing metadata)."""
    if doc_type and chunk_meta.get("document_type") != doc_type:
        return False, f"document_type={chunk_meta.get('document_type')} fails document_type filter={doc_type}"
    if court and chunk_meta.get("court") != court:
        why = "court metadata missing" if not chunk_meta.get("court") else f"court={chunk_meta.get('court')}"
        return False, f"{why} fails court filter={court}"
    if date_to:
        dd = chunk_meta.get("decision_date")
        if not dd:
            return False, f"decision_date metadata missing fails date_to filter={date_to}"
        if dd > date_to:
            return False, f"decision_date={dd} is after date_to={date_to}"
    return True, "passes filters"


def graph_retrieve(engine: SearchEngine, query: str, base_results: list[dict[str, Any]],
                   court: str | None = None, date_to: str | None = None,
                   doc_type: str | None = None, top_k: int = 10,
                   max_graph_passages: int = 4) -> dict[str, Any]:
    """Follow graph links from top-ranked seed documents and fuse linked passages with base results."""
    graph = load_graph()
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    out_edges: dict[str, list[dict[str, Any]]] = {}
    for e in graph["edges"]:
        out_edges.setdefault(e["source"], []).append(e)

    chunk_doc_meta: dict[str, dict[str, Any]] = {}
    doc_chunk_indices: dict[str, list[int]] = {}
    for idx, c in enumerate(engine.chunks):
        doc_chunk_indices.setdefault(c["document_id"], []).append(idx)
        chunk_doc_meta[c["document_id"]] = c

    seed_rank: dict[str, int] = {}
    for r in base_results[:5]:
        if r["document_id"] in nodes and r["document_id"] not in seed_rank:
            seed_rank[r["document_id"]] = r["rank"]

    examined_paths: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    graph_passages: list[dict[str, Any]] = []
    seen_chunks = {r["chunk_id"] for r in base_results}
    used_targets: set[str] = set()

    for seed_id, s_rank in seed_rank.items():
        # BFS up to depth 3: judgment -> section -> statute, or judgment -> judgment
        queue: list[tuple[str, list[dict[str, Any]]]] = [(seed_id, [])]
        visited = {seed_id}
        while queue:
            node_id, path = queue.pop(0)
            if len(path) >= 3:
                continue
            for e in out_edges.get(node_id, []):
                nxt = e["target"]
                new_path = path + [e]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, new_path))
                target_node = nodes.get(nxt)
                if target_node is None:
                    continue
                if target_node["type"] == "section":
                    continue
                doc_id = nxt
                if doc_id in seed_rank or doc_id in used_targets:
                    continue
                meta = chunk_doc_meta.get(doc_id)
                if meta is None:
                    continue
                ok, why = _doc_filter_check(meta, court, date_to, doc_type)
                satisfied_path = [ed for ed in new_path if nodes.get(ed["target"], {}).get("type") != "section"] or new_path
                if not ok:
                    blocked.append({
                        "seed_document_id": seed_id,
                        "seed_rank": s_rank,
                        "target_document_id": doc_id,
                        "target_title": meta.get("title"),
                        "target_document_type": meta.get("document_type"),
                        "reason": why,
                        "path_edge_ids": [ed["edge_id"] for ed in new_path],
                        "context_note": (
                            "Linked statutory extract has null court/decision_date metadata and is strictly excluded "
                            "from filtered ranked results; shown separately for reference only."
                            if meta.get("document_type") == "statutory_extract"
                            else "Excluded by active query filters."
                        ),
                    })
                    continue
                # Retrieve best passages in the target document (same scoring as Hybrid, restricted to this doc)
                mask = np.zeros(len(engine.chunks), dtype=bool)
                mask[doc_chunk_indices[doc_id]] = True
                sparse_c = engine._rank_sparse(query, mask, 6) if hasattr(engine, "_rank_sparse") else []
                try:
                    dense_c = engine._rank_dense(query, mask, 6)
                except Exception:
                    dense_c = []
                fused_local = rrf_fuse([sparse_c, dense_c], k=config.RRF_K)
                if not fused_local:
                    # fall back to the document's first chunk
                    fused_local = [(doc_chunk_indices[doc_id][0], 0.0)]
                for local_rank, (chunk_idx, _sc) in enumerate(fused_local[:2], start=1):
                    c = dict(engine.chunks[chunk_idx])
                    if c["chunk_id"] in seen_chunks:
                        continue
                    seen_chunks.add(c["chunk_id"])
                    c["chunk_index"] = chunk_idx
                    c["retrieval_source"] = "graph"
                    c["graph_path"] = [
                        {
                            "edge_id": ed["edge_id"], "source": ed["source"], "target": ed["target"],
                            "type": ed["type"],
                            "evidence_document_id": ed["evidence"]["document_id"],
                            "evidence_offset_start": ed["evidence"]["offset_start"],
                            "evidence_offset_end": ed["evidence"]["offset_end"],
                            "evidence_exact_text": ed["evidence"]["exact_text"][:400],
                        }
                        for ed in new_path
                    ]
                    c["graph_seed"] = {"document_id": seed_id, "rank": s_rank}
                    c["graph_rank_estimate"] = s_rank + len(new_path)
                    # RRF fusion score: seed_rank + path length places the link just behind the seed
                    c["score"] = 1.0 / (config.RRF_K + s_rank + len(new_path))
                    c["scores"] = {"bm25": None, "dense_cosine": None, "graph_rrf": c["score"]}
                    graph_passages.append(c)
                    if len(graph_passages) <= max_graph_passages * 2:
                        examined_paths.append({
                            "seed_document_id": seed_id,
                            "seed_rank": s_rank,
                            "path_nodes": [seed_id] + [ed["target"] for ed in new_path],
                            "path_description": " -> ".join([nodes[seed_id]["label"] if seed_id in nodes else seed_id] +
                                                             [nodes.get(ed["target"], {}).get("label", ed["target"]) for ed in new_path]),
                            "edges": [
                                {"edge_id": ed["edge_id"], "type": ed["type"],
                                 "evidence_document_id": ed["evidence"]["document_id"],
                                 "evidence_offset_start": ed["evidence"]["offset_start"],
                                 "evidence_offset_end": ed["evidence"]["offset_end"],
                                 "evidence_exact_text": ed["evidence"]["exact_text"][:400]}
                                for ed in new_path
                            ],
                            "retrieved_chunk_id": c["chunk_id"],
                            "retrieved_document_id": c["document_id"],
                            "retrieved_pivot": c.get("offset_start"),
                        })
                used_targets.add(doc_id)
                if len(used_targets) >= max_graph_passages:
                    break
            if len(used_targets) >= max_graph_passages:
                break
        if len(used_targets) >= max_graph_passages:
            break

    # Fuse base results and graph passages by RRF; base ranks keep their existing score, graph passages
    # carry 1/(k + seed_rank + path_len).
    base_rankings = [[(i, 0.0) for i in range(len(base_results))]]
    # Build combined list directly: base result i gets 1/(k + i + 1)
    combined: list[dict[str, Any]] = []
    for i, r in enumerate(base_results):
        rr = dict(r)
        rr["score"] = 1.0 / (config.RRF_K + (i + 1))
        rr["scores"] = {**(r.get("scores") or {}), "rrf_base": rr["score"]}
        combined.append(rr)
    combined.extend(graph_passages[:max_graph_passages])
    combined.sort(key=lambda x: (-x["score"], x.get("chunk_index", 0)))
    fused = combined[:top_k]
    for rank, r in enumerate(fused, start=1):
        r["rank"] = rank
    # Separate informational list of linked statutory extracts blocked only by null court/date metadata.
    # NEVER included in ranked `results` or retrieval metrics!
    linked_statutory_context = [
        b for b in blocked
        if b.get("target_document_type") == "statutory_extract" and "metadata missing" in b.get("reason", "")
    ]
    return {
        "results": fused,
        "graph_passages_added": sum(1 for r in fused if r.get("retrieval_source") == "graph"),
        "examined_paths": examined_paths,
        "blocked_links": blocked,
        "linked_statutory_context": linked_statutory_context,
        "seed_documents": seed_rank,
        "fusion_rule": f"RRF with base rank i -> 1/({config.RRF_K}+i); graph passage -> 1/({config.RRF_K} + seed_rank + path_length), then sort and cut to top_k.",
    }


def evaluate_graph(engine: SearchEngine, access=None) -> dict[str, Any]:
    """Compare graph off vs on for the three chosen cases with Hybrid fixed."""
    from .answering import generate_answer
    from .evaluation import (load_queries, load_references, query_filters, query_question,
                             score_passage_ranking, score_document_ranking)

    queries = {q["query_id"]: q for q in load_queries()}
    references = load_references()
    results: dict[str, Any] = {"method": "hybrid", "fusion_rule": None, "cases": {}, "summary": {}}
    off_recalls, on_recalls, off_mrrs, on_mrrs = [], [], [], []
    for qid in config.GRAPH_CASE_QUERY_IDS:
        q = queries[qid]
        question = query_question(q)
        flt = query_filters(q)
        base = engine.search(question, method="hybrid", court=flt["court"], date_to=flt["date_to"],
                             doc_type=flt["doc_type"], top_k=10, use_cache=False)
        base_results = base["results"]
        base_top = [dict(r) for r in base_results[:5]]
        for i, r in enumerate(base_top, start=1):
            r["rank"] = i
        off_score = score_passage_ranking(base_top, references.get(qid, []))
        off_doc = score_document_ranking(base_top, references.get(qid, []))
        ans_off = generate_answer(question, base_top, graph_enabled=False)

        g = graph_retrieve(engine, question, base_results, court=flt["court"], date_to=flt["date_to"],
                           doc_type=flt["doc_type"], top_k=5)
        on_top = g["results"]
        on_score = score_passage_ranking(on_top, references.get(qid, []))
        on_doc = score_document_ranking(on_top, references.get(qid, []))
        ans_on = generate_answer(question, on_top, graph_enabled=True)
        results["fusion_rule"] = g["fusion_rule"]
        results["cases"][qid] = {
            "question": question,
            "filters": flt,
            "graph_off": {
                "passage_score": off_score, "document_score": off_doc,
                "answer": ans_off,
                "top5": [{"rank": r["rank"], "chunk_id": r["chunk_id"], "document_id": r["document_id"],
                          "title": r.get("title"), "offset_start": r["offset_start"], "offset_end": r["offset_end"]}
                         for r in base_top],
            },
            "graph_on": {
                "passage_score": on_score, "document_score": on_doc,
                "graph_passages_added": g["graph_passages_added"],
                "answer": ans_on,
                "top5": [{"rank": r["rank"], "chunk_id": r["chunk_id"], "document_id": r["document_id"],
                          "title": r.get("title"), "offset_start": r["offset_start"], "offset_end": r["offset_end"],
                          "retrieval_source": r.get("retrieval_source", "search"),
                          "graph_seed": r.get("graph_seed"), "graph_path": r.get("graph_path")}
                         for r in on_top],
                "examined_paths": g["examined_paths"][:3],
                "blocked_links": g["blocked_links"][:10],
                "linked_statutory_context": g.get("linked_statutory_context", [])[:10],
            },
        }
        off_recalls.append(off_score["recall_at_5"]); on_recalls.append(on_score["recall_at_5"])
        off_mrrs.append(off_score["mrr_at_5"]); on_mrrs.append(on_score["mrr_at_5"])

    n = len(off_recalls)
    results["summary"] = {
        "cases": n,
        "graph_off_recall_at_5": round(sum(off_recalls) / n, 4),
        "graph_on_recall_at_5": round(sum(on_recalls) / n, 4),
        "graph_off_mrr_at_5": round(sum(off_mrrs) / n, 4),
        "graph_on_mrr_at_5": round(sum(on_mrrs) / n, 4),
    }
    # Diagnostic path demonstration (separate from the 3-case Q09/Q04/Q10 score table)
    if "Q01" in queries:
        q1 = queries["Q01"]
        q1_q = query_question(q1)
        q1_flt = query_filters(q1)
        q1_base = engine.search(q1_q, method="hybrid", court=q1_flt["court"], date_to=q1_flt["date_to"],
                                doc_type=q1_flt["doc_type"], top_k=10, use_cache=False)
        q1_strict = graph_retrieve(engine, q1_q, q1_base["results"], court=q1_flt["court"],
                                   date_to=q1_flt["date_to"], doc_type=q1_flt["doc_type"], top_k=5)
        q1_unfilt = graph_retrieve(engine, q1_q, q1_base["results"], court=None, date_to=None, doc_type=None, top_k=10)
        results["examined_path_demo"] = {
            "query_id": "Q01",
            "question": q1_q,
            "strict_filters": q1_flt,
            "note": "Diagnostic path demonstration on Q01 (separate from the 3-case Q09/Q04/Q10 score table). Under strict court/date filters, null-metadata statutory extracts are blocked; without filters, the path traverses judgment -> section -> statutory extract.",
            "strict_filter_blocked_links": q1_strict["blocked_links"][:3],
            "unfiltered_examined_paths": q1_unfilt["examined_paths"][:2],
        }
    write_json(config.GRAPH_DIR / "graph_evaluation.json", results)
    return results
