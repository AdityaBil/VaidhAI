"""Documents & OCR tab."""
from __future__ import annotations

import json

import streamlit as st

from . import config
from .matter_access import AccessDenied, MatterAccess
from .ui_common import load_json, section_header


def render(access: MatterAccess, client: str) -> None:
    section_header(
        "Documents, OCR, Entities & Corpus Coverage",
        "4 public sample pages, 5 client PDFs, duplicate SHA-256 alias detection, and 6,864 indexed passages.",
        badge="Task 1",
    )
    ing = load_json(config.INGEST_DIR / "documents.json", "Document ingestion output", "python scripts/01_prepare_documents.py")
    if ing is None:
        return

    # Corpus coverage
    stats = load_json(config.CORPUS_DIR / "chunk_stats.json", "Corpus chunk stats", "python scripts/01_prepare_documents.py")
    meta = load_json(config.INDEX_DIR / "index_meta.json", "Search index metadata", "python scripts/02_build_indexes.py")
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Corpus records", stats["records"])
        c2.metric("Corpus words", f"{stats['words']:,}")
        c3.metric("Searchable passages (chunks)", f"{stats['chunks']:,}")
        c4.metric("Records with chunks", stats["documents_with_chunks"])
    if meta:
        st.markdown(
            f"**Sparse index (BM25):** {meta['sparse']['indexed_records']} records / {meta['sparse']['indexed_words']:,} words / "
            f"{meta['sparse']['indexed_chunks']:,} passages, vocabulary {meta['sparse']['vocabulary']:,}; built in {meta['sparse']['build_seconds']}s. "
            f"**Dense index:** {meta['dense']['indexed_records']} records / {meta['dense']['indexed_words']:,} words; "
            f"backend `{meta['dense']['backend']}` ({meta['dense']['dimension']} dims, fallback={meta['dense']['is_fallback']}); "
            f"built in {meta['dense']['build_seconds']}s. **Hybrid:** {meta['hybrid']['method']}."
        )
    st.caption("Corpus text is not recleaned. Chunks keep document IDs and zero-based Unicode character offsets. Statute chunks link to supplied corpus page maps; judgments open supplied text + offsets because their court PDFs are unavailable.")

    st.divider()
    # Duplicate check
    st.markdown("### Duplicate upload check (Hindi Contract Act source)")
    dup = ing["duplicate_check"]
    st.write(f"Original: `{dup['original']}`  |  Alias: `{dup['alias']}`")
    st.code(f"sha256 original = {dup['sha256_original']}\nsha256 alias    = {dup['sha256_alias']}\nbyte identical  = {dup['byte_identical']}\ndecision        = {dup['decision']}")
    if st.button("Test duplicate import into selected client folder", key="dup_import_btn"):
        try:
            res = access.import_upload(config.DATA / "raw_pdfs" / "statute_contract_source_hi_duplicate.pdf", client)
            st.success(f"Import decision: {res.get('decision')} — {res.get('message')}")
            st.json(res)
        except Exception as exc:
            st.error(f"Duplicate import failed: {exc}")

    st.divider()
    # OCR evaluation
    st.markdown("### OCR evaluation on the two controlled synthetic scans")
    ocr = load_json(config.INGEST_DIR / "ocr_evaluation.json", "OCR evaluation", "python scripts/01_prepare_documents.py")
    if ocr:
        st.write(f"Sample size: **{ocr['summary']['sample_size']} pages**. Normalisation: {ocr['summary']['normalisation']}. "
                 f"Mean raw CER (exact): {ocr['summary']['mean_cer_exact']:.4f}; mean raw CER (normalised): {ocr['summary']['mean_cer_normalised']:.4f}"
                 + (f"; mean optional post-processed CER (normalised): {ocr['summary']['mean_cer_postprocessed_normalised']:.4f}."
                    if ocr['summary'].get('mean_cer_postprocessed_normalised') is not None else "."))
        rows = [{
            "document_id": r["document_id"], "page": r["page"], "language": r["language"], "method": r["method"],
            "engine": r["engine"], "ref_chars": r["reference_chars_normalised"], "pred_chars": r["prediction_chars_normalised"],
            "CER exact (raw)": r["cer_exact"], "CER norm (raw)": r["cer_normalised"],
            "CER norm (opt post-proc)": r.get("cer_postprocessed_normalised"),
            "negation preserved": r["negation_preserved"],
            "amount tokens (ref)": ", ".join(r["amount_tokens_reference"]),
            "amount tokens (OCR raw)": ", ".join(r["amount_tokens_prediction"]),
        } for r in ocr["items"]]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        for r in ocr["items"]:
            with st.expander(f"OCR text vs reference — {r['document_id']} ({r['language']})"):
                st.markdown("**OCR output (kept raw):**")
                st.code(r["ocr_text"])
                if r.get("ocr_text_postprocessed") and r["ocr_text_postprocessed"] != r["ocr_text"]:
                    st.markdown("**Optional post-processed OCR text (labelled separately; raw kept untouched):**")
                    st.code(r["ocr_text_postprocessed"])
                    st.caption("Rule: " + str(r.get("postprocessing_rule", "")))
                st.markdown("**Supplied reference:**")
                st.code(r["reference_text"])
                st.info("Limitation: " + r["limitation"])

    st.divider()
    # Processed public pages with entities and source open
    st.markdown("### Processed public PDF sample pages (4 pages only)")
    pages = ing["public_pages"]
    page_ids = [p["document_id"] for p in pages]
    sel = st.selectbox("Public page", page_ids, key="pub_page_sel")
    p = next(x for x in pages if x["document_id"] == sel)
    st.write(f"Path: `{p['path']}` | Viewer page: **{p['page']}** (1-based) | Method: `{p['method']}` | Language: {p['language']} | Owner: public (shared)")
    st.write(f"SHA-256: `{p['sha256']}` | Extracted text hash: `{p['text_sha256']}` | Chars: {p['chars']} | Source basis: {p['source_basis']}")
    st.text_area("Extracted page text (unchanged output)", p["text"], height=180, key="pub_page_text")
    if p["entities"]:
        st.write(f"Extracted entities ({len(p['entities'])}) — choose one to open its exact source span:")
        ent_labels = [f"{i}: {e['type']} — {e['text']!r} @ {e['offset_start']}–{e['offset_end']}" for i, e in enumerate(p["entities"])]
        ent_pick = st.selectbox("Entity", ent_labels, key=f"pub_ent_sel_{sel}")
        e = p["entities"][ent_labels.index(ent_pick)]
        s, en = e["offset_start"], e["offset_end"]
        st.success(f"Source check: page {p['page']}, offsets {s}–{en}: “{p['text'][max(0, s - 45):en + 45]}”")
    else:
        st.caption("No transparent-rule entities matched on this page (for example the Hindi native page). This is a rule-coverage limitation.")

    ent_eval = load_json(config.INGEST_DIR / "entity_evaluation.json", "Entity evaluation", "python scripts/01_prepare_documents.py")
    if ent_eval:
        st.markdown("**Checked entity extraction (English scan + five client PDFs)**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Checked reference entities", ent_eval["checked_reference_entities"])
        c2.metric("Returned on checked docs", ent_eval["returned_entities_on_checked_docs"])
        c3.metric("Precision / Recall / F1", f"{ent_eval['precision']:.3f} / {ent_eval['recall']:.3f} / {ent_eval['f1']:.3f}")
        c4.metric("Exact span+label matches", ent_eval["exact_span_and_label_matches"])
        st.caption(ent_eval["limitations"])

    st.divider()
    # Client documents for selected client only
    st.markdown(f"### Client documents for `{client}` (private to this matter)")
    try:
        docs = access.documents_for_matter(client)
    except AccessDenied as exc:
        st.error(exc.message)
        return
    if not docs:
        st.info("No client documents in this matter folder.")
    doc_labels = [f"{d['document_id']} {d['version_id']} — {d.get('title')} ({d['path']})" for d in docs]
    doc_pick = st.selectbox("Client document version", doc_labels, key=f"client_doc_sel_{client}")
    d = docs[doc_labels.index(doc_pick)]
    try:
        res = access.resolve_citation(client, d["document_id"], d["version_id"])
    except AccessDenied as exc:
        st.error(exc.message)
        return
    st.write(f"Document: **{d['document_id']} {d['version_id']}** | Owner: **{d['matter_id']}** | Page 1 | Revision of: {d.get('revision_of') or 'none'} | "
             f"Active version now: **{res['current_active_version']}** | SHA-256 matches manifest: {d['hash_matches_manifest']}")
    st.write(f"File path: `{d['path']}` | File hash: `{d['sha256']}` | Text hash: `{d['text_sha256']}`")
    if res["newer_version_available"]:
        st.warning(res["notice"])
    st.text_area("Extracted text (native PDF text)", d["text"], height=180, key="client_doc_text")
    if d["entities"]:
        ent_labels = [f"{i}: {e['type']} — {e['text']!r} @ {e['offset_start']}–{e['offset_end']}" for i, e in enumerate(d["entities"])]
        ent_pick = st.selectbox("Open entity source", ent_labels,
                                key=f"client_ent_sel_{client}_{d['document_id']}_{d['version_id']}")
        e = d["entities"][ent_labels.index(ent_pick)]
        s, en = e["offset_start"], e["offset_end"]
        st.success(f"Source check: {d['document_id']} {d['version_id']}, page 1, offsets {s}–{en}: “{d['text'][max(0, s - 45):en + 45]}”")

    st.divider()
    st.markdown("### Statute page map (supplied corpus extracts)")
    if stats:
        for doc_id, pm in stats["statute_page_links"].items():
            st.write(f"**{doc_id}**")
            st.dataframe(pm, use_container_width=True, hide_index=True)
        st.caption("The 241 judgment records have no court-PDF page maps (page_map = []). Their results open the supplied clean text at exact character offsets; page numbers are not invented.")
