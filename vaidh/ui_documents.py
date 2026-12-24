"""Documents & OCR tab — organized into focused sub-tabs."""
from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from . import config, ingestion
from .matter_access import AccessDenied, MatterAccess
from .ui_common import humanize_label, load_json, section_header, short_hash


def render(access: MatterAccess, client: str) -> None:
    section_header(
        "Documents & OCR",
        "Matter-private PDFs, public sample pages, OCR checks, duplicate detection, and index coverage.",
        badge="Task 1",
    )
    ing = load_json(config.INGEST_DIR / "documents.json", "Document ingestion output", "python scripts/01_prepare_documents.py")
    if ing is None:
        return

    stats = load_json(config.CORPUS_DIR / "chunk_stats.json", "Corpus chunk stats", "python scripts/01_prepare_documents.py")
    meta = load_json(config.INDEX_DIR / "index_meta.json", "Search index metadata", "python scripts/02_build_indexes.py")
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Records", stats["records"])
        c2.metric("Words", f"{stats['words']:,}")
        c3.metric("Passages", f"{stats['chunks']:,}")
        c4.metric("Indexed docs", stats["documents_with_chunks"])

    st.write("")
    sub_client, sub_pub, sub_ocr, sub_idx = st.tabs([
        "Client files",
        "Public samples",
        "OCR & duplicates",
        "Index & page maps",
    ])

    with sub_client:
        try:
            docs = access.documents_for_matter(client)
        except AccessDenied as exc:
            st.error(exc.message)
            docs = None
        if docs is not None:
            if not docs:
                st.info("No client documents in this matter folder.")
            else:
                doc_labels = [f"{d['document_id']} {d['version_id']} — {d.get('title')}" for d in docs]
                doc_pick = st.selectbox("Select document", doc_labels, key=f"client_doc_sel_{client}")
                d = docs[doc_labels.index(doc_pick)]
                try:
                    res = access.resolve_citation(client, d["document_id"], d["version_id"])
                except AccessDenied as exc:
                    st.error(exc.message)
                    res = None
                if res is not None:
                    with st.container(border=True):
                        c1, c2, c3 = st.columns(3)
                        c1.markdown(f"**Document**  \n{d['document_id']} `{d['version_id']}`")
                        c2.markdown(f"**Active version**  \n`{res['current_active_version']}`")
                        c3.markdown(f"**Manifest match**  \n{'Yes' if d['hash_matches_manifest'] else 'No'}")
                        st.caption(
                            f"Owner: `{d['matter_id']}` · Revision of: `{d.get('revision_of') or 'none'}` · "
                            f"Path: `{d['path']}` · SHA-256: `{short_hash(d['sha256'])}`"
                        )
                    if res["newer_version_available"]:
                        st.warning(res["notice"])
                    if d["entities"]:
                        ent_labels = [f"{e['type']} — {e['text']!r} ({e['offset_start']}–{e['offset_end']})" for e in d["entities"]]
                        ent_pick = st.selectbox(
                            "Inspect entity span",
                            ent_labels,
                            key=f"client_ent_sel_{client}_{d['document_id']}_{d['version_id']}",
                        )
                        e = d["entities"][ent_labels.index(ent_pick)]
                        s, en = e["offset_start"], e["offset_end"]
                        st.success(f"Page 1, offsets {s}–{en}: “{d['text'][max(0, s - 45):en + 45]}”")
                    with st.expander("Extracted text (native PDF)"):
                        st.text_area(
                            "Extracted text",
                            d["text"],
                            height=220,
                            key=f"client_doc_text_{client}_{d['document_id']}_{d['version_id']}",
                            label_visibility="collapsed",
                        )
                    with st.expander("Full hashes"):
                        st.code(f"file sha256 = {d['sha256']}\ntext sha256 = {d['text_sha256']}")

            st.write("")
            with st.container(border=True):
                st.markdown("**Upload a PDF** *(matter-scoped; read-only `data/` untouched)*")
                uploaded = st.file_uploader(
                    "Choose a PDF file",
                    type=["pdf"],
                    key=f"pdf_uploader_{client}",
                    label_visibility="collapsed",
                )
                u1, u2, u3, u4 = st.columns([1, 1, 1.8, 1.2])
                page_num = int(u1.number_input("Page", min_value=1, value=1, step=1, key=f"up_page_{client}"))
                lang = u2.selectbox("Language", ["en", "hi"], key=f"up_lang_{client}")
                existing_ids = sorted({d["document_id"] for d in docs})
                rev_target = u3.selectbox(
                    "Revision of",
                    ["(New document)"] + existing_ids,
                    key=f"up_rev_{client}",
                )
                process_btn = u4.button(
                    "Process PDF",
                    type="primary",
                    use_container_width=True,
                    disabled=uploaded is None,
                    key=f"up_proc_{client}",
                )
                if process_btn and uploaded is not None:
                    raw = uploaded.getvalue()
                    file_sha = hashlib.sha256(raw).hexdigest()
                    match = next(
                        (r for r in access.ingestion.get("registry", []) if r.get("sha256") == file_sha),
                        None,
                    )
                    if match is not None:
                        aliases = access.state.setdefault("aliases", {}).setdefault(match["document_id"], [])
                        if uploaded.name not in aliases:
                            aliases.append(uploaded.name)
                            access.save()
                        record = {
                            "status": "duplicate_alias",
                            "decision": "identical_content_same_sha256_keep_alias_only",
                            "filename": uploaded.name,
                            "matter_id": client,
                            "sha256": file_sha,
                            "matched_document_id": match["document_id"],
                            "matched_version": match.get("version_id"),
                            "message": (
                                f"Identical bytes match `{match['document_id']}` ({match.get('version_id')}). "
                                "Kept as alias only; no duplicate created."
                            ),
                        }
                        st.session_state.setdefault("uploaded_docs", {})[client] = record
                    else:
                        tmp_dir = Path(tempfile.mkdtemp(prefix="vaidh_upload_"))
                        tmp_pdf = tmp_dir / Path(uploaded.name).name
                        try:
                            tmp_pdf.write_bytes(raw)
                            ext = ingestion.extract_pdf_page(
                                tmp_pdf, page_num, language=lang, mode="native_text_or_ocr"
                            )
                            text = ext.get("text", "")
                            doc_id = (
                                rev_target
                                if rev_target != "(New document)"
                                else f"upload-{client}-{file_sha[:8]}"
                            )
                            ents = ingestion.extract_entities(text, document_id=doc_id, version_id="upload", page=page_num)
                            decision = (
                                "different_content_new_immutable_version"
                                if rev_target != "(New document)"
                                else "new_content_new_document"
                            )
                            record = {
                                "status": "ok",
                                "decision": decision,
                                "filename": uploaded.name,
                                "matter_id": client,
                                "document_id": doc_id,
                                "page": page_num,
                                "language": lang,
                                "method": ext.get("method", "native_pdf_text"),
                                "sha256": file_sha,
                                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "text": text,
                                "entities": ents,
                                "revision_of": None if rev_target == "(New document)" else rev_target,
                                "message": (
                                    f"Different bytes detected for `{rev_target}`; shown as a new draft version while original stays immutable."
                                    if rev_target != "(New document)"
                                    else "Extracted locally for this matter session only (not added to shared public corpus)."
                                ),
                            }
                            st.session_state.setdefault("uploaded_docs", {})[client] = record
                        except ingestion.IngestionError as exc:
                            st.error(f"PDF processing failed at `{exc.failed_step}` — {exc.message}")
                            st.caption(f"Detail: {exc.detail}")
                        except Exception as exc:
                            st.error(f"PDF processing failed: {type(exc).__name__} — {exc}")
                        finally:
                            shutil.rmtree(tmp_dir, ignore_errors=True)

                up_rec = (st.session_state.get("uploaded_docs") or {}).get(client)
                if up_rec:
                    if up_rec["status"] == "duplicate_alias":
                        st.warning(f"**Duplicate alias:** {up_rec['message']}")
                        st.caption(f"File: `{up_rec['filename']}` · SHA-256: `{short_hash(up_rec['sha256'], 16)}`")
                    else:
                        st.success(f"**{humanize_label(up_rec['decision'])}** — {up_rec['message']}")
                        st.caption(
                            f"`{up_rec['filename']}` · p.{up_rec['page']} · `{up_rec['method']}` · "
                            f"SHA-256 `{short_hash(up_rec['sha256'], 16)}` · Text hash `{short_hash(up_rec['text_sha256'], 16)}`"
                        )
                        if up_rec["entities"]:
                            ulabels = [f"{e['type']} — {e['text']!r} ({e['offset_start']}–{e['offset_end']})" for e in up_rec["entities"]]
                            upick = st.selectbox("Inspect uploaded entity", ulabels, key=f"up_ent_{client}_{up_rec['sha256'][:8]}")
                            ue = up_rec["entities"][ulabels.index(upick)]
                            us, uen = ue["offset_start"], ue["offset_end"]
                            st.info(f"Page {up_rec['page']}, offsets {us}–{uen}: “{up_rec['text'][max(0, us - 45):uen + 45]}”")
                        else:
                            st.caption("No rule-based entities matched on this page.")
                        st.text_area(
                            "Uploaded PDF extracted text",
                            up_rec["text"],
                            height=180,
                            key=f"up_text_{client}_{up_rec['sha256'][:8]}",
                        )
                    if st.button("Clear uploaded PDF", key=f"up_clear_{client}"):
                        st.session_state.get("uploaded_docs", {}).pop(client, None)
                        st.rerun()

    with sub_pub:
        pages = ing["public_pages"]
        page_ids = [p["document_id"] for p in pages]
        sel = st.selectbox("Public sample page", page_ids, key="pub_page_sel")
        p = next(x for x in pages if x["document_id"] == sel)
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Method**  \n`{p['method']}`")
            c2.markdown(f"**Language / page**  \n{p['language']} · p.{p['page']}")
            c3.markdown(f"**Length**  \n{p['chars']:,} chars")
            st.caption(f"Path: `{p['path']}` · Source: {p['source_basis']} · SHA-256: `{short_hash(p['sha256'])}`")
        if p["entities"]:
            ent_labels = [f"{e['type']} — {e['text']!r} ({e['offset_start']}–{e['offset_end']})" for e in p["entities"]]
            ent_pick = st.selectbox("Inspect entity span", ent_labels, key=f"pub_ent_sel_{sel}")
            e = p["entities"][ent_labels.index(ent_pick)]
            s, en = e["offset_start"], e["offset_end"]
            st.success(f"Page {p['page']}, offsets {s}–{en}: “{p['text'][max(0, s - 45):en + 45]}”")
        else:
            st.caption("No transparent-rule entities matched on this page (rule-coverage limitation).")
        with st.expander("Extracted page text"):
            st.text_area(
                "Page text",
                p["text"],
                height=220,
                key=f"pub_page_text_{sel}",
                label_visibility="collapsed",
            )
        with st.expander("Full hashes"):
            st.code(f"file sha256 = {p['sha256']}\ntext sha256 = {p['text_sha256']}")

        ent_eval = load_json(config.INGEST_DIR / "entity_evaluation.json", "Entity evaluation", "python scripts/01_prepare_documents.py")
        if ent_eval:
            with st.expander("Entity extraction benchmark (English scan + 5 client PDFs)"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Reference", ent_eval["checked_reference_entities"])
                c2.metric("Returned", ent_eval["returned_entities_on_checked_docs"])
                c3.metric("F1", f"{ent_eval['f1']:.3f}")
                c4.metric("Exact match", ent_eval["exact_span_and_label_matches"])
                st.caption(f"Precision: {ent_eval['precision']:.3f} · Recall: {ent_eval['recall']:.3f}")
                st.caption(ent_eval["limitations"])

    with sub_ocr:
        ocr = load_json(config.INGEST_DIR / "ocr_evaluation.json", "OCR evaluation", "python scripts/01_prepare_documents.py")
        if ocr:
            sm = ocr["summary"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Sample pages", sm["sample_size"])
            c2.metric("Mean CER (norm)", f"{sm['mean_cer_normalised']:.4f}")
            post = sm.get("mean_cer_postprocessed_normalised")
            c3.metric("CER (post-proc)", f"{post:.4f}" if post is not None else "—")
            st.caption(f"Raw exact CER: {sm['mean_cer_exact']:.4f} · Normalisation: {sm['normalisation']}")

            rows = [{
                "Document": r["document_id"],
                "Lang": r["language"],
                "Engine": r["engine"],
                "CER exact": r["cer_exact"],
                "CER norm": r["cer_normalised"],
                "Post-proc": r.get("cer_postprocessed_normalised"),
                "Negation ok": r["negation_preserved"],
                "Amounts (ref)": ", ".join(r["amount_tokens_reference"]),
                "Amounts (OCR)": ", ".join(r["amount_tokens_prediction"]),
            } for r in ocr["items"]]
            st.dataframe(rows, use_container_width=True, hide_index=True)

            for r in ocr["items"]:
                with st.expander(f"Compare text — {r['document_id']} ({r['language']})"):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown("**OCR output (raw)**")
                        st.code(r["ocr_text"])
                    with col_b:
                        st.markdown("**Reference text**")
                        st.code(r["reference_text"])
                    if r.get("ocr_text_postprocessed") and r["ocr_text_postprocessed"] != r["ocr_text"]:
                        st.markdown("**Optional post-processed OCR**")
                        st.code(r["ocr_text_postprocessed"])
                        st.caption(f"Rule: {r.get('postprocessing_rule', '')}")
                    st.caption(f"Limitation: {r['limitation']}")

        st.write("")
        dup = ing["duplicate_check"]
        with st.container(border=True):
            st.markdown("**Duplicate upload check**")
            st.caption(f"Original: `{dup['original']}` · Alias: `{dup['alias']}`")
            st.markdown(
                f"Byte identical: **{'Yes' if dup['byte_identical'] else 'No'}** · "
                f"Decision: **{humanize_label(dup['decision'])}**"
            )
            if st.button("Test duplicate import into active client", key="dup_import_btn"):
                try:
                    res = access.import_upload(config.DATA / "raw_pdfs" / "statute_contract_source_hi_duplicate.pdf", client)
                    st.success(f"{humanize_label(res.get('decision'))} — {res.get('message')}")
                    with st.expander("Import response JSON"):
                        st.json(res)
                except Exception as exc:
                    st.error(f"Duplicate import failed: {exc}")
            with st.expander("Full SHA-256 hashes"):
                st.code(f"original = {dup['sha256_original']}\nalias    = {dup['sha256_alias']}")

    with sub_idx:
        if meta:
            col_a, col_b = st.columns(2)
            with col_a:
                with st.container(border=True):
                    sp = meta["sparse"]
                    st.markdown("**Sparse index (BM25)**")
                    st.markdown(
                        f"- {sp['indexed_records']} records · {sp['indexed_words']:,} words\n"
                        f"- {sp['indexed_chunks']:,} passages · vocab {sp['vocabulary']:,}\n"
                        f"- Build time: {sp['build_seconds']}s"
                    )
            with col_b:
                with st.container(border=True):
                    dn = meta["dense"]
                    st.markdown("**Dense index**")
                    st.markdown(
                        f"- {dn['indexed_records']} records · {dn['indexed_words']:,} words\n"
                        f"- `{dn['backend']}` ({dn['dimension']}-d, fallback={dn['is_fallback']})\n"
                        f"- Build time: {dn['build_seconds']}s"
                    )
            st.caption(
                f"Hybrid: {meta['hybrid']['method']}. Corpus text is not recleaned; chunks keep document IDs and "
                "zero-based Unicode offsets. Judgment PDFs are unavailable, so citations open clean text + offsets."
            )

        if stats:
            st.markdown("**Statute page maps**")
            for doc_id, pm in stats["statute_page_links"].items():
                with st.expander(doc_id):
                    st.dataframe(pm, use_container_width=True, hide_index=True)
            st.caption("The 241 judgment records have no court-PDF page maps; page numbers are not invented.")
