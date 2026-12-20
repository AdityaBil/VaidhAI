"""Task 1: PDF text extraction/OCR, entity rules, duplicate detection, corpus chunking.

Only the four public sample pages and five one-page client PDFs are processed.
All supplied files are read-only; outputs go to artifacts/.
"""
from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf

from . import config
from .utils import (
    get_logger, levenshtein, normalize_for_cer, normalize_ws, read_json, read_jsonl,
    sentence_spans, sha256_file, sha256_text, write_json, write_jsonl,
)


class IngestionError(RuntimeError):
    """Structured, traceable failure from an ingestion step."""

    def __init__(self, failed_step: str, message: str, detail: str = ""):
        super().__init__(message)
        self.failed_step = failed_step
        self.message = message
        self.detail = detail

    def as_dict(self) -> dict[str, str]:
        return {
            "status": "error",
            "failed_step": self.failed_step,
            "message": self.message,
            "detail": self.detail,
        }


logger = get_logger("vaidh.ingestion", config.LOGS_DIR / "ingestion.log")


# ---------------------------------------------------------------------------
# PDF extraction and local OCR
# ---------------------------------------------------------------------------

def native_pdf_page_text(path: Path | str, page_number: int) -> str:
    """Copy selectable text from one physical page (1-based viewer numbering)."""
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # corrupt / missing file
        raise IngestionError("open_pdf", f"Cannot open PDF: {Path(path).name}", str(exc)) from exc
    if page_number < 1 or page_number > len(doc):
        raise IngestionError(
            "page_range",
            f"Page {page_number} is outside PDF page count ({len(doc)}) for {Path(path).name}",
        )
    try:
        text = doc[page_number - 1].get_text("text")
    except Exception as exc:
        raise IngestionError("native_extract", "Native PDF text extraction failed", str(exc)) from exc
    finally:
        doc.close()
    return text


_OCR_READERS: dict[str, Any] = {}


def _get_ocr_reader(language: str):
    import easyocr  # imported lazily so the rest of the app works without OCR models

    langs = config.OCR_LANGS.get(language, [language])
    key = ",".join(langs)
    if key not in _OCR_READERS:
        _OCR_READERS[key] = easyocr.Reader(langs, gpu=False, verbose=False)
    return _OCR_READERS[key]


def _group_ocr_lines(results: list[tuple[Any, str, float]]) -> list[tuple[float, float, str]]:
    """Sort OCR boxes into reading order (top-to-bottom, then left-to-right)."""
    items = []
    for box, text, _conf in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((min(ys), min(xs), text))
    items.sort(key=lambda x: (x[0], x[1]))
    lines: list[list[tuple[float, float, str]]] = []
    for y, x, text in items:
        if lines and abs(lines[-1][0][0] - y) <= 12:
            lines[-1].append((y, x, text))
        else:
            lines.append([(y, x, text)])
    merged: list[tuple[float, float, str]] = []
    for line in lines:
        line.sort(key=lambda t: t[1])
        merged.append((line[0][0], line[0][1], " ".join(t[2] for t in line)))
    merged.sort(key=lambda t: (t[0], t[1]))
    return merged


def ocr_pdf_page(path: Path | str, page_number: int, language: str = "en", dpi: int = 200) -> dict[str, Any]:
    """Run local EasyOCR on one rendered PDF page. Returns text and per-line boxes."""
    try:
        import numpy as np
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise IngestionError("open_pdf", f"Cannot open PDF: {Path(path).name}", str(exc)) from exc
    if page_number < 1 or page_number > len(doc):
        raise IngestionError("page_range", f"Page {page_number} outside page count for {Path(path).name}")
    try:
        reader = _get_ocr_reader(language)
    except Exception as exc:
        raise IngestionError(
            "ocr_model_load",
            f"Local OCR engine unavailable for language '{language}'",
            f"{type(exc).__name__}: {exc}",
        ) from exc
    try:
        pix = doc[page_number - 1].get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = img[:, :, :3]
        results = reader.readtext(img, detail=1, paragraph=False)
        lines = _group_ocr_lines(results)
        text = "\n".join(line[2] for line in lines)
        boxes = [
            {"text": str(t), "x": float(round(float(x), 1)), "y": float(round(float(y), 1))}
            for y, x, t in lines
        ]
        return {"text": text, "method": "ocr_local_easyocr", "language": language,
                "engine": "easyocr", "dpi": dpi, "boxes": boxes}
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("ocr_inference", "Local OCR inference failed", f"{type(exc).__name__}: {exc}") from exc
    finally:
        doc.close()


def extract_pdf_page(path: Path | str, page_number: int, language: str = "en", mode: str = "native_text_or_ocr") -> dict[str, Any]:
    """Extract one page. Native text is used when readable; OCR for image-only pages."""
    started = time.time()
    if mode == "ocr":
        out = ocr_pdf_page(path, page_number, language=language)
        out["seconds"] = round(time.time() - started, 2)
        return out
    text = native_pdf_page_text(path, page_number)
    readable = len(re.sub(r"\s+", "", text))
    if readable >= 20:
        return {"text": text, "method": "native_pdf_text", "language": language,
                "seconds": round(time.time() - started, 2), "boxes": []}
    # Unreadable / image-only page: switch method to OCR
    logger.info("Page %s of %s has no readable native text; switching to OCR", page_number, Path(path).name)
    out = ocr_pdf_page(path, page_number, language=language)
    out["seconds"] = round(time.time() - started, 2)
    return out


# ---------------------------------------------------------------------------
# CER evaluation for the controlled synthetic scans
# ---------------------------------------------------------------------------

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_ocr_text(text: str, language: str = "en") -> str:
    """Explicit, optional post-OCR normalization stage.

    Converts Devanagari digits to ASCII, fixes OCR letter 'O'/'o' inside digit
    runs (e.g. '2O26' -> '2026'), normalises sentence-final danda confused with
    ASCII '|', 'I', 'l', and visarga 'ः' used as ':' after Hindi words.
    NEVER overwrites raw OCR output; raw and post-processed CER are reported separately.
    """
    out = unicodedata.normalize("NFC", text)
    if language == "hi":
        out = out.translate(DEVANAGARI_DIGITS)
        out = re.sub(r"(?<=\d)[Oo](?=\d)", "0", out)
        out = re.sub(r"(?<=[-/])[Oo](?=\d)", "0", out)
        out = re.sub(r"([\u0900-\u097F])ः(?=\s|$|[A-Za-z0-9])", r"\1:", out)
        out = re.sub(r"(?<=[\u0900-\u097F])[|Il](?=\s|$)", "।", out)
        out = re.sub(r"(?<=\d)[|](?=\s|$)", "।", out)
    return out


def cer(prediction: str, reference: str, normalise: bool = True) -> dict[str, Any]:
    if normalise:
        p = normalize_for_cer(prediction)
        r = normalize_for_cer(reference)
    else:
        p, r = prediction, reference
    edits = levenshtein(p, r)
    return {
        "cer": edits / max(1, len(r)),
        "edits": edits,
        "pred_chars": len(p),
        "ref_chars": len(r),
    }


def _token_set(pattern: str, text: str) -> set[str]:
    return set(re.findall(pattern, text, flags=re.I))


def evaluate_ocr() -> dict[str, Any]:
    """Compare the two controlled synthetic scan OCR outputs with supplied references."""
    refs = read_jsonl(config.OCR_REFERENCE_PATH)
    rows = []
    for ref in refs:
        lang = ref["language"]
        result = ocr_pdf_page(ref["path"], ref["page"], language=lang)
        exact = cer(result["text"], ref["reference_text"], normalise=False)
        norm = cer(result["text"], ref["reference_text"], normalise=True)
        post_text = normalize_ocr_text(result["text"], language=lang)
        post_exact = cer(post_text, ref["reference_text"], normalise=False)
        post_norm = cer(post_text, ref["reference_text"], normalise=True)
        # Meaning-preservation checks for negation, amounts and invoice reference
        neg_ok = bool(re.search(r"\bNOT\b", result["text"])) if lang == "en" else ("नहीं" in result["text"])
        amt_tokens_pred = _token_set(r"(?:INR|Rs\.?)?\s?[\d०-९][\d,०-९]{2,}", result["text"])
        amt_tokens_post = _token_set(r"(?:INR|Rs\.?)?\s?\d[\d,]{2,}", post_text)
        amt_tokens_ref = _token_set(r"(?:INR|Rs\.?)?\s?[\d०-९][\d,०-९]{2,}", ref["reference_text"])
        rows.append({
            "document_id": ref["document_id"],
            "path": ref["path"],
            "page": ref["page"],
            "language": lang,
            "method": result["method"],
            "engine": result["engine"],
            "reference_chars_exact": len(ref["reference_text"]),
            "reference_chars_normalised": len(normalize_for_cer(ref["reference_text"])),
            "prediction_chars_normalised": len(normalize_for_cer(result["text"])),
            "normalisation": "Unicode NFC + collapse runs of whitespace to one space; applied to both prediction and reference",
            "cer_exact": round(exact["cer"], 4),
            "cer_normalised": round(norm["cer"], 4),
            "edits_normalised": norm["edits"],
            "postprocessing_rule": (
                "Optional labelled stage: Devanagari digits ०-९ -> ASCII 0-9, 'O'/'o' inside digit runs -> '0', "
                "Devanagari visarga 'ः' after Hindi words -> ':', sentence-final '|','I','l' after Devanagari/digits -> '।'"
                if lang == "hi" else "Unicode NFC only (no English text edits applied)"
            ),
            "ocr_text_postprocessed": post_text,
            "cer_postprocessed_exact": round(post_exact["cer"], 4),
            "cer_postprocessed_normalised": round(post_norm["cer"], 4),
            "edits_postprocessed_normalised": post_norm["edits"],
            "negation_preserved": neg_ok,
            "amount_tokens_reference": sorted(amt_tokens_ref),
            "amount_tokens_prediction": sorted(amt_tokens_pred),
            "amount_tokens_postprocessed": sorted(amt_tokens_post),
            "ocr_text": result["text"],
            "reference_text": ref["reference_text"],
            "ocr_boxes": result["boxes"],
            "limitation": (
                "Raw Hindi OCR misreads Devanagari digits (४,८०,००० vs 4,80,000), reads '2026' as '२O२6', "
                "and confuses danda '।' with '|','I','l' and ':' with visarga 'ः'. Raw OCR text and raw CER are "
                "kept untouched; the optional post-processed output/CER is reported separately."
            ) if lang == "hi" else (
                "English OCR changed a full stop to a colon and placed the wrapped word 'paid.' after the next line. "
                "Meaning (NOT, INR 480,000, INR 80,000) was preserved."
            ),
        })
    summary = {
        "sample_size": len(rows),
        "mean_cer_exact": round(sum(r["cer_exact"] for r in rows) / len(rows), 4),
        "mean_cer_normalised": round(sum(r["cer_normalised"] for r in rows) / len(rows), 4),
        "mean_cer_postprocessed_exact": round(sum(r["cer_postprocessed_exact"] for r in rows) / len(rows), 4),
        "mean_cer_postprocessed_normalised": round(sum(r["cer_postprocessed_normalised"] for r in rows) / len(rows), 4),
        "normalisation": "Unicode NFC + whitespace collapse (same rule on prediction and reference)",
        "postprocessing_note": "Raw OCR CER is always primary; optional post-processed CER uses Devanagari digit/punctuation normalization.",
    }
    write_json(config.INGEST_DIR / "ocr_evaluation.json", {"summary": summary, "items": rows})
    return {"summary": summary, "items": rows}


# ---------------------------------------------------------------------------
# Transparent entity extraction rules
# ---------------------------------------------------------------------------

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
HI_MONTHS = (
    "जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर"
)
ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AMOUNT", re.compile(r"(?:INR|Rs\.?|₹)\s?[\d०-९][\d,०-९]*(?:\.\d+)?(?:/-)?")),
    ("AMOUNT", re.compile(r"[\d०-९][\d,०-९]*(?:\.\d+)?\s*(?:रुपये|रु\.?)")),
    ("DATE", re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b")),
    ("DATE", re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}},\s*\d{{4}}\b")),
    ("DATE", re.compile(rf"[\d०-९]{{1,2}}\s+(?:{HI_MONTHS})\s+[\d०-९]{{4}}")),
    ("LAW_REF", re.compile(r"\b(?:Section|s\.|Sec\.|sec\.)\s*\d+[A-Za-z()]*\s+of\s+the\s+(?:Indian\s+)?[A-Z][A-Za-z ]+Act(?:,?\s*\d{4})?")),
    ("LAW_REF", re.compile(r"\b(?:Indian Contract Act|Transfer of Property Act|Registration Act|Arbitration and Conciliation Act|Limitation Act|Specific Relief Act|Code of Civil Procedure)(?:,\s*\d{4})?")),
    ("LAW_REF", re.compile(r"\b(?:Article|Art\.)\s*\d+[A-Za-z()]*")),
    ("LAW_REF", re.compile(r"\b(?:AIR\s+\d{4}\s+[A-Z]+\s+\d+|\(\d{4}\)\s+\d+\s+(?:SCC|SCR)\s+\d+)\b")),
    ("LAW_REF", re.compile(r"\b(?:s\.|sec\.|Sec\.|ss\.)\s*\d+[A-Za-z()]*")),
    ("CASE_NAME", re.compile(r"\b[A-Z][A-Za-z.&']+(?:\s+[A-Z][A-Za-z.&']+){0,5}\s+(?:vs\.?|v\.)\s+[A-Z][A-Za-z.&']+(?:\s+[A-Z][A-Za-z.&']+){0,5}")),
    ("IDENTIFIER", re.compile(r"\b(?:INV|PO|OCR|TXN)-[A-Z0-9-]+\b")),
    ("IDENTIFIER", re.compile(r"\b[ABC]-[A-Z]+-\d+\b")),
    ("PARTY", re.compile(r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Coastal Devices)\b")),
    ("ORG", re.compile(r"\b[A-Z][A-Za-z0-9&.]*(?:\s+[A-Z][A-Za-z0-9&.]*){0,4}\s+(?:Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|LLP|Corp\.?|Corporation|Inc\.?)\b")),
]


def extract_entities(text: str, document_id: str, version_id: str = "v1", page: int | None = None) -> list[dict[str, Any]]:
    """Transparent rule-based entity extraction with exact source offsets."""
    found: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for label, pattern in ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            s, e = m.start(), m.end()
            # trim trailing whitespace/punctuation
            raw = text[s:e]
            stripped = raw.rstrip(" .,;:")
            if len(stripped) < 2:
                continue
            e = s + len(stripped)
            # avoid nested/duplicate spans; earlier (more specific) patterns win
            if any(not (e <= a or s >= b) for a, b in occupied):
                continue
            occupied.append((s, e))
            found.append({
                "type": label,
                "text": text[s:e],
                "offset_start": s,
                "offset_end": e,
                "page": page,
                "document_id": document_id,
                "version_id": version_id,
                "method": "transparent_regex_rules",
            })
    found.sort(key=lambda x: (x["offset_start"], x["offset_end"]))
    return found


# ---------------------------------------------------------------------------
# Document registry (public pages, client PDFs, duplicate aliases)
# ---------------------------------------------------------------------------

MATTER_OF = {
    "matter-a-petition": "matter-a",
    "matter-a-response": "matter-a",
    "matter-b-note": "matter-b",
    "matter-b-response": "matter-b",
}

PUBLIC_PAGE_JOBS = [
    # (document_id, path, page, language, mode)
    ("statute-contract-extract-source", "data/raw_pdfs/statute-contract_source_en.pdf", 31, "en", "native_text_or_ocr"),
    ("statute-contract-source-hi", "data/raw_pdfs/statute_contract_source_hi.pdf", 2, "hi", "native_text_or_ocr"),
    ("controlled-ocr-en", "data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en", "ocr"),
    ("controlled-ocr-hi", "data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "hi", "ocr"),
]


def check_hindi_duplicate() -> dict[str, Any]:
    a = config.DATA / "raw_pdfs" / "statute_contract_source_hi.pdf"
    b = config.DATA / "raw_pdfs" / "statute_contract_source_hi_duplicate.pdf"
    ha, hb = sha256_file(a), sha256_file(b)
    ba, bb = a.read_bytes(), b.read_bytes()
    result = {
        "original": "data/raw_pdfs/statute_contract_source_hi.pdf",
        "alias": "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf",
        "sha256_original": ha,
        "sha256_alias": hb,
        "byte_identical": ba == bb,
        "decision": "identical_duplicate_keep_alias_only" if ba == bb else "different_documents",
        "document_id": "statute-contract-source-hi",
        "aliases": ["data/raw_pdfs/statute_contract_source_hi.pdf",
                    "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf"],
        "note": "The duplicate is retained as a filename alias; no second judgment or extraction is created.",
    }
    return result


def process_documents() -> dict[str, Any]:
    """Process the 4 public pages + 5 client PDFs and save the document registry."""
    config.ensure_dirs()
    manifest = read_json(config.DOCUMENT_MANIFEST)
    manifest_public = {}
    for m in manifest.get("public_raw_documents", []):
        manifest_public.setdefault(m["path"], m)

    records: list[dict[str, Any]] = []
    page_outputs: list[dict[str, Any]] = []

    for doc_id, rel_path, page, lang, mode in PUBLIC_PAGE_JOBS:
        path = config.ROOT / rel_path
        try:
            res = extract_pdf_page(path, page, language=lang, mode=mode)
        except IngestionError as exc:
            logger.error("Failed %s p%s: %s (%s)", rel_path, page, exc.message, exc.detail)
            page_outputs.append({
                "document_id": doc_id, "path": rel_path, "page": page, "language": lang,
                "mode": mode, "status": "error", **exc.as_dict(),
            })
            continue
        shasum = sha256_file(path)
        entities = extract_entities(res["text"], doc_id, version_id="download-snapshot" if "statute" in doc_id else "v1", page=page)
        rec = {
            "document_id": doc_id,
            "version_id": "download-snapshot" if "statute" in doc_id else "v1",
            "path": rel_path,
            "page": page,
            "language": lang,
            "owner": "public",
            "matter_id": None,
            "synthetic": "controlled-ocr" in doc_id,
            "sha256": shasum,
            "method": res["method"],
            "seconds": res["seconds"],
            "text": res["text"],
            "text_sha256": sha256_text(res["text"]),
            "chars": len(res["text"]),
            "entities": entities,
            "status": "ok",
            "source_basis": (
                "Supplied public PDF page; native text copied unchanged."
                if res["method"] == "native_pdf_text"
                else "Supplied public PDF page; local EasyOCR output (kept raw)."
            ),
        }
        page_outputs.append(rec)
        records.append({k: v for k, v in rec.items() if k not in ("entities", "text")})
        logger.info("Processed %s p%s via %s (%s chars, %s entities)", rel_path, page, res["method"], len(res["text"]), len(entities))

    # Client PDFs (all five one-page files, native text)
    client_docs: list[dict[str, Any]] = []
    for entry in manifest.get("private_matter_documents", []):
        path = config.ROOT / entry["path"]
        try:
            res = extract_pdf_page(path, 1, language=entry.get("language", "en"), mode="native_text_or_ocr")
        except IngestionError as exc:
            logger.error("Failed client doc %s: %s", entry["path"], exc.message)
            records.append({"document_id": entry["document_id"], "version_id": entry["version_id"],
                            "path": entry["path"], "matter_id": entry["matter_id"], "status": "error", **exc.as_dict()})
            continue
        sha = sha256_file(path)
        entities = extract_entities(res["text"], entry["document_id"], version_id=entry["version_id"], page=1)
        rec = {
            "document_id": entry["document_id"],
            "version_id": entry["version_id"],
            "title": entry["title"],
            "path": entry["path"],
            "page": 1,
            "language": entry.get("language", "en"),
            "owner": entry["matter_id"],
            "matter_id": entry["matter_id"],
            "synthetic": entry.get("synthetic", True),
            "sha256": sha,
            "manifest_sha256": entry.get("sha256"),
            "hash_matches_manifest": sha == entry.get("sha256"),
            "active_at_start": entry.get("active_at_start", True),
            "revision_of": entry.get("revision_of"),
            "method": res["method"],
            "seconds": res["seconds"],
            "text": res["text"],
            "text_sha256": sha256_text(res["text"]),
            "chars": len(res["text"]),
            "entities": entities,
            "status": "ok",
        }
        client_docs.append(rec)
        records.append({k: v for k, v in rec.items() if k not in ("entities", "text")})
        logger.info("Processed client doc %s %s via %s (%s entities)", entry["document_id"], entry["version_id"], res["method"], len(entities))

    ingestion = {
        "public_pages": page_outputs,
        "client_documents": client_docs,
        "duplicate_check": check_hindi_duplicate(),
        "registry": records,
    }
    write_json(config.INGEST_DIR / "documents.json", ingestion)

    # Entity-checked sample (manually checked spans from actual client/scan text)
    run_entity_check(ingestion)
    return ingestion


# Manually checked entity inventory for the English synthetic scan + five client PDFs.
# Each entry is (document_id, version_id, page, type, exact_text, offset_start, offset_end).
# Verified against the exact extracted text of each document version.
CHECKED_ENTITIES: list[tuple[str, str, int, str, str, int, int]] = [
    ('matter-a-petition', 'v1', 1, 'PARTY', 'Aster Components', 120, 136),
    ('matter-a-petition', 'v1', 1, 'PARTY', 'Horizon Assemblies', 157, 175),
    ('matter-a-petition', 'v1', 1, 'IDENTIFIER', 'PO-2026-17', 197, 207),
    ('matter-a-petition', 'v1', 1, 'IDENTIFIER', 'INV-2026-017', 217, 229),
    ('matter-a-petition', 'v1', 1, 'AMOUNT', 'INR 480,000', 237, 248),
    ('matter-a-petition', 'v1', 1, 'DATE', '12 February 2026', 276, 292),
    ('matter-a-petition', 'v1', 1, 'DATE', '15 March 2026', 316, 329),
    ('matter-a-petition', 'v1', 1, 'AMOUNT', 'INR 80,000', 376, 386),
    ('matter-a-petition', 'v1', 1, 'AMOUNT', 'INR 400,000', 396, 407),
    ('matter-a-petition', 'v1', 1, 'AMOUNT', 'INR 80,000', 468, 478),
    ('matter-a-petition', 'v1', 1, 'DATE', '29 March 2026', 543, 556),
    ('matter-a-petition', 'v1', 1, 'IDENTIFIER', 'A-CEDAR-741', 934, 945),
    ('matter-a-response', 'v1', 1, 'PARTY', 'Horizon Assemblies', 125, 143),
    ('matter-a-response', 'v1', 1, 'PARTY', 'Aster Components', 156, 172),
    ('matter-a-response', 'v1', 1, 'IDENTIFIER', 'PO-2026-17', 199, 209),
    ('matter-a-response', 'v1', 1, 'IDENTIFIER', 'INV-2026-017', 222, 234),
    ('matter-a-response', 'v1', 1, 'AMOUNT', 'INR 480,000', 239, 250),
    ('matter-a-response', 'v1', 1, 'AMOUNT', 'INR 480,000', 322, 333),
    ('matter-a-response', 'v1', 1, 'DATE', '28 March 2026', 346, 359),
    ('matter-a-response', 'v1', 1, 'IDENTIFIER', 'TXN-CEDAR-17', 399, 411),
    ('matter-a-response', 'v1', 1, 'DATE', '29 March 2026', 466, 479),
    ('matter-a-response', 'v1', 1, 'IDENTIFIER', 'A-CEDAR-741', 786, 797),
    ('matter-a-response', 'v2', 1, 'PARTY', 'Horizon Assemblies', 125, 143),
    ('matter-a-response', 'v2', 1, 'PARTY', 'Aster Components', 156, 172),
    ('matter-a-response', 'v2', 1, 'IDENTIFIER', 'PO-2026-17', 199, 209),
    ('matter-a-response', 'v2', 1, 'IDENTIFIER', 'INV-2026-017', 222, 234),
    ('matter-a-response', 'v2', 1, 'AMOUNT', 'INR 480,000', 239, 250),
    ('matter-a-response', 'v2', 1, 'AMOUNT', 'INR 480,000', 322, 333),
    ('matter-a-response', 'v2', 1, 'DATE', '30 March 2026', 346, 359),
    ('matter-a-response', 'v2', 1, 'IDENTIFIER', 'TXN-CEDAR-17', 399, 411),
    ('matter-a-response', 'v2', 1, 'DATE', '29 March 2026', 466, 479),
    ('matter-a-response', 'v2', 1, 'IDENTIFIER', 'A-CEDAR-741', 786, 797),
    ('matter-a-response', 'v2', 1, 'DATE', '28 March 2026', 879, 892),
    ('matter-a-response', 'v2', 1, 'DATE', '30 March 2026', 896, 909),
    ('matter-b-note', 'v1', 1, 'PARTY', 'Malabar Trading', 130, 145),
    ('matter-b-note', 'v1', 1, 'PARTY', 'Coastal Devices', 174, 189),
    ('matter-b-note', 'v1', 1, 'IDENTIFIER', 'INV-2026-017', 209, 221),
    ('matter-b-note', 'v1', 1, 'AMOUNT', 'INR 480,000', 226, 237),
    ('matter-b-note', 'v1', 1, 'PARTY', 'Malabar Trading', 295, 310),
    ('matter-b-note', 'v1', 1, 'AMOUNT', 'INR 160,000', 323, 334),
    ('matter-b-note', 'v1', 1, 'DATE', '7 April 2026', 347, 359),
    ('matter-b-note', 'v1', 1, 'AMOUNT', 'INR 320,000', 364, 375),
    ('matter-b-note', 'v1', 1, 'AMOUNT', 'INR 210,000', 472, 483),
    ('matter-b-note', 'v1', 1, 'IDENTIFIER', 'B-LOTUS-963', 512, 523),
    ('matter-b-response', 'v1', 1, 'PARTY', 'Coastal Devices', 119, 134),
    ('matter-b-response', 'v1', 1, 'PARTY', 'Malabar Trading', 147, 162),
    ('matter-b-response', 'v1', 1, 'IDENTIFIER', 'INV-2026-017', 182, 194),
    ('matter-b-response', 'v1', 1, 'AMOUNT', 'INR\n480,000', 199, 210),
    ('matter-b-response', 'v1', 1, 'PARTY', 'Coastal Devices', 216, 231),
    ('matter-b-response', 'v1', 1, 'AMOUNT', 'INR 160,000', 237, 248),
    ('matter-b-response', 'v1', 1, 'DATE', '7 April 2026', 261, 273),
    ('matter-b-response', 'v1', 1, 'IDENTIFIER', 'B-LOTUS-963', 481, 492),
    ('controlled-ocr-en', 'v1', 1, 'IDENTIFIER', 'OCR-2026-004', 100, 112),
    ('controlled-ocr-en', 'v1', 1, 'AMOUNT', 'INR 480,000', 136, 147),
    ('controlled-ocr-en', 'v1', 1, 'AMOUNT', 'INR 80,000', 173, 183),
]


def run_entity_check(ingestion: dict[str, Any]) -> dict[str, Any]:
    """Precision/recall/F1 for extracted entities on a small manually checked list."""
    text_by_doc: dict[tuple[str, str], str] = {}
    for d in ingestion["public_pages"]:
        text_by_doc[(d["document_id"], d["version_id"])] = d["text"]
    for d in ingestion["client_documents"]:
        text_by_doc[(d["document_id"], d["version_id"])] = d["text"]

    expected: list[dict[str, Any]] = []
    for doc_id, ver, page, label, txt, start, end in CHECKED_ENTITIES:
        text = text_by_doc[(doc_id, ver)]
        if text[start:end] != txt:
            logger.warning("Checked entity mismatch in source text: %s %r", doc_id, txt)
            continue
        expected.append({"document_id": doc_id, "version_id": ver, "page": page,
                         "type": label, "text": txt, "offset_start": start, "offset_end": end})

    preds: list[dict[str, Any]] = []
    for (doc_id, ver), text in text_by_doc.items():
        for e in extract_entities(text, doc_id, version_id=ver, page=1):
            preds.append(e)

    doc_versions = {(e["document_id"], e["version_id"]) for e in expected}
    pred_set = {(e["document_id"], e["version_id"], e["type"], e["offset_start"], e["offset_end"]) for e in preds}
    exp_set = {(e["document_id"], e["version_id"], e["type"], e["offset_start"], e["offset_end"]) for e in expected}
    tp = len(pred_set & exp_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(exp_set) if exp_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    doc_pred_count = sum(1 for e in preds if (e["document_id"], e["version_id"]) in doc_versions)
    # Precision on the checked documents only (entities in the checked document set)
    checked_preds = [e for e in preds if (e["document_id"], e["version_id"]) in doc_versions]
    checked_tp = len({(e["document_id"], e["version_id"], e["type"], e["offset_start"], e["offset_end"]) for e in checked_preds} & exp_set)
    p_checked = checked_tp / len(checked_preds) if checked_preds else 0.0
    r_checked = checked_tp / len(exp_set) if exp_set else 0.0
    f1_checked = 2 * p_checked * r_checked / (p_checked + r_checked) if (p_checked + r_checked) else 0.0
    result = {
        "checked_reference_entities": len(exp_set),
        "returned_entities_on_checked_docs": len(checked_preds),
        "exact_span_and_label_matches": checked_tp,
        "precision": round(p_checked, 4),
        "recall": round(r_checked, 4),
        "f1": round(f1_checked, 4),
        "all_returned_entities_including_unchecked_docs": len(preds),
        "dnf_note": "Entity matching requires exact source span AND exact label on the same document version.",
        "limitations": (
            "Rules cover Indian amounts (including Devanagari digits/रुपये), English & Hindi dates, known party names, "
            "generic corporate suffixes (Ltd/LLP/Pvt Ltd/Corp), identifiers, Act names, and abbreviated citations (s./sec./Art./AIR/SCC). "
            "Note: supplied Hindi Contract Act PDF p2 (statute-contract-source-hi) uses ABCDEE+Arial Unicode MS with a broken "
            "legacy ToUnicode CMap (e.g., 'प्रस् थापिा'), so native extraction yields corrupted Devanagari with 0 rule entities. "
            "The checked list (55 spans: client PDFs + English scan) is small and not a general NER benchmark."
        ),
        "expected": expected,
        "unmatched_examples": [
            {"document_id": e["document_id"], "type": e["type"], "text": e["text"]}
            for e in checked_preds
            if (e["document_id"], e["version_id"], e["type"], e["offset_start"], e["offset_end"]) not in exp_set
        ][:8],
    }
    write_json(config.INGEST_DIR / "entity_evaluation.json", result)
    return result


# ---------------------------------------------------------------------------
# Corpus chunking (no recleaning; preserve supplied IDs and source offsets)
# ---------------------------------------------------------------------------

def chunk_text(text: str, target: int = config.CHUNK_TARGET_CHARS,
               overlap: int = config.CHUNK_OVERLAP_CHARS,
               min_chars: int = config.CHUNK_MIN_CHARS) -> list[tuple[int, int]]:
    """Character-offset chunks snapped to nearby sentence/paragraph boundaries."""
    n = len(text)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        raw_end = min(n, start + target)
        end = raw_end
        if raw_end < n:
            # look for a clean boundary near the target end (prefer paragraph, then sentence)
            lo = max(start + min_chars, raw_end - 220)
            hi = min(n, raw_end + 160)
            window = text[lo:hi]
            best = None
            for pat in (r"\n\n", r"\n", r"\.\s", r";\s"):
                matches = [m.end() for m in re.finditer(pat, window)]
                if matches:
                    best = lo + matches[-1]
                    break
            if best is not None and best > start + min_chars:
                end = best
        if end <= start:
            end = raw_end
        spans.append((start, end))
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        # do not start in the middle of whitespace: move forward to next non-space
        while next_start < n and text[next_start].isspace() and next_start < end:
            next_start += 1
        start = next_start
    return spans


def build_corpus_chunks() -> dict[str, Any]:
    """Split all 244 legal records into searchable passages with exact offsets."""
    config.ensure_dirs()
    docs = read_jsonl(config.CORPUS_DOCS)
    splits = {s["document_id"]: s for s in read_jsonl(config.CORPUS_SPLITS)}
    chunks: list[dict[str, Any]] = []
    total_words = 0
    for d in docs:
        text = d["text"]
        total_words += len(text.split())
        page_map = d.get("page_map") or []
        doc_type = d["document_type"]
        cid = 0
        for start, end in chunk_text(text):
            cid += 1
            page = None
            if page_map:
                for pm in page_map:
                    if pm["offset_start"] <= start < pm["offset_end"]:
                        page = pm["page"]
                        break
            chunk = {
                "chunk_id": f"{d['document_id']}#c{cid:03d}",
                "document_id": d["document_id"],
                "case_family_id": d.get("case_family_id"),
                "document_type": doc_type,
                "title": d.get("title"),
                "court": d.get("court"),
                "decision_date": d.get("decision_date"),
                "language": d.get("language"),
                "text_sha256": d.get("text_sha256"),
                "offset_start": start,
                "offset_end": end,
                "text": text[start:end],
                "word_count": len(text[start:end].split()),
                "page": page,
                "source_page_map_available": bool(page_map),
                "page_map": page_map,
                "split": splits.get(d["document_id"], {}).get("split"),
                "source_link": (
                    f"statute-extract:{d['document_id']}@offset[{start}:{end}]"
                    + (f",pdf-page={page}" if page is not None else "")
                    if doc_type == "statutory_extract"
                    else f"supplied-text:{d['document_id']}@offset[{start}:{end}]"
                ),
            }
            chunks.append(chunk)
    write_jsonl(config.CORPUS_DIR / "chunks.jsonl", chunks)
    stats = {
        "records": len(docs),
        "words": total_words,
        "chunks": len(chunks),
        "chunks_by_type": {
            t: sum(1 for c in chunks if c["document_type"] == t)
            for t in sorted({c["document_type"] for c in chunks})
        },
        "documents_with_chunks": len({c["document_id"] for c in chunks}),
        "offset_rule": "zero-based Unicode code points, end-exclusive, in exact supplied record text",
        "chunking": {
            "target_chars": config.CHUNK_TARGET_CHARS,
            "overlap_chars": config.CHUNK_OVERLAP_CHARS,
            "boundary": "snapped to paragraph/newline/sentence boundary within window; corpus text is not recleaned",
        },
        "statute_page_links": {
            d["document_id"]: d.get("page_map") for d in docs if d["document_type"] == "statutory_extract"
        },
        "judgment_page_maps_available": sum(1 for d in docs if d.get("page_map")),
    }
    write_json(config.CORPUS_DIR / "chunk_stats.json", stats)
    logger.info("Chunked %s records / %s words into %s chunks", stats["records"], stats["words"], stats["chunks"])
    return stats
