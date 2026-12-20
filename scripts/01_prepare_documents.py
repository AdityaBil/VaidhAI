"""Task 1 pipeline: process the 4 public sample pages + 5 client PDFs, evaluate OCR/entities, chunk corpus."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import ingestion


def main() -> None:
    ing = ingestion.process_documents()
    ocr = ingestion.evaluate_ocr()
    stats = ingestion.build_corpus_chunks()
    ent = ingestion.read_json(ingestion.config.INGEST_DIR / "entity_evaluation.json")
    print(json.dumps({
        "public_pages": [{"document_id": d["document_id"], "page": d["page"], "method": d["method"], "chars": d["chars"],
                          "entities": len(d["entities"])} for d in ing["public_pages"]],
        "client_documents": [{"document_id": d["document_id"], "version_id": d["version_id"], "hash_matches_manifest": d["hash_matches_manifest"]}
                             for d in ing["client_documents"]],
        "duplicate_check": ing["duplicate_check"],
        "ocr_summary": ocr["summary"],
        "ocr_items": [{"doc": r["document_id"], "language": r["language"], "cer_exact": r["cer_exact"],
                       "cer_normalised": r["cer_normalised"],
                       "cer_postprocessed_normalised": r.get("cer_postprocessed_normalised"),
                       "negation_preserved": r["negation_preserved"]} for r in ocr["items"]],
        "entity_evaluation": {k: ent[k] for k in ("checked_reference_entities", "returned_entities_on_checked_docs",
                                                   "exact_span_and_label_matches", "precision", "recall", "f1")},
        "corpus": stats,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
