# Dataset file formats

All paths are relative to the student-pack folder. The PDF defines what to build; this guide describes the files. There is one canonical meeting annotation format and no nested dataset ZIP.

## Legal library

`data/clean_corpus/documents.jsonl` has 244 records and exactly 1,000,000 whitespace-separated text words. Each row includes document_id, case_family_id, document_type, title, court, decision_date, language, text, word_count, text_sha256, provenance and source/page-map metadata. Null metadata is unknown. Keep the supplied text and IDs unchanged; record offsets for your chunks.

`data/clean_corpus/splits.jsonl` maps document_id/case_family_id to train, dev, public_eval or shared_public_reference. Search indexes all records. Create Task 3 training examples from train cases; keep public questions, cases and reference passages out of training, including reference text quoted inside other cases. Hold out complete families, their questions and passages for validation, with at least three distinct questions from at least two case families and relevant/irrelevant passages for each. Validation rows may come from the 60 total pairs; no extra annotation is required. Legal dev relevance labels are not supplied; additional dev annotation is optional and must not update weights.

Create at least 60 checked question–passage pairs using at least ten distinct questions from five train case families. Save question_id, question, exact passage, document_id, offsets or source-linked passage ID, label (1 relevant / 0 irrelevant) and reason. Each question needs relevant and irrelevant passages, including misleading hard negatives. Twenty questions with three passages each is only a counting example. More rows are optional; duplicates do not count. Select settings/preferred ablation on validation MRR@5; train both final configurations and freeze them before public evaluation.

## Search evaluation

`data/evaluation/retrieval_queries.jsonl` contains nine written questions Q01–Q09 and petition case Q10. Fields identify question, input_type, corpus_scope and court/date/document-type restrictions; null means no filter. Q10 identifies Client A's petition. Read that petition to derive/display a question without typing; keep it fixed across compared methods.

`retrieval_reference_passages.jsonl` provides known positive passages, not an exhaustive relevance inventory. Each query lists document_id, text_sha256, exact_text and offset_start/offset_end. Task 2 compares Sparse, Dense and Hybrid and uses a small graph subset for three cases including Q09. Task 3 compares Hybrid with both frozen rerankers on all ten cases.

For each public reranking question, retrieve up to 20 Hybrid candidate passages, or all available if fewer. Use that exact pool for both rerankers. Compare the first five from Hybrid's original order and both reranked orders using Recall@5 and MRR@5. Never insert missing known-positive reference passages into a pool. Save per-question scores and ten-question averages. Fix matching before comparison: document scoring matches document_id and deduplicates before the top five; passage scoring requires the same source/version and a declared reference-span overlap rule. Count each reference once. Exact chunk boundaries need not match; tiny overlap alone is insufficient.

## PDF and client sources

`data/required_inputs.json` lists exact files/pages. Process only English Contract Act page 31, Hindi page 2 and page 1 of each synthetic scan, plus all five one-page client PDFs. These are physical viewer page numbers starting at 1, not printed page labels. English page 31 means that single page, not pages 1–31. Retain other statute pages for source inspection; full-statute OCR is unnecessary. The Hindi duplicate tests identical uploads.

`data/document_manifest.json` records document IDs, file paths, hashes, versions, source/synthetic status and matter ownership. Client A's original reply is response_v1.pdf (28 March); the corrected reply is response_v2.pdf (30 March). Old links remain tied to their original copy. The petition omits its receipt date. A matter is a client's work folder; shared public law remains available to both, while each client's private evidence and reused outputs must stay separate. This includes meeting transcripts, generated minutes and cached model outputs. Client A's public_eval meeting is private A evidence; public_eval names an evaluation split, not permission for Client B to access it.

Judgment originals have no court-PDF page maps: open the supplied text and offsets. Statutory extracts have maps to physical pages in the supplied originals. Offsets are zero-based Unicode code points, end-exclusive, in exact source text. Different PDF extractors may change line breaks/ligatures; record your own mapping if needed.

## Meeting annotations

`data/meetings/meeting_manifest.jsonl` lists all 100 transcript paths/hashes, scenario families, matter_id, scope and split. There are **80 train / 10 dev / 10 public_eval** meetings. Client A's client_a_meeting.txt remains unchanged, belongs to public_eval and is private Client A evidence in the application. Other synthetic meeting scenarios are assessment examples, not Client A/B evidence.

All meeting data is in `data/meetings/`. Start with `train.jsonl` (80 training meetings), `dev.jsonl` (10 validation meetings) or `public_eval.jsonl` (10 evaluation meetings). These are the only annotation files. The `.txt` transcripts are source copies of those same meetings, not a second dataset. Each row contains meeting_id, source_file, split, source_sha256, meeting_date and ordered spans. Load source_file relative to the student-pack root to obtain the full transcript and surrounding context. Full transcripts are stored once as .txt files; the JSONL does not embed a second transcript copy. Quoted span text remains part of the labels for source checking. A span contains span_id, turn_id, speaker, text, offset_start, offset_end and exactly one label. Some provenance fields such as origin/original_turn_id are retained; they are not model inputs. Join meeting_id to document_id in the manifest. A turn is a numbered speaker message; a semantic span is a passage with one primary role.

`data/meetings/label_schema.json` fixes the 12 IDs/names. `data/meetings/ANNOTATION_GUIDE.md` explains definitions, boundaries and context. Roles are FACT, LEGAL_REFERENCE, LEGAL_INTERPRETATION, DOCUMENT_STATUS, ACTION_ITEM, DECISION, RECOMMENDATION, OPEN_QUESTION, RISK, SCHEDULED_EVENT, DEADLINE and OTHER.

There are 4,546 spans (3,893 train / 316 dev / 337 public_eval). After loading source_file as transcript, every span satisfies text == transcript[offset_start:offset_end]; spans are ordered and nonoverlapping and cover all spoken non-whitespace characters. Supplied boundaries may be used; no segmentation model or new annotation work is required. Train on train and tune only on dev. Explain the initial predictor; an initialised 12-label classification head is acceptable. Keep architecture, label mapping, spans and context rules the same before/after fine-tuning, and compare predictions on the same public_eval spans using macro-F1 over all 12 classes. Report per-class precision/recall/F1 and reference counts; use 0 for undefined F1. Do not provide gold labels, annotation-origin metadata, split IDs or reference outputs as model features.

Generate Client A minutes from predictions with supporting passages, preserving missing assignees/deadlines and later revisions/cancellations. One meeting model is fine-tuned; downstream extraction/summarisation may use existing models or rules. All meetings are fictional, with provisional labels and recurring templates. Named laws/judgments are fictional research leads, not verified applicable legal advice. Twelve audited OTHER → ACTION_ITEM corrections are applied; source text and offsets are unchanged.

## Other checked references

- `data/references/ocr_ground_truth.jsonl`: authored Unicode transcriptions for the two controlled synthetic scans, not the original statute pages or NER labels. Declare whitespace/Unicode normalisation for CER.
- `data/references/review_example.json`: expected payment fields and source evidence for checking only. Dynamically extract displayed comparison values from selected documents; never hardcode reference amounts/dates or use references to populate answers.
- `data/references/claim_checks.jsonl`: nine cases C01–C09, each with claim, matter_id, cited_evidence and reference_status. Predict from the claim/permitted evidence first; use reference_status only for scoring. The three supported_as_party_assertion cases map to supported; the other six map to unsupported. Needs review is undecided, counted separately and not correct for accuracy. C03/C04 keep the 28 March claim fixed while changing cited evidence from the original to the corrected reply. C07 tests rejecting another client's source without exposing its private text.
- `data/scenario_checks.json`: duplicate, corrected-copy, isolation and failure scenarios, not a prescribed API.

`dataset_statistics.json` gives corpus/meeting/class counts. `file_manifest.json` gives byte sizes and SHA-256 hashes for every supplied file except itself. Source law/attribution remains with the original publishers; source text and synthetic labels are not an independent legal-expert certification.
