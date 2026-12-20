# Vaidh — local legal evidence workspace (Applied AI assignment baseline)

One local Python + Streamlit app for the Vaidh Applied AI assignment pack. It runs on CPU, uses local pretrained models and transparent rules, needs no login, no paid API and no personal account. The supplied `data/` pack is kept intact and treated as read-only. Everything here is built from the assessment pack (synthetic documents, scans and meetings); it is **not verified legal advice or a certification of current law**.

## What is in the folder

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point (4 tabs: Documents & OCR, Search & Answer, Reranker, Client Review & Meetings) |
| `vaidh/` | Modules: `ingestion`, `search`, `evaluation`, `graph`, `reranker`, `answering`, `meeting_model`, `minutes`, `comparison`, `claims`, `matter_access`, `scenario_checks`, UI modules `ui_*` |
| `scripts/` | Reproducible steps `01`–`08` and `run_all.py` |
| `annotations/checked_pairs.jsonl` | 80 manually checked question/passage/label rows (20 questions, 8 train families + 2 held-out validation families) |
| `artifacts/` | Saved outputs: ingestion/OCR, corpus, indexes, evaluation JSONs, trained reranker files, meeting model, predictions, logs, measurements, caches |
| `reports/TECHNICAL_REPORT.md` | Technical report (≤ 2 pages), rendered to `reports/TECHNICAL_REPORT.pdf` |
| `tests/test_core_invariants.py` | Focused pytest checks for isolation, duplicates/versions, claim non-leakage, caches, reranker pooling, and meeting context/labels |
| `data/` | Supplied assessment pack — do not edit. `DATA_FORMAT.md`, `dataset_statistics.json`, `data/required_inputs.json` explain it |

## Models chosen (all local, CPU)

| Component | Model / method | Notes |
| --- | --- | --- |
| Hindi + English OCR | EasyOCR 1.7.2, `en` and `hi,en` recognisers | Models cached in `~/.EasyOCR`; used only for the two image-only controlled scans |
| Dense retrieval | `sentence-transformers/all-MiniLM-L6-v2`, frozen mean-pooled vectors, 384-d | Deterministic hashing fallback exists (`backend = hashing_fallback`) if the model cannot be loaded; label is always shown |
| Sparse retrieval | BM25Okapi over the same 6,864 chunks | Pure Python rank_bm25-style implementation in `vaidh/search.py` |
| Hybrid | Reciprocal Rank Fusion (k = 60) of Sparse and Dense top-60 candidate lists | Filters applied before scoring/fusion |
| Reranker | `StandardScaler` + `LogisticRegression(class_weight="balanced")` over 4 features: BM25 score, dense cosine, query-term coverage, normalised passage length | Two frozen configurations (`full_with_hard_negatives`, `no_hard_negatives` ablation) |
| Meeting-role span classifier | `prajjwal1/bert-mini` (4-layer BERT, 11.2M parameters, 128-token context window) with a 12-label sequence-classification head; fine-tuned with cross-entropy weighted by inverse train-class frequency (weights from the train split only) | Same architecture, label map, spans and context rule before and after fine-tuning; two settings (lr 1e-4 / 4 epochs and lr 5e-5 / 3 epochs) are compared only on the 10 dev meetings |
| Answering | Extractive sentence selection from retrieved passages with citation markers and limiting/contradicting evidence | Returns `insufficient_evidence` when dense cosine < 0.20 and query-term coverage < 0.35 (or coverage < 0.12 without dense) |
| NER / comparison / claims | Transparent rules (`vaidh/ingestion.py`, `comparison.py`, `claims.py`) | Rules are auditable; limitations are recorded and shown |

## Installation

Tested with Python 3.12 on Windows CPU-only.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  POSIX: source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Important notes:
- Install `torchvision==0.17.0` **before** `easyocr` (EasyOCR 1.7.2 imports torchvision).
- Keep `numpy==1.26.4` (installing EasyOCR may upgrade numpy to 2.x and break torch 2.2; re-pin `pip install numpy==1.26.4` if that happens).
- First run downloads local model weights from the internet (Hugging Face `all-MiniLM-L6-v2`, `prajjwal1/bert-mini`; EasyOCR `en`/`hi` weights). After that the app works offline from the local caches. No API keys or accounts are needed.
- If a model cannot be loaded, the app shows the failing step and keeps a usable baseline (Sparse search / hashing embeddings) where applicable.

## Startup

```bash
streamlit run app.py
```

Open the printed local URL (default `http://127.0.0.1:8501`). In the sidebar choose the client folder (`matter-a` or `matter-b`) and, for Client A, which reply version is current (`v1` at start, `v2` corrected copy).

## Indexing, training and evaluation

Run the whole pipeline in order (about 30 minutes on this 8-core CPU: dense embedding of 6,864 passages took 514 s; meeting training grid took about 21 minutes):

```bash
python scripts/run_all.py
# optional: --skip-embeddings if artifacts/index/dense_embeddings.npy exists
# optional: --skip-meeting-train if artifacts/meeting/final_model exists
```

Or step by step:

```bash
python scripts/01_prepare_documents.py   # 4 public pages, OCR + CER, entities, 5 client PDFs, duplicate check, 6,864 chunks over 244 records / 1,000,000 words
python scripts/02_build_indexes.py       # BM25 index + MiniLM dense embeddings (514 s)
python scripts/03_make_checked_pairs.py  # writes annotations/checked_pairs.jsonl (80 rows) + summary
python scripts/04_evaluate_search.py     # Sparse/Dense/Hybrid + graph off/on evaluation, filter demo
python scripts/05_train_reranker.py      # validation selection, freeze, public evaluation on shared 20-passage Hybrid pools
python scripts/06_train_meeting_model.py # initial vs fine-tuned on train/dev/public_eval; saves models, logs, evaluation
python scripts/07_evaluate_review.py     # claim checks, review-example check, scenarios, Client A predictions/minutes, demo answers
python scripts/08_measure_performance.py # per-method timing, cache optimisation before/after, RAM
```

Logs are written under `artifacts/logs/`. The meeting model uses the 4-layer `prajjwal1/bert-mini` instead of a 6-layer MiniLM because full fine-tuning of the 6-layer model was ~6.5 min/epoch on this CPU; the 4-layer model completed the 7-epoch tuning grid in about 21 minutes and reached public_eval macro-F1 0.7541 (initial 0.0523).

## Artifacts produced

| Artifact | Content |
| --- | --- |
| `annotations/checked_pairs.jsonl` | 80 manually read rows: `row_id, question_id, question, passage_id, document_id, offset_start, offset_end, label, reason, family_label, question_split, hard_negative, passage` |
| `artifacts/ingestion/` | `documents.json` (pages, entities, client docs, hashes), `ocr_evaluation.json`, `entity_evaluation.json`, `failed_step.json` |
| `artifacts/corpus/` | `chunks.jsonl` (6,864 passages with IDs and offsets), `chunk_stats.json`, `registry.json` |
| `artifacts/index/` | `bm25.pkl`, `dense_embeddings.npy`, `chunk_ids.json`, `index_meta.json` |
| `artifacts/search_eval/` | `search_metrics.json`, `filter_demo.json`, `demo_answers.json` |
| `artifacts/graph/` | `graph.json` (12 records, 34 nodes, 14 evidence edges), `graph_evaluation.json` |
| `artifacts/reranker/` | `model_full_with_hard_negatives.joblib`, `model_no_hard_negatives.joblib`, `freeze_manifest.json`, `validation_results.json`, `training_log.json`, `public_eval_results.json`, `pairs_summary.json` |
| `artifacts/meeting/` | `initial_model/`, `final_model/`, `evaluation.json`, `predictions_public_eval.jsonl`, `predictions_public_eval_initial.jsonl`, `predictions_dev*.jsonl`, `training_log.json`, `client_a_predictions.json`, `client_a_minutes.json` |
| `artifacts/claims/` | `claim_predictions.json`, `review_example_check.json` |
| `artifacts/scenario_checks/` | `scenario_results.json` |
| `artifacts/performance/` | `performance_results.json` |
| `artifacts/cache/<matter>/` | Matter-scoped caches (`search/`, `meeting/`, `isolation_probe/`) written only after ownership checks |
| `artifacts/logs/` | Step logs |

## Reset / clean state

- **Demo state only** (in the app sidebar): *Reset demo state* restores response v1 as current for Client A, clears matter-scoped caches and the current search result.
- **Rebuild artifacts**: delete the generated folders and re-run the pipeline:
  ```bash
  rm -rf artifacts annotations
  python scripts/run_all.py
  ```
- `data/` is never modified, so there is nothing to restore there.
- Model download caches live in `~/.EasyOCR` and the Hugging Face cache outside the project; they contain no project secrets.

## Matter isolation and assumptions

- Ownership is enforced in `vaidh/matter_access.py` for documents, meeting transcripts, generated minutes and caches. Public law (the 244-record corpus) is shared. Client A's meeting (`matter-a-meeting`) is private Client A evidence even though it sits in the `public_eval` split.
- Cache keys include matter ID and the active version hashes of that matter's documents; selecting response v2 changes the version key. A cache lookup for another matter returns nothing before any payload is read.
- The supplied `A-CEDAR-741` marker stays inside Client A's private note; Client B outputs and caches must not contain it. This is checked by `scope-a`, `scope-b` and the isolation checks.
- Client A comparison starts with response **v1** active (original 28 March 2026). Selecting **v2** makes the corrected copy (30 March 2026) current for new answers. Old citations to v1 always open v1 and show a newer-version notice. The petition's payment date stays **missing** (stated only as "on receipt of the amount").
- Stop-word / rule choices and thresholds are documented in `vaidh/config.py` and `answering.py`; these are baseline choices, not tuned claims. They are kept simple for later Antigravity improvements.
- The 10 public search cases, their reference passages and cases are excluded from reranker training, including quoted copies (the `family-a330c08ff684ecce` train family was removed after a 12-gram overlap check against reference passages; validation families are fully held out).
- Answers are extractive and cite exact passages. A party assertion is never labelled a court finding. Answers say "the supplied evidence does not answer this question" when evidence is weak.
- Known limitations are reported in `artifacts/` JSON files and in `reports/TECHNICAL_REPORT.md` (for example Hindi OCR digit ordering, reranker validation-vs-public mismatch, Q06/Q10 zero scores under the declared matching rule, low-resource CPU training trade-off).

## Focused tests

```bash
python -m pytest tests/test_core_invariants.py -v
```

Tests leave `data/` and `artifacts/` untouched (writes go to temporary directories).

## Technical report

See `reports/TECHNICAL_REPORT.md` and `reports/TECHNICAL_REPORT.pdf` (2 A4 pages, all numbers checked against saved artifacts).
