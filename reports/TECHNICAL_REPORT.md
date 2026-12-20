# Vaidh Applied AI baseline — Technical Report

*Numbers come from saved `artifacts/` (rounded where shown). Local CPU-only Python 3.12 / Streamlit app; supplied `data/` is read-only; `python scripts/run_all.py` reproduces the pipeline. Synthetic data, not legal advice.*

**Models.** EasyOCR 1.7.2 (`en`, `hi,en`); BM25Okapi + frozen mean-pooled `all-MiniLM-L6-v2` (384-d), Hybrid RRF k=60, labelled hashing fallback; `StandardScaler` + `LogisticRegression(class_weight="balanced")` reranker on BM25 score, dense cosine, term coverage and log length; `prajjwal1/bert-mini` (4 layers, 11.2M parameters, 128 tokens, 12 labels, inverse-frequency weighted cross-entropy) meeting classifier; rules for entities, comparison, claims and answer guard. Code is in `vaidh/`.

## 1. Documents, OCR, entities, corpus

Processed only the 4 named public pages + 5 client PDFs. Native: Contract Act p31 (7 entities), Hindi p2 (0 entities). EasyOCR vs `ocr_ground_truth.jsonl` (CER exact / normalised, NFC + whitespace collapse): English **0.0157 / 0.0094** (full stop read as colon, wrapped word order changed); Hindi **0.0909 / 0.0879** (Devanagari digits misread, dropped/duplicated words); mean **0.0533 / 0.0487** (n = 2 scans). Negation and amounts survived.

Rule entities: **55/55 checked entities**, exact spans/labels, precision = recall = F1 = **1.000** (small rule-friendly set; Hindi dates/amounts missed). The Hindi duplicate is byte-identical (`identical_duplicate_keep_alias_only`); alias kept. Client A reply v1 (`8a8354cf5f82b2c6…`) and v2 (`a4abdfb3a28f40dd…`) are immutable; v2 can be current while old v1 citations open v1 and flag the newer copy. Petition payment date stays **missing**.

Chunks (1,000-char target, 160 overlap; no recleaning): **6,864 passages** (6,833 judgment, 31 statute) over **244 records / 1,000,000 words**, with IDs and offsets. Statutes link to supplied pages; judgments open text + offsets (no page maps).

## 2. Search, graph and answers

BM25 vocabulary 24,008 (build 1.43 s); dense 6,864 × 384 vectors built in 514 s. Ten supplied cases, declared matching rule (≥50% of shorter span, ≥100 chars), filters before scoring, references never inserted. Recall@5 / MRR@5: **Sparse 0.80 / 0.5833**, **Dense 0.70 / 0.4283**, **Hybrid 0.80 / 0.4750**. Q06/Q10 score 0. Statutory extracts (null court/date metadata) are excluded by court/date filters (Q09 uses `document_type=statutory_extract`; a court filter blocks the Arbitration Act link) and included when the filter is null.

Graph: **12 public records** (3 statutes, 9 judgments), **34 nodes**, **14 edges** (6 `mentions_case`, 5 `mentions_law_section`, 3 `section_in_extract`) with exact quotes/offsets. Fixed cases Q09, Q04, Q10; Hybrid fixed, graph off vs on: Recall@5 **0.6667 vs 0.6667**, MRR@5 **0.4444 vs 0.4444**. Q09/Q04 unchanged (linked docs already in seeds); Q10 gained 2 traced passages but stayed 0, and its statute link was blocked by null court metadata.

Answers are extractive, with numbered citations, limiting evidence and `insufficient_evidence` when dense cosine < 0.20 and coverage < 0.35 (coverage < 0.12 without dense). All 10 supplied questions are answered; an unrelated query returns `insufficient_evidence`.

## 3. Passage reranker

`annotations/checked_pairs.jsonl`: **80 manually read rows, 20 questions** — 64 train/16 questions over **8 families**, 16 validation/4 questions over **2 fully held-out families**, 20 hard negatives. Excluded: `public_eval` cases/references and train family `family-a330c08ff684ecce` (12-gram overlap). Validation only: `full_with_hard_negatives` C=0.1 MRR@5 **0.875**; ablation `no_hard_negatives` (hard-negative train rows removed) C=10 MRR@5 **1.000**, so preferred = `no_hard_negatives`. Both were refitted on train rows, frozen, then scored on one shared Hybrid pool (20/query). Recall@5 / MRR@5: Hybrid **0.80 / 0.4750**; frozen full **0.80 / 0.5333**; validation-preferred ablation **0.70 / 0.4500**. Honest negative result: validation chose the ablation, but publicly the full model is better and the ablation loses Q01; Q09 MRR rises 0.333→1.000 for the full model. Q06/Q10 stay 0. Selection used validation only.

## 4. Meeting-role model and Client A minutes

Context rule (same before/after): previous 22 words + `[CTX]` + target span + `[CTX]` + next 22 words, max 128 tokens; transcripts from `source_file`; no labels, split IDs, origin or reference outputs. Splits: train 80 meetings/3,893 spans, dev 10/316, public_eval 10/337. Initial baseline = same architecture, randomised 12-label head. Dev tuning (weighted CE): lr 1e-4/4 epochs → dev macro-F1 **0.7364**; lr 5e-5/3 epochs → 0.5667. First kept.

**Public_eval macro-F1: initial 0.0523 → fine-tuned 0.7541** (+0.7018); dev 0.0492 → 0.7364; micro 0.1365 → 0.7211. Undefined F1 = 0. Fine-tuned per-class (n = reference count; initial F1 is 0 except DOCUMENT_STATUS .191, ACTION_ITEM .032, RECOMMENDATION .250, SCHEDULED_EVENT .155):

| Role | n | P/R/F1 | Role | n | P/R/F1 |
| --- | --- | --- | --- | --- | --- |
| OTHER | 34 | .396/.618/.483 | DECISION | 37 | .581/.486/.529 |
| FACT | 41 | .500/.317/.388 | RECOMMENDATION | 45 | .872/.756/.810 |
| LEGAL_REFERENCE | 16 | .941/1/.970 | OPEN_QUESTION | 24 | .880/.917/.898 |
| LEGAL_INTERPRETATION | 13 | 1/1/1 | RISK | 14 | .778/1/.875 |
| DOCUMENT_STATUS | 16 | .429/.375/.400 | SCHEDULED_EVENT | 16 | 1/.938/.968 |
| ACTION_ITEM | 58 | .828/.828/.828 | DEADLINE | 23 | .821/1/.902 |

Weakest fine-tuned roles: FACT, DOCUMENT_STATUS, OTHER, DECISION. Saved: `initial_model/`, `final_model/` (44.7 MB), `evaluation.json`, `training_log.json`, prediction JSONLs.

Client A minutes use only **predicted** roles over 45 spans (DECISION 8, ACTION_ITEM 8, RECOMMENDATION 7, DEADLINE 5, DOCUMENT_STATUS 4, RISK 3, FACT 2, OTHER 8; 19 with confidence <0.5). Missing assignees/deadlines stay “not stated”, suggestions stay out of actions, and later negative/deferred decisions are linked. Errors remain (two dates predicted DEADLINE; one action missed); minutes are a baseline. Client A meeting data, predictions, minutes and caches are private `matter-a` evidence even though in `public_eval`; Client B never receives them.

## 5. Claims, isolation, failure, optimisation

Claim checker input = claim + permitted cited evidence only; `reference_status` is for scoring only. C01–C09: **accuracy 9/9 (1.0)**, 3 supported / 6 unsupported / 0 needs review, supported accepted 3/3, **false acceptance 0/6**. C03/C04 counterfactual passes; C07 rejected as wrong-matter without opening other client text; party assertions are never reported as court findings. Limits: rules fit these nine patterns; paraphrases may need review.

Scenario checks pass **5/5**: duplicate alias; revision (v1→v2 date 28→30 March, old link stays v1 and flags newer, restore v1); scope A (sentinel `A-CEDAR-741` in A evidence, no B markers); scope B (B docs only; A document, meeting, caches denied/empty); failure (corrupt PDF → `failed_step=open_pdf`; dense disabled → labelled Sparse degradation `failed_step=load_dense_index`, 3 usable results). `review_example.json` was used only for checking: values and offsets match.

Optimisation (8 logical CPUs, 10 supplied queries, full corpus, Hybrid, per-query filters, top_k=10, model load excluded): uncached mean **33.37 ms** (median 32.91). Added a matter-scoped persisted result cache (key = matter, question, filters, method, top_k, active versions) + in-memory query-embedding reuse: cold request 36.78 ms, warm repeat **10.76 ms** — **~3.1× faster**, **identical top-5 chunk IDs on 10/10 queries**. RSS 44.9 → 420.0 MiB after model load, 425.7 cached; latency gain only. Matter/version keys prevent stale or cross-client reuse. At 10× corpus, dense query time stays flat while RAM and build time grow linearly.

## 6. Limitations and Antigravity seams

Rules fit synthetic patterns (seam: `ingestion.extract_entities`, `claims.py`). BM25 beats frozen MiniLM passage MRR; guards and chunk boundaries are simple (`search.py`, `answering.py`). Reranker data is tiny (64 rows) with validation/public disagreement; add checked families/features in `reranker.py`. The 4-layer meeting encoder was chosen for CPU time (6-layer MiniLM took about 6.5 min/epoch); class weaknesses pass into minutes (`MEETING_BASE_MODEL`, `TUNING_RUNS`, `minutes.py`). No broad tests, extra integrations or extensive tuning, as requested. Private access goes through `matter_access.py`; the UI hides other-matter claims, scenario details and Client A meeting material.
