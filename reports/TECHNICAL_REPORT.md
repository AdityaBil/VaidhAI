# Vaidh Applied AI — Technical Report

*Numbers come from saved `artifacts/` (rounded where shown). Runtime Streamlit app is local and CPU-only; offline indexing/fine-tuning optionally uses CUDA (RTX 2050, 4 GB VRAM, fp16). Supplied `data/` is read-only; `python scripts/run_all.py` reproduces the pipeline. Synthetic data, not legal advice.*

**Models.** EasyOCR 1.7.2 (`en`, `hi,en`, raw primary + labelled optional Devanagari digit/punctuation normaliser); BM25 (`k1=1.2, b=0.75`) + frozen CLS-pooled `BAAI/bge-base-en-v1.5` (768-d, `max_len=512`), Weighted RRF (`k=40, w_sparse=0.5`), labelled hashing fallback; `PairwiseLinearRanker` (`StandardScaler` + L2 logistic regression on `x_pos - x_neg` within query) over 7 non-collinear features; fine-tuned **`BAAI/bge-base-en-v1.5`** (12 layers, 109M params, `v2_meta_wide`, `max_len=256`, 12 labels, dampened class weights `α=0.5`, label smoothing `0.05`); transparent rules for entities, comparison, claims and answer guard. Code is in `vaidh/`.

## 1. Documents, OCR, entities, corpus

Processed only the 4 named public pages + 5 client PDFs. Native: Contract Act p31 (9 entities, up from 7 after `s./sec.` patterns); Hindi p2 (0 entities — broken legacy `ABCDEE+Arial Unicode MS` `ToUnicode` CMap). EasyOCR vs `ocr_ground_truth.jsonl` (raw CER exact / normalised, NFC + whitespace collapse): English **0.0157 / 0.0094**; Hindi **0.0909 / 0.0879** (Devanagari digits read as Devanagari, `2026` as `२O२6`, visarga/danda confusions); mean **0.0533 / 0.0487** (n = 2). Raw CER remains primary; an explicitly labelled optional post-processor (`normalize_ocr_text`) lowers Hindi norm CER to **0.0000** (mean **0.0095 / 0.0047**). Image preprocessing (grayscale, CLAHE, Otsu) did not beat raw `dpi=200`.

Rule entities: **55/55 checked entities**, exact spans/labels, P = R = F1 = **1.000** (`ocr-hi` p1 now extracts 2 Hindi rupee amounts). Hindi duplicate is byte-identical (`identical_duplicate_keep_alias_only`); alias deduplicated. Client A reply v1 (`8a8354cf5f82b2c6…`) and v2 (`a4abdfb3a28f40dd…`) are immutable; old v1 citations open v1 and flag newer copy. Petition payment date stays **missing**.

Chunks (1,000-char target, 160 overlap; no recleaning): **6,864 passages** (6,833 judgment, 31 statute) over **244 records / 1,000,000 words**. Previously, `max_length=192` truncated **84.6%** of sampled chunks; raising `EMBED_MAX_LENGTH=512` eliminates truncation (**0.0%**).

## 2. Search, graph and answers

BM25 vocabulary 24,008 (`k1=1.2, b=0.75`, build 1.44 s); dense 6,864 × 768 vectors built on RTX 2050 fp16 in 88.4 s (vs 514 s CPU MiniLM). Model/BM25/RRF choices were selected on **48 non-public validation queries** (BM25 `k1=1.2` + `bge-base-en-v1.5` hit Dense MRR@5 **0.5910**, Hybrid **0.6094** vs MiniLM-192 **0.4948 / 0.5399**). Public_eval (10 supplied cases, declared rule ≥50% of shorter span and ≥100 chars, filters before scoring, references never inserted), Recall@5 / MRR@5: **Sparse 0.8000 / 0.5950** (doc 0.9500/0.9500), **Dense 0.5000 / 0.2950** (doc 0.9500/0.8167 — honest regression vs MiniLM 0.7000/0.4283 on these 10 queries despite beating it on 48 val queries), **Hybrid 0.8000 / 0.5417** (doc **1.0000 / 0.8833**, up from 0.80/0.4750). Q06/Q10 stay 0 (chunk coverage exists at rank 1–2; pure ranking miss).

Graph: **12 public records**, **41 nodes**, **18 edges** (6 `mentions_case`, 7 `mentions_law_section`, 5 `section_in_extract`, recovering Contract Act ss. 73 & 75 and filtering footnotes). Fixed cases Q09/Q04/Q10; Hybrid off vs on (`RRF_K=40`): Recall@5 **0.6667 vs 0.6667**, MRR@5 **0.4444 vs 0.4444** (`answer_off`/`answer_on` saved for all three; unchanged because Q09 is a statute seed with no outgoing edges, Q04's cited judgment is already in top 5, and Q10's top-5 seed has no outgoing edges). A separate diagnostic `Q01` demo traces `ONGC v. Saw Pipes -> Contract Act s. 74 -> statutory extract` (blocked under strict court/date filters, traversed unfiltered). Null-court statutory extracts stay excluded by strict court filters.

Extractive answers use numbered citations, limiting evidence and `insufficient_evidence` calibrated on 48 val vs 3 unrelated queries (`bge-base` cosine < **0.50** & coverage < 0.35, or coverage < 0.12 without dense). All 10 supplied queries are answered; an unrelated query (`max_cos=0.4224`) returns `insufficient_evidence`.

## 3. Passage reranker

Expanded `annotations/checked_pairs.jsonl` from 80 to **220 manually read rows, 48 questions** — 164 train / 36 questions over **18 families**, 56 validation / 12 questions over **6 fully held-out families**, 64 hard negatives (`public_eval`, references, and `family-a330c08ff684ecce` 12-gram overlap excluded). Replaced 4 collinear features + unregularised pointwise LR (which inverted `bm25_score` to `-0.608` at `C=10`) with **`PairwiseLinearRanker`** ([Joachims 2002](http://www.cs.cornell.edu/People/tj/publications/joachims_02c.pdf); BGE encoder [arXiv:2309.07597](https://arxiv.org/abs/2309.07597)) + **`zclean7`** (`bm25_z`, `cosine_z`, `term_coverage`, `idf_coverage`, `bigram_overlap`, `section_match`, `log_passage_length`) and **6-fold family GroupKFold CV**. Selection (train CV / held-out val MRR@5, never public): `no_hard_negatives` C=0.01 **0.9722 / 0.9167** (all 7 coefs positive, `neg_warn=[]`); `full_with_hard_negatives` C=0.03 **0.9398 / 0.9583** (`bm25_z=+0.628, cosine_z=+0.355, term_coverage=+0.368`, `neg_warn=[]`). Preferred (CV) = `no_hard_negatives`.

Public evaluation on one shared Hybrid top-20 pool per query (Recall@5 / MRR@5): **Hybrid 0.8000 / 0.5417**; validation-preferred **`no_hard_negatives` 0.8000 / 0.6583** (+0.1166 MRR@5 vs Hybrid, +0.2083 vs old ablation 0.4500); **`full_with_hard_negatives` 0.8000 / 0.7250** (+0.1833 MRR@5 vs Hybrid, hitting rank 1 on 7/8 matched queries; Q06/Q10 stay 0).

## 4. Meeting-role model and Client A minutes

Upgraded context rule (`v2_meta_wide`, identical before/after, leak-free: position bucket/%, `same_turn`/`new_turn`, `same_spk`/`chg_spk`, word length, `?` flag, ±2 neighbour spans, `[TGT]/[/TGT]`, **no speaker names, labels or split IDs**; `max_len=256`, dynamic bucketed padding). Splits: train 80/3,893, dev 10/316, public_eval 10/337. Dev tuning (`α=0.5`, label smoothing `0.05`, cosine LR, early stopping): `bert-mini` (`v0`) **0.7364** → `bert-small` `lr=3e-5` **0.8290** / `lr=5e-5` **0.8304** → **`BAAI/bge-base-en-v1.5`** `lr=3e-5`, best ep 2 → **0.8385** (RTX 2050 fp16, `353.3 s`, `3.7 GB` VRAM).

**Public_eval macro-F1: initial 0.0218 → fine-tuned 0.8306** (+0.8088; **+0.0765** vs baseline 0.7541, **+0.0293** vs `bert-small` 0.8013); dev 0.0267 → **0.8385**; micro **0.8101** (errors **94 → 64 / 337**). Per-class (initial F1 = 0 except `FACT` .176, `LEGAL_INTERPRETATION` .067, `RISK` .019):

| Role | n | P/R/F1 | Role | n | P/R/F1 |
| --- | --- | --- | --- | --- | --- |
| OTHER | 34 | .675/.794/.730 | DECISION | 37 | .659/.784/.716 |
| FACT | 41 | .722/.317/.441 | RECOMMENDATION | 45 | .927/.844/.884 |
| LEGAL_REFERENCE | 16 | 1/1/1 | OPEN_QUESTION | 24 | .958/.958/.958 |
| LEGAL_INTERPRETATION | 13 | .929/1/.963 | RISK | 14 | 1/.929/.963 |
| DOCUMENT_STATUS | 16 | .343/.750/.471 | SCHEDULED_EVENT | 16 | 1/.938/.968 |
| ACTION_ITEM | 58 | 1/.879/.936 | DEADLINE | 23 | .885/1/.939 |

Major gains over baseline: `OTHER` +0.247, `DECISION` +0.187, `ACTION_ITEM` +0.108, `RISK` +0.088. Optional dev-selected blend (`0.6 bge-base + 0.4 bert-small`) reached dev **0.8607** and `public_eval` **0.8451** (58/337 errors); single `bge-base` checkpoint (`418.6 MB`) is saved for clean runtime parity.

Client A minutes use **predicted** roles over 45 spans (ACTION_ITEM 10, DECISION 9, OTHER 9, DOCUMENT_STATUS 6, RECOMMENDATION 4, DEADLINE 4, FACT 3; **low-confidence <0.5 dropped 19 → 4**, `30/45` exact reference match). Missing assignees/deadlines stay “not stated”; hardened `minutes._reject_relation` keeps active actions active and links only the rejected demand-letter proposal (`S036 → S040`). Client A meeting data/caches stay private `matter-a` evidence.

## 5. Claims, isolation, failure, optimisation

Claim checker input = claim + permitted cited evidence only (`reference_status` never enters `check_claim`/`_resolve_evidence`). Hardened with NFKC ligature handling, passive-voice court attribution, and full-payment denial/polarity checks. C01–C09: **9/9 (1.000)**, 3 supported / 6 unsupported / 0 needs review, **false acceptance 0/6**, plus 5/5 extra synthetic stress checks.

Scenario checks pass **5/5** (duplicate alias, v1→v2 immutable citation, `scope-a`/`scope-b` with `A-CEDAR-741` isolated, corrupt PDF `open_pdf`, dense-disabled Sparse fallback `load_dense_index`). `review_example.json` values and offsets match.

Optimisation (CPU-only, 10 queries, full corpus, `bge-base-en-v1.5` Hybrid, `top_k=10`, model load excluded): uncached mean **152.07 ms** (median 140.42 ms); cold miss 137.23 ms; **warm matter-scoped cache repeat 9.44 ms** (median 8.93 ms, **~16.1× faster**, **10/10 identical top-5 IDs**). Process RSS: 43.3 → 759.3 MiB after load, 764.4 MiB cached. Cache keys include `engine.index_fingerprint` + matter + active version hashes. (In the secondary script loop, `hybrid` read 8.47 ms because the in-memory query-embedding cache stayed warm from the preceding `dense` loop.)

**UI & packaging.** Redesigned 4-tab Streamlit UI (`Documents`, `Search`, `Reranker`, `Client Review` with focused sub-tabs, light editorial styling, `pyarrow<26` compatibility for Python 3.12 + NumPy 1.26.4). Optionally deployed at `https://vaidhai.streamlit.app/`. Reused libraries and AI assistance are disclosed in `README.md`.

## 6. Regressions, limitations and next steps

**Honest negatives:** (1) `bge-base-en-v1.5` dense alone regressed on `public_eval` Q01–Q10 (0.50/0.295 vs MiniLM 0.70/0.428) despite beating MiniLM on 48 val queries — Hybrid + reranker more than compensate, reaching 0.6583 / 0.7250 MRR@5. (2) Image binarization/CLAHE slightly hurt Hindi OCR raw CER. (3) Legal-bigram BM25 and HGB rerankers overfit/hurt retrieval on real top-20 pools. (4) `deberta-v3-small` bf16 ran ~173 s/ep on RTX 2050 and was stopped early; `roberta-base` was also skipped. (5) Validation CV chose `no_hard_negatives` (0.6583) while held-out val and public both favoured `full_with_hard_negatives` (0.7250). (6) `FACT` recall (0.317), `DOCUMENT_STATUS` precision (0.343), Client A CPU meeting re-inference (`21.6 s` uncached; cached instant), and broken Hindi native PDF p2 CMap remain limits; synthetic templates may not reflect real transcripts. (7) **18/18** pytest invariants pass (`tests/test_core_invariants.py`), including reranker precomputed-embedding reuse (**123×** faster `evaluate_rerankers_public`).
