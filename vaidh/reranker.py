"""Task 3: lightweight passage reranker (features + logistic regression), ablation and frozen public evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .answering import content_tokens, term_coverage
from .evaluation import (load_queries, load_references, query_filters, query_question,
                         score_passage_ranking)
from .utils import get_logger, read_json, read_jsonl, sha256_text, tokenize, write_json, write_jsonl

logger = get_logger("vaidh.reranker", config.LOGS_DIR / "reranker.log")

FEATURES = [
    "bm25_z", "cosine_z", "term_coverage", "idf_coverage",
    "bigram_overlap", "section_match", "log_passage_length",
]
BASE4_FEATURES = ["bm25_score", "cosine_similarity", "term_coverage", "log_passage_length"]
ABLATION_NAME = "no_hard_negatives"
PREFERRED_NAME = "full_with_hard_negatives"
C_GRID = [0.01, 0.03, 0.05, 0.1, 0.3, 1.0, 3.0]
SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.|ss\.|article|art\.?|rule|order|clause)\s*(\d+[a-z]?)", re.I)


def _idf_coverage(question: str, passage: str, idf: dict[str, float]) -> float:
    qt = set(content_tokens(question))
    if not qt:
        return 0.0
    pt = set(tokenize(passage))
    tot = sum(idf.get(t, 1.0) for t in qt)
    hit = sum(idf.get(t, 1.0) for t in qt if t in pt)
    return float(hit / max(tot, 1e-9))


def _bigram_overlap(question: str, passage: str) -> float:
    qt = content_tokens(question)
    if len(qt) < 2:
        return 0.0
    pt = content_tokens(passage)
    qbg = set(zip(qt, qt[1:]))
    pbg = set(zip(pt, pt[1:]))
    return float(len(qbg & pbg) / max(len(qbg), 1))


def _section_match(question: str, passage: str) -> float:
    qs = {m.group(1).lower() for m in SECTION_RE.finditer(question)}
    if not qs:
        return 0.0
    ps = {m.group(1).lower() for m in SECTION_RE.finditer(passage)}
    ptoks = set(tokenize(passage))
    return float(sum(1 for n in qs if n in ps or n in ptoks) / len(qs))


class PairwiseLinearRanker:
    """L2-regularized pairwise linear ranker fitted on (x_pos - x_neg) within each question."""

    def __init__(self, C: float = 0.3, random_state: int = 42):
        self.C = C
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, fit_intercept=False, max_iter=2000, solver="lbfgs", random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray, qids: list[str]) -> "PairwiseLinearRanker":
        Xs = self.scaler.fit_transform(X)
        by_q: dict[str, list[int]] = defaultdict(list)
        for i, q in enumerate(qids):
            by_q[q].append(i)
        diffs, labs = [], []
        for idxs in by_q.values():
            pos = [i for i in idxs if y[i] == 1]
            neg = [i for i in idxs if y[i] == 0]
            for pi in pos:
                for ni in neg:
                    diffs.append(Xs[pi] - Xs[ni])
                    labs.append(1)
                    diffs.append(Xs[ni] - Xs[pi])
                    labs.append(0)
        self.clf.fit(np.asarray(diffs, dtype=np.float64), np.asarray(labs, dtype=np.int64))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X) @ self.clf.coef_[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.decision_function(X), -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p, p])


class FeatureExtractor:
    """Computes non-collinear per-query normalized ranking features using corpus BM25 and dense encoder."""

    def __init__(self, engine):
        self.engine = engine
        self.bm25 = engine.bm25
        self._emb_cache: dict[str, np.ndarray] = {}
        self._q_emb_cache: dict[str, np.ndarray] = {}
        self._corpus_doc_len_avg = float(np.mean(self.bm25.doc_len)) if self.bm25.doc_len is not None else 176.0

    def _embed_passages(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._emb_cache]
        if missing:
            vecs = self.engine.embedder.encode(missing, batch_size=32, is_query=False)
            for t, v in zip(missing, vecs):
                self._emb_cache[t] = v
        return np.vstack([self._emb_cache[t] for t in texts])

    def _embed_query(self, text: str) -> np.ndarray:
        if hasattr(self.engine, "embed_query"):
            return self.engine.embed_query(text)
        if text not in self._q_emb_cache:
            self._q_emb_cache[text] = self.engine.embedder.encode([text], batch_size=1, is_query=True)[0]
        return self._q_emb_cache[text]

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._embed_passages(texts)

    def _passage_vectors(self, passages: list[str], chunk_indices: list[int | None] | None = None) -> np.ndarray:
        emb_mat = getattr(self.engine, "embeddings", None)
        if (
            chunk_indices is not None
            and len(chunk_indices) == len(passages)
            and getattr(self.engine, "dense_available", False)
            and emb_mat is not None
        ):
            n_emb = emb_mat.shape[0]
            rows: list[np.ndarray | None] = [None] * len(passages)
            missing_pos: list[int] = []
            missing_texts: list[str] = []
            for i, (text, ci) in enumerate(zip(passages, chunk_indices)):
                if ci is not None and 0 <= int(ci) < n_emb:
                    rows[i] = emb_mat[int(ci)]
                else:
                    missing_pos.append(i)
                    missing_texts.append(text)
            if missing_texts:
                vecs = self._embed_passages(missing_texts)
                for pos, vec in zip(missing_pos, vecs):
                    rows[pos] = vec
            return np.vstack(rows).astype(np.float32, copy=False)
        return self._embed_passages(passages)

    def _bm25_single(self, question: str, passage: str) -> float:
        toks = tokenize(passage)
        if not toks:
            return 0.0
        tf = Counter(toks)
        dl = len(toks)
        k1, b = self.bm25.k1, self.bm25.b
        score = 0.0
        for term in set(tokenize(question)):
            if term not in tf or term not in self.bm25.idf:
                continue
            f = tf[term]
            denom = f + k1 * (1.0 - b + b * dl / max(self._corpus_doc_len_avg, 1e-9))
            score += self.bm25.idf[term] * (f * (k1 + 1.0)) / max(denom, 1e-9)
        return float(score)

    def features(self, question: str, passages: list[str], mode: str = "zclean7",
                 chunk_indices: list[int | None] | None = None) -> np.ndarray:
        if not passages:
            return np.zeros((0, len(FEATURES if mode == "zclean7" else BASE4_FEATURES)), dtype=np.float64)
        q_vec = self._embed_query(question)
        p_vecs = self._passage_vectors(passages, chunk_indices=chunk_indices)
        cos_arr = np.asarray(p_vecs @ q_vec, dtype=np.float64)
        bm_arr = np.asarray([self._bm25_single(question, p) for p in passages], dtype=np.float64)
        if mode == "base4":
            return np.asarray([
                [bm_arr[i], cos_arr[i], term_coverage(question, p), float(np.log1p(len(p.split())))]
                for i, p in enumerate(passages)
            ], dtype=np.float64)
        bm_z = (bm_arr - bm_arr.mean()) / (bm_arr.std() + 1e-6) if len(passages) > 1 else np.zeros_like(bm_arr)
        cos_z = (cos_arr - cos_arr.mean()) / (cos_arr.std() + 1e-6) if len(passages) > 1 else np.zeros_like(cos_arr)
        rows = []
        for i, p in enumerate(passages):
            rows.append([
                float(bm_z[i]),
                float(cos_z[i]),
                term_coverage(question, p),
                _idf_coverage(question, p, self.bm25.idf),
                _bigram_overlap(question, p),
                _section_match(question, p),
                float(np.log1p(len(p.split()))),
            ])
        return np.asarray(rows, dtype=np.float64)


def load_checked_pairs() -> list[dict[str, Any]]:
    return read_jsonl(config.CHECKED_PAIRS_PATH)


def _question_mrr5(question_rows: list[dict[str, Any]], scores: np.ndarray) -> dict[str, Any]:
    order = sorted(range(len(question_rows)), key=lambda i: (-scores[i], i))
    ranked = []
    first_rel = None
    for rank, idx in enumerate(order, start=1):
        label = int(question_rows[idx]["label"])
        ranked.append({"row_id": question_rows[idx]["row_id"], "passage_id": question_rows[idx]["passage_id"],
                       "label": label, "score": round(float(scores[idx]), 6), "rank": rank})
        if label == 1 and first_rel is None:
            first_rel = rank
    return {"mrr_at_5": round(1.0 / first_rel, 4) if first_rel and first_rel <= 5 else 0.0,
            "first_relevant_rank": first_rel if first_rel and first_rel <= 5 else None,
            "ranking": ranked}


def _fit_model(X: np.ndarray, y: np.ndarray, C: float, qids: list[str] | None = None, model_kind: str = "pairwise"):
    if model_kind == "pairwise" and qids is not None:
        return PairwiseLinearRanker(C=C, random_state=42).fit(X, y, qids)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


def _extract_group_matrix(extractor: FeatureExtractor, subset: list[dict[str, Any]], mode: str = "zclean7") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute per-query normalized feature matrix for a list of checked-pair rows."""
    by_q: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(subset):
        by_q[r["question_id"]].append(i)
    ncols = len(FEATURES if mode == "zclean7" else BASE4_FEATURES)
    X = np.zeros((len(subset), ncols), dtype=np.float64)
    y = np.asarray([int(r["label"]) for r in subset], dtype=np.int64)
    qids = [r["question_id"] for r in subset]
    for idxs in by_q.values():
        q = subset[idxs[0]]["question"]
        ps = [subset[i]["passage"] for i in idxs]
        mat = extractor.features(q, ps, mode=mode)
        for j, idx in enumerate(idxs):
            X[idx] = mat[j]
    return X, y, qids


def train_and_freeze(engine=None, grid: list[float] | None = None, model_kind: str = "pairwise", feat_mode: str = "zclean7") -> dict[str, Any]:
    """Select C on 6-fold family-grouped CV + held-out validation MRR@5, refit both configs on train rows, freeze, then evaluate public."""
    from .search import SearchEngine

    config.ensure_dirs()
    if engine is None:
        engine = SearchEngine()
    extractor = FeatureExtractor(engine)
    rows = load_checked_pairs()
    grid = grid or C_GRID
    feat_names = FEATURES if feat_mode == "zclean7" else BASE4_FEATURES
    train_rows = [r for r in rows if r["question_split"] == "train"]
    val_rows = [r for r in rows if r["question_split"] == "validation"]
    logger.info("Checked pairs: %s rows (%s train / %s fams, %s validation / %s fams)",
                len(rows), len(train_rows), len({r["case_family_id"] for r in train_rows}),
                len(val_rows), len({r["case_family_id"] for r in val_rows}))

    # Precompute question and passage embeddings once
    questions = sorted({r["question"] for r in rows})
    all_passages = sorted({r["passage"] for r in rows})
    t0 = time.time()
    for q in questions:
        extractor._embed_query(q)
    extractor._embed_passages(all_passages)
    logger.info("Embedded %s questions and %s passages in %.1fs", len(questions), len(all_passages), time.time() - t0)

    configs = {
        PREFERRED_NAME: {"description": "All training rows, including hard negatives.",
                         "train_filter": lambda r: True},
        ABLATION_NAME: {"description": "Single change: remove hard-negative rows (label 0 with hard_negative=true) from training.",
                        "train_filter": lambda r: not (int(r["label"]) == 0 and r["hard_negative"])},
    }

    validation_log: dict[str, Any] = {
        "question_count": len({r["question_id"] for r in val_rows}),
        "family_count": len({r["case_family_id"] for r in val_rows}),
        "selection_metric": "6-fold case-family GroupKFold CV MRR@5 on train families (tie-break: held-out validation MRR@5, smaller C)",
        "model_kind": model_kind,
        "feature_mode": feat_mode,
        "features": feat_names,
        "configs": {},
        "grid": grid,
    }
    X_val, y_val, _ = _extract_group_matrix(extractor, val_rows, mode=feat_mode)
    val_by_q: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(val_rows):
        val_by_q[r["question_id"]].append(i)

    for name, cfg in configs.items():
        rows_cfg = [r for r in train_rows if cfg["train_filter"](r)]
        X_tr, y_tr, qids_tr = _extract_group_matrix(extractor, rows_cfg, mode=feat_mode)
        groups_tr = np.asarray([r["case_family_id"] for r in rows_cfg])
        n_splits = min(6, len(set(groups_tr)))
        gkf = GroupKFold(n_splits=n_splits)
        grid_results = []
        best = None
        for C in grid:
            # 6-fold family-grouped CV on train_rows (zero leakage!)
            cv_mrrs = []
            for f_tr, f_va in gkf.split(X_tr, y_tr, groups_tr):
                f_qids_tr = [qids_tr[i] for i in f_tr]
                # skip degenerate fold lacking both classes
                if len(set(y_tr[f_tr])) < 2:
                    continue
                fm = _fit_model(X_tr[f_tr], y_tr[f_tr], C, qids=f_qids_tr, model_kind=model_kind)
                f_scores = fm.predict_proba(X_tr[f_va])[:, 1]
                f_by_q: dict[str, list[int]] = defaultdict(list)
                for j, orig_i in enumerate(f_va):
                    f_by_q[rows_cfg[orig_i]["question_id"]].append(j)
                for idxs in f_by_q.values():
                    qrows = [rows_cfg[f_va[j]] for j in idxs]
                    cv_mrrs.append(_question_mrr5(qrows, f_scores[idxs])["mrr_at_5"])
            cv_mrr = round(float(np.mean(cv_mrrs)), 4) if cv_mrrs else 0.0

            model = _fit_model(X_tr, y_tr, C, qids=qids_tr, model_kind=model_kind)
            per_q = {}
            val_mrrs = []
            val_scores = model.predict_proba(X_val)[:, 1]
            for qid, idxs in val_by_q.items():
                res = _question_mrr5([val_rows[i] for i in idxs], val_scores[idxs])
                per_q[qid] = res
                val_mrrs.append(res["mrr_at_5"])
            mean_val_mrr = round(float(np.mean(val_mrrs)), 4) if val_mrrs else 0.0
            grid_results.append({
                "C": C,
                "cv_mrr_at_5": cv_mrr,
                "mean_validation_mrr_at_5": mean_val_mrr,
                "per_question": {q: {"mrr_at_5": v["mrr_at_5"], "ranking": v["ranking"]} for q, v in per_q.items()},
                "train_rows": len(rows_cfg),
            })
            # Prefer higher CV MRR@5, then higher held-out validation MRR@5, then stronger L2 (smaller C)
            key = (cv_mrr, mean_val_mrr, -C)
            if best is None or key > (best["cv_mrr_at_5"], best["mean_validation_mrr_at_5"], -best["C"]):
                best = grid_results[-1]
        validation_log["configs"][name] = {
            "description": cfg["description"],
            "train_rows": len(rows_cfg),
            "train_questions": len({r["question_id"] for r in rows_cfg}),
            "removed_rows": len(train_rows) - len(rows_cfg),
            "grid_results": grid_results,
            "selected_C": best["C"],
            "selected_cv_mrr_at_5": best["cv_mrr_at_5"],
            "selected_validation_mrr_at_5": best["mean_validation_mrr_at_5"],
            "selected_per_question": best["per_question"],
        }
        logger.info("Config %s: selected C=%s, CV MRR@5=%.4f, val MRR@5=%.4f",
                    name, best["C"], best["cv_mrr_at_5"], best["mean_validation_mrr_at_5"])

    # Select preferred config using CV MRR@5 + held-out validation MRR@5 (never public_eval!)
    pref_key = (validation_log["configs"][PREFERRED_NAME]["selected_cv_mrr_at_5"],
                validation_log["configs"][PREFERRED_NAME]["selected_validation_mrr_at_5"])
    abl_key = (validation_log["configs"][ABLATION_NAME]["selected_cv_mrr_at_5"],
               validation_log["configs"][ABLATION_NAME]["selected_validation_mrr_at_5"])
    preferred = PREFERRED_NAME if pref_key >= abl_key else ABLATION_NAME
    validation_log["preferred_config_selected_on_validation"] = preferred
    validation_log["preferred_reason"] = (
        f"6-fold family CV / held-out val MRR@5: {PREFERRED_NAME}={pref_key[0]}/{pref_key[1]}, "
        f"{ABLATION_NAME}={abl_key[0]}/{abl_key[1]}. Higher CV MRR@5 wins (tie-break: val MRR@5, then full config)."
    )
    write_json(config.RERANKER_DIR / "validation_results.json", validation_log)

    # Refit both configurations on train rows only (validation families stay held out) and freeze.
    frozen_meta: dict[str, Any] = {
        "frozen_before_public_eval": True,
        "features": feat_names,
        "feature_mode": feat_mode,
        "model_kind": model_kind,
        "model_type": (
            "PairwiseLinearRanker (StandardScaler + L2 LogisticRegression on x_pos - x_neg within query)"
            if model_kind == "pairwise"
            else "StandardScaler + LogisticRegression(class_weight=balanced, lbfgs, max_iter=2000)"
        ),
        "selection": validation_log["preferred_reason"],
        "models": {},
    }
    for name, cfg in configs.items():
        rows_cfg = [r for r in train_rows if cfg["train_filter"](r)]
        X_tr, y_tr, qids_tr = _extract_group_matrix(extractor, rows_cfg, mode=feat_mode)
        C = validation_log["configs"][name]["selected_C"]
        model = _fit_model(X_tr, y_tr, C, qids=qids_tr, model_kind=model_kind)
        model_path = config.RERANKER_DIR / f"model_{name}.joblib"
        joblib.dump(model, model_path)
        coef_arr = model.clf.coef_[0] if isinstance(model, PairwiseLinearRanker) else model.named_steps["clf"].coef_[0]
        intercept_val = 0.0 if isinstance(model, PairwiseLinearRanker) else float(model.named_steps["clf"].intercept_[0])
        coefs = {f: round(float(c), 6) for f, c in zip(feat_names, coef_arr)}
        neg_signs = [k for k in ("bm25_z", "cosine_z", "bm25_score", "cosine_similarity", "term_coverage") if coefs.get(k, 0.0) < 0]
        meta = {
            "name": name, "C": C, "features": feat_names, "feature_mode": feat_mode, "model_kind": model_kind,
            "train_rows": len(rows_cfg),
            "train_row_ids": [r["row_id"] for r in rows_cfg],
            "train_questions": sorted({r["question_id"] for r in rows_cfg}),
            "validation_questions_excluded": sorted({r["question_id"] for r in val_rows}),
            "model_file": f"artifacts/reranker/model_{name}.joblib",
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "coefficients": coefs,
            "negative_core_feature_warning": neg_signs,
            "intercept": round(intercept_val, 6),
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        frozen_meta["models"][name] = meta
        logger.info("Frozen model %s: kind=%s C=%s train_rows=%s coef=%s neg_warn=%s", name, model_kind, C, len(rows_cfg), coefs, neg_signs)
    frozen_meta["preferred_config"] = preferred
    write_json(config.RERANKER_DIR / "freeze_manifest.json", frozen_meta)
    write_json(config.RERANKER_DIR / "training_log.json", {
        "feature_definition": {
            "bm25_z": "per-query z-scored BM25 (k1, b from index) of question against candidate passage",
            "cosine_z": "per-query z-scored cosine between dense query and passage embeddings",
            "term_coverage": "fraction of question content words present in the passage",
            "idf_coverage": "IDF-weighted fraction of question content words present in the passage",
            "bigram_overlap": "fraction of question content bigrams present in the passage",
            "section_match": "fraction of section/rule/article numbers in the question present in the passage",
            "log_passage_length": "natural log of (1 + passage word count)",
        },
        "objective": frozen_meta["model_type"],
        "ablation_change": "Remove hard-negative training rows from the training set; all features, objective, C grid, CV folds, validation rows and random seed stay fixed.",
        "validation": validation_log,
        "frozen_models": frozen_meta,
    })

    # Public evaluation: one Hybrid pool of up to 20 passages per question shared by all methods.
    public = evaluate_rerankers_public(engine, extractor, preferred)
    return {"validation": validation_log, "frozen": frozen_meta, "public": public}


class FrozenReranker:
    def __init__(self, name: str, engine):
        self.name = name
        self.manifest = read_json(config.RERANKER_DIR / "freeze_manifest.json")
        self.model_path = config.RERANKER_DIR / f"model_{name}.joblib"
        if not self.model_path.exists():
            raise FileNotFoundError(f"Frozen reranker model missing: {self.model_path}. Run scripts/05_train_reranker.py")
        self.model = joblib.load(self.model_path)
        self.extractor = FeatureExtractor(engine)

    def score(self, question: str, passages: list[str], chunk_indices: list[int | None] | None = None) -> np.ndarray:
        feat_mode = self.manifest.get("feature_mode", "zclean7")
        X = self.extractor.features(question, passages, mode=feat_mode, chunk_indices=chunk_indices)
        return self.model.predict_proba(X)[:, 1]


def evaluate_rerankers_public(engine, extractor: FeatureExtractor | None = None, preferred: str | None = None) -> dict[str, Any]:
    """Score Hybrid and both frozen reranker configurations on the same ten pools."""
    if extractor is None:
        extractor = FeatureExtractor(engine)
    manifest = read_json(config.RERANKER_DIR / "freeze_manifest.json")
    preferred = preferred or manifest.get("preferred_config", PREFERRED_NAME)
    models = {}
    for name in (PREFERRED_NAME, ABLATION_NAME):
        path = config.RERANKER_DIR / f"model_{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Frozen reranker model missing: {path}")
        models[name] = joblib.load(path)

    queries = load_queries()
    references = load_references()
    per_query: list[dict[str, Any]] = []
    for q in queries:
        qid = q["query_id"]
        question = query_question(q)
        flt = query_filters(q)
        res = engine.search(question, method="hybrid", court=flt["court"], date_to=flt["date_to"],
                            doc_type=flt["doc_type"], top_k=config.HYBRID_POOL_SIZE, use_cache=False)
        pool = res["results"][:config.HYBRID_POOL_SIZE]
        passages = [p["text"] for p in pool]
        pool_indices = [p.get("chunk_index") for p in pool]
        feat_mode = manifest.get("feature_mode", "base4")
        if not pool:
            X = np.zeros((0, len(manifest.get("features", FEATURES))))
        elif isinstance(extractor, FeatureExtractor):
            X = extractor.features(question, passages, mode=feat_mode, chunk_indices=pool_indices)
        else:
            X = extractor.features(question, passages, mode=feat_mode)
        orders: dict[str, Any] = {}
        for method_name in ("hybrid_baseline", PREFERRED_NAME, ABLATION_NAME):
            if method_name == "hybrid_baseline":
                order_idx = list(range(len(pool)))
                scores = [None] * len(pool)
            else:
                model = models[method_name]
                scores = model.predict_proba(X)[:, 1].tolist() if len(pool) else []
                order_idx = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
            ranked = []
            for new_rank, i in enumerate(order_idx, start=1):
                p = pool[i]
                ranked.append({
                    "rank": new_rank,
                    "original_hybrid_rank": i + 1,
                    "chunk_id": p["chunk_id"],
                    "document_id": p["document_id"],
                    "title": p.get("title"),
                    "offset_start": p["offset_start"],
                    "offset_end": p["offset_end"],
                    "page": p.get("page"),
                    "reranker_score": round(float(scores[i]), 6) if scores[i] is not None else None,
                    "hybrid_rrf_score": p["score"],
                })
            # score_passage_ranking needs chunk fields
            ranked_for_score = [dict(pool[order_idx[r]], rank=r + 1) for r in range(len(order_idx))]
            sc = score_passage_ranking(ranked_for_score, references.get(qid, []))
            orders[method_name] = {
                "top5_ranking": ranked[:5],
                "all_pool_order": [x["chunk_id"] for x in ranked],
                "passage_score": sc,
            }
        per_query.append({
            "query_id": qid,
            "question": question,
            "filters": flt,
            "pool_size": len(pool),
            "pool_chunk_ids": [p["chunk_id"] for p in pool],
            "same_pool_for_all_methods": True,
            "methods": orders,
        })

    n = len(per_query)
    summary: dict[str, Any] = {}
    for method_name in ("hybrid_baseline", PREFERRED_NAME, ABLATION_NAME):
        recall = sum(pq["methods"][method_name]["passage_score"]["recall_at_5"] for pq in per_query) / n
        mrr = sum(pq["methods"][method_name]["passage_score"]["mrr_at_5"] for pq in per_query) / n
        summary[method_name] = {
            "recall_at_5": round(recall, 4),
            "mrr_at_5": round(mrr, 4),
            "per_query": {
                pq["query_id"]: {
                    "recall_at_5": pq["methods"][method_name]["passage_score"]["recall_at_5"],
                    "mrr_at_5": pq["methods"][method_name]["passage_score"]["mrr_at_5"],
                } for pq in per_query
            },
        }
    payload = {
        "matching_rule": "Same document_id and text_sha256 version; overlap >= max(100 chars, 50% of shorter span); each reference counted once; first five results scored.",
        "preferred_configuration": preferred,
        "preferred_selected_by": "held-out validation MRR@5 only; frozen before public evaluation",
        "max_pool_size": config.HYBRID_POOL_SIZE,
        "metrics": summary,
        "per_query": per_query,
        "frozen_manifest": {
            name: {"C": manifest["models"][name]["C"], "model_sha256": manifest["models"][name]["model_sha256"],
                   "train_rows": manifest["models"][name]["train_rows"]}
            for name in manifest["models"]
        },
    }
    write_json(config.RERANKER_DIR / "public_eval_results.json", payload)
    return payload


def rerank_with_saved(engine, question: str, passages: list[dict[str, Any]], config_name: str | None = None) -> list[dict[str, Any]]:
    """Utility for the UI: rerank a candidate list with the frozen preferred (or named) model."""
    manifest = read_json(config.RERANKER_DIR / "freeze_manifest.json")
    name = config_name or manifest.get("preferred_config", PREFERRED_NAME)
    model_path = config.RERANKER_DIR / f"model_{name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Reranker model not found: {model_path}")
    model = joblib.load(model_path)
    if not passages:
        return []
    extractor = FeatureExtractor(engine)
    feat_mode = manifest.get("feature_mode", "base4")
    chunk_indices = [p.get("chunk_index") for p in passages]
    if any(ci is None for ci in chunk_indices) and getattr(engine, "chunks", None):
        id_to_idx = {c["chunk_id"]: i for i, c in enumerate(engine.chunks)}
        chunk_indices = [
            ci if ci is not None else id_to_idx.get(p.get("chunk_id"))
            for p, ci in zip(passages, chunk_indices)
        ]
    X = extractor.features(question, [p["text"] for p in passages], mode=feat_mode, chunk_indices=chunk_indices)
    scores = model.predict_proba(X)[:, 1]
    order = sorted(range(len(passages)), key=lambda i: (-scores[i], i))
    out = []
    for rank, i in enumerate(order, start=1):
        item = dict(passages[i])
        item["reranker_score"] = round(float(scores[i]), 6)
        item["rank"] = rank
        item["retrieval_source"] = item.get("retrieval_source", "search") + "+reranker"
        out.append(item)
    return out
