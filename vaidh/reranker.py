"""Task 3: lightweight passage reranker (features + logistic regression), ablation and frozen public evaluation."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .answering import content_tokens, term_coverage
from .evaluation import (load_queries, load_references, query_filters, query_question,
                         score_passage_ranking)
from .utils import get_logger, read_json, read_jsonl, sha256_text, tokenize, write_json, write_jsonl

logger = get_logger("vaidh.reranker", config.LOGS_DIR / "reranker.log")

FEATURES = ["bm25_score", "cosine_similarity", "term_coverage", "log_passage_length"]
ABLATION_NAME = "no_hard_negatives"
PREFERRED_NAME = "full_with_hard_negatives"
C_GRID = [0.1, 1.0, 10.0]


class FeatureExtractor:
    """Computes the four documented features using the frozen corpus BM25 idf and MiniLM embeddings."""

    def __init__(self, engine):
        self.engine = engine
        self.bm25 = engine.bm25
        self._emb_cache: dict[str, np.ndarray] = {}
        self._corpus_doc_len_avg = float(np.mean(self.bm25.doc_len)) if self.bm25.doc_len is not None else 450.0

    def _embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._emb_cache]
        if missing:
            vecs = self.engine.embedder.encode(missing, batch_size=32)
            for t, v in zip(missing, vecs):
                self._emb_cache[t] = v
        return np.vstack([self._emb_cache[t] for t in texts])

    def _bm25_single(self, question: str, passage: str) -> float:
        toks = tokenize(passage)
        if not toks:
            return 0.0
        from collections import Counter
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

    def features(self, question: str, passages: list[str]) -> np.ndarray:
        q_vec = self._embed([question])[0]
        p_vecs = self._embed(passages)
        cos = p_vecs @ q_vec
        rows = []
        for i, p in enumerate(passages):
            rows.append([
                self._bm25_single(question, p),
                float(cos[i]),
                term_coverage(question, p),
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


def _fit_model(X: np.ndarray, y: np.ndarray, C: float) -> Pipeline:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


def train_and_freeze(engine=None, grid: list[float] | None = None) -> dict[str, Any]:
    """Select settings on held-out validation MRR@5, refit both configs on train rows, freeze, then evaluate public."""
    from .search import SearchEngine

    config.ensure_dirs()
    if engine is None:
        engine = SearchEngine()
    extractor = FeatureExtractor(engine)
    rows = load_checked_pairs()
    grid = grid or C_GRID
    train_rows = [r for r in rows if r["question_split"] == "train"]
    val_rows = [r for r in rows if r["question_split"] == "validation"]
    logger.info("Checked pairs: %s rows (%s train, %s validation)", len(rows), len(train_rows), len(val_rows))

    # Precompute question and passage embeddings once
    questions = sorted({r["question"] for r in rows})
    all_passages = sorted({r["passage"] for r in rows})
    t0 = time.time()
    extractor._embed(questions)
    extractor._embed(all_passages)
    logger.info("Embedded %s questions and %s passages in %.1fs", len(questions), len(all_passages), time.time() - t0)

    def build_matrix(subset: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for r in subset:
            Xs.append(extractor.features(r["question"], [r["passage"]])[0])
            ys.append(int(r["label"]))
        return np.asarray(Xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)

    configs = {
        PREFERRED_NAME: {"description": "All training rows, including hard negatives.",
                         "train_filter": lambda r: True},
        ABLATION_NAME: {"description": "Single change: remove hard-negative rows (label 0 with hard_negative=true) from training.",
                        "train_filter": lambda r: not (int(r["label"]) == 0 and r["hard_negative"])},
    }

    validation_log: dict[str, Any] = {"question_count": len({r["question_id"] for r in val_rows}),
                                      "family_count": len({r["case_family_id"] for r in val_rows}),
                                      "selection_metric": "MRR@5 averaged across held-out validation questions",
                                      "configs": {}, "grid": grid}
    for name, cfg in configs.items():
        rows_cfg = [r for r in train_rows if cfg["train_filter"](r)]
        X_tr, y_tr = build_matrix(rows_cfg)
        # Group validation rows by question
        val_by_q: dict[str, list[dict[str, Any]]] = {}
        for r in val_rows:
            val_by_q.setdefault(r["question_id"], []).append(r)
        grid_results = []
        best = None
        for C in grid:
            model = _fit_model(X_tr, y_tr, C)
            per_q = {}
            mrrs = []
            for qid, qrows in val_by_q.items():
                Xq = np.asarray([extractor.features(r["question"], [r["passage"]])[0] for r in qrows])
                scores = model.predict_proba(Xq)[:, 1]
                res = _question_mrr5(qrows, scores)
                per_q[qid] = res
                mrrs.append(res["mrr_at_5"])
            mean_mrr = round(float(np.mean(mrrs)), 4) if mrrs else 0.0
            grid_results.append({"C": C, "mean_validation_mrr_at_5": mean_mrr,
                                 "per_question": {q: {"mrr_at_5": v["mrr_at_5"], "ranking": v["ranking"]} for q, v in per_q.items()},
                                 "train_rows": len(rows_cfg)})
            if best is None or mean_mrr > best["mean_validation_mrr_at_5"] + 1e-12:
                best = grid_results[-1]
        validation_log["configs"][name] = {
            "description": cfg["description"],
            "train_rows": len(rows_cfg),
            "train_questions": len({r["question_id"] for r in rows_cfg}),
            "removed_rows": len(train_rows) - len(rows_cfg),
            "grid_results": grid_results,
            "selected_C": best["C"],
            "selected_validation_mrr_at_5": best["mean_validation_mrr_at_5"],
            "selected_per_question": best["per_question"],
        }
        logger.info("Config %s: selected C=%s, validation MRR@5=%.4f", name, best["C"], best["mean_validation_mrr_at_5"])

    pref_val = validation_log["configs"][PREFERRED_NAME]["selected_validation_mrr_at_5"]
    abl_val = validation_log["configs"][ABLATION_NAME]["selected_validation_mrr_at_5"]
    preferred = PREFERRED_NAME if pref_val >= abl_val else ABLATION_NAME
    validation_log["preferred_config_selected_on_validation"] = preferred
    validation_log["preferred_reason"] = (
        f"Validation MRR@5: {PREFERRED_NAME}={pref_val}, {ABLATION_NAME}={abl_val}. "
        "Higher validation MRR@5 wins; ties go to the full configuration."
    )
    write_json(config.RERANKER_DIR / "validation_results.json", validation_log)

    # Refit both configurations on all training rows (validation families stay held out) and freeze.
    frozen_meta: dict[str, Any] = {"frozen_before_public_eval": True, "features": FEATURES,
                                   "model_type": "StandardScaler + LogisticRegression(class_weight=balanced, lbfgs, max_iter=2000)",
                                   "selection": validation_log["preferred_reason"], "models": {}}
    for name, cfg in configs.items():
        rows_cfg = [r for r in train_rows if cfg["train_filter"](r)]
        X_tr, y_tr = build_matrix(rows_cfg)
        C = validation_log["configs"][name]["selected_C"]
        model = _fit_model(X_tr, y_tr, C)
        model_path = config.RERANKER_DIR / f"model_{name}.joblib"
        joblib.dump(model, model_path)
        meta = {
            "name": name, "C": C, "features": FEATURES, "train_rows": len(rows_cfg),
            "train_row_ids": [r["row_id"] for r in rows_cfg],
            "train_questions": sorted({r["question_id"] for r in rows_cfg}),
            "validation_questions_excluded": sorted({r["question_id"] for r in val_rows}),
            "model_file": f"artifacts/reranker/model_{name}.joblib",
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "coefficients": {f: round(float(c), 6) for f, c in zip(FEATURES, model.named_steps["clf"].coef_[0])},
            "intercept": round(float(model.named_steps["clf"].intercept_[0]), 6),
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        frozen_meta["models"][name] = meta
        logger.info("Frozen model %s: C=%s, train_rows=%s, coef=%s", name, C, len(rows_cfg), meta["coefficients"])
    frozen_meta["preferred_config"] = preferred
    write_json(config.RERANKER_DIR / "freeze_manifest.json", frozen_meta)
    write_json(config.RERANKER_DIR / "training_log.json", {
        "feature_definition": {
            "bm25_score": "BM25 (k1=1.5, b=0.75) of question terms against the single passage using corpus idf",
            "cosine_similarity": "cosine between frozen MiniLM question embedding and passage embedding",
            "term_coverage": "fraction of question content words present in the passage",
            "log_passage_length": "natural log of (1 + passage word count)",
        },
        "objective": "binary logistic loss on checked relevance labels (1 relevant / 0 irrelevant), class_weight=balanced",
        "ablation_change": "Remove hard-negative training rows from the training set; all features, objective, C grid, validation rows and random seed stay fixed.",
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
            raise FileNotFoundError(f"Frozen reranker model missing: {self.model_path}. Run scripts/04_train_reranker.py")
        self.model = joblib.load(self.model_path)
        self.extractor = FeatureExtractor(engine)

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        X = self.extractor.features(question, passages)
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
        X = extractor.features(question, passages) if pool else np.zeros((0, len(FEATURES)))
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
    X = extractor.features(question, [p["text"] for p in passages])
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
