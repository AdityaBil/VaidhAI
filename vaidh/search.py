"""Task 2: Sparse (BM25), Dense (MiniLM or deterministic fallback) and Hybrid (RRF) search."""
from __future__ import annotations

import hashlib
import math
import pickle
import time
from collections import Counter
from typing import Any

import numpy as np

from . import config
from .utils import get_logger, read_json, read_jsonl, tokenize, write_json

logger = get_logger("vaidh.search", config.LOGS_DIR / "search.log")


class DenseUnavailable(RuntimeError):
    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.failed_step = "dense_query_embedding"
        self.message = message
        self.detail = detail

    def as_dict(self) -> dict[str, str]:
        return {"status": "error", "failed_step": self.failed_step, "message": self.message, "detail": self.detail}


# ---------------------------------------------------------------------------
# BM25 sparse index (over chunks; full corpus coverage)
# ---------------------------------------------------------------------------

class BM25Index:
    def __init__(self, k1: float = config.SPARSE_K1, b: float = config.SPARSE_B):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len: np.ndarray | None = None
        self.avgdl: float = 1.0
        self.n_docs: int = 0

    def fit(self, texts: list[str]) -> "BM25Index":
        n = len(texts)
        self.n_docs = n
        doc_len = np.zeros(n, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter[str] = Counter()
        for i, text in enumerate(texts):
            toks = tokenize(text)
            doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings.setdefault(term, []).append((i, tf))
                df[term] += 1
        self.doc_len = doc_len
        self.avgdl = float(doc_len.mean()) if n else 1.0
        self.idf = {
            term: math.log(1.0 + (n - d + 0.5) / (d + 0.5))
            for term, d in df.items()
        }
        self.postings = {
            term: (np.array([p[0] for p in plist], dtype=np.int32),
                   np.array([p[1] for p in plist], dtype=np.float32))
            for term, plist in postings.items()
        }
        return self

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "k1": self.k1, "b": self.b, "postings": self.postings, "idf": self.idf,
                "doc_len": self.doc_len, "avgdl": self.avgdl, "n_docs": self.n_docs,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls(k1=data["k1"], b=data["b"])
        idx.postings = data["postings"]
        idx.idf = data["idf"]
        idx.doc_len = data["doc_len"]
        idx.avgdl = data["avgdl"]
        idx.n_docs = data["n_docs"]
        return idx

    def score_all(self, query: str) -> np.ndarray:
        """BM25 score for every chunk (zero where no query term occurs)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.doc_len is None:
            return scores
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if posting is None:
                continue
            idxs, tfs = posting
            dl = self.doc_len[idxs]
            denom = tfs + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            scores[idxs] += self.idf[term] * (tfs * (self.k1 + 1.0)) / np.maximum(denom, 1e-9)
        return scores


# ---------------------------------------------------------------------------
# Embeddings: local sentence-transformer or deterministic hashing fallback
# ---------------------------------------------------------------------------

class MiniLMEmbedder:
    backend = "sentence-transformers/all-MiniLM-L6-v2 (frozen, mean pooled)"
    model_name = config.EMBED_MODEL_NAME

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(max(1, min(8, (torch.get_num_threads() or 4))))
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 32, max_length: int = 192, progress: bool = False) -> np.ndarray:
        torch = self._torch
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                model_out = self.model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                summed = (model_out.last_hidden_state * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                emb = summed / counts
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                out.append(emb.cpu().numpy().astype(np.float32))
                if progress and (start // batch_size) % 20 == 0:
                    logger.info("Embedded %s/%s passages", min(start + batch_size, len(texts)), len(texts))
        return np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)


class HashingEmbedder:
    """Deterministic local fallback: hashed word + character trigram vectors."""

    backend = "deterministic_hashing_embedding (local fallback; not a semantic transformer)"
    model_name = "hashing-ngram-512"
    dim = config.EMBED_DIM_FALLBACK

    def encode(self, texts: list[str], batch_size: int = 64, max_length: int = 192, progress: bool = False) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            feats: Counter[str] = Counter(toks)
            for tok in toks:
                t = f"#{tok}#"
                for j in range(len(t) - 2):
                    feats["tri:" + t[j:j + 3]] += 1
            for feat, weight in feats.items():
                h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
                dim_idx = h % self.dim
                sign = 1.0 if (h // self.dim) % 2 == 0 else -1.0
                mat[i, dim_idx] += sign * (1.0 + math.log(weight))
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat


def make_embedder(prefer_minilm: bool = True):
    if prefer_minilm:
        try:
            return MiniLMEmbedder()
        except Exception as exc:
            logger.warning("MiniLM unavailable (%s); using deterministic hashing fallback", exc)
    return HashingEmbedder()


# ---------------------------------------------------------------------------
# Index build / metadata
# ---------------------------------------------------------------------------

def build_indexes(prefer_minilm: bool = True) -> dict[str, Any]:
    config.ensure_dirs()
    chunks = read_jsonl(config.CORPUS_DIR / "chunks.jsonl")
    texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    t0 = time.time()
    bm25 = BM25Index().fit(texts)
    bm25.save(str(config.INDEX_DIR / "bm25.pkl"))
    sparse_seconds = time.time() - t0
    logger.info("Sparse BM25 index built: %s chunks in %.2fs", len(chunks), sparse_seconds)

    embedder = make_embedder(prefer_minilm=prefer_minilm)
    t1 = time.time()
    emb = embedder.encode(texts, batch_size=32, progress=True)
    dense_seconds = time.time() - t1
    np.save(config.INDEX_DIR / "dense_embeddings.npy", emb)
    write_json(config.INDEX_DIR / "chunk_ids.json", chunk_ids)

    stats = read_json(config.CORPUS_DIR / "chunk_stats.json")
    meta = {
        "records": stats["records"],
        "words": stats["words"],
        "chunks": stats["chunks"],
        "chunk_ids": len(chunk_ids),
        "sparse": {
            "method": "BM25 over word tokens, k1=1.5, b=0.75",
            "indexed_records": stats["documents_with_chunks"],
            "indexed_words": stats["words"],
            "indexed_chunks": len(chunks),
            "vocabulary": len(bm25.idf),
            "avg_chunk_tokens": round(bm25.avgdl, 2),
            "build_seconds": round(sparse_seconds, 2),
            "index_file": "artifacts/index/bm25.pkl",
        },
        "dense": {
            "backend": embedder.backend,
            "model_name": embedder.model_name,
            "is_fallback": isinstance(embedder, HashingEmbedder),
            "dimension": int(emb.shape[1]),
            "indexed_records": stats["documents_with_chunks"],
            "indexed_words": stats["words"],
            "indexed_chunks": int(emb.shape[0]),
            "build_seconds": round(dense_seconds, 2),
            "index_file": "artifacts/index/dense_embeddings.npy",
            "embedding_rule": "mean pooled token states, L2 normalised; chunk max_length=192 tokens",
        },
        "hybrid": {
            "method": "Reciprocal Rank Fusion (RRF), k=60, over sparse top-60 and dense top-60 filtered candidates",
            "reuses_indexes": ["artifacts/index/bm25.pkl", "artifacts/index/dense_embeddings.npy"],
        },
    }
    write_json(config.INDEX_DIR / "index_meta.json", meta)
    logger.info("Dense index built with %s: %s x %s in %.1fs", embedder.model_name, emb.shape[0], emb.shape[1], dense_seconds)
    return meta


# ---------------------------------------------------------------------------
# Filters and hybrid retrieval
# ---------------------------------------------------------------------------

def filter_mask(chunks: list[dict[str, Any]], court: str | None = None,
                date_to: str | None = None, doc_type: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Return boolean mask and an explanation of filter effects and missing metadata."""
    n = len(chunks)
    mask = np.ones(n, dtype=bool)
    notes: dict[str, Any] = {"court": court, "date_to": date_to, "document_type": doc_type, "missing_metadata_excluded": {}}
    if doc_type:
        mask &= np.array([c.get("document_type") == doc_type for c in chunks], dtype=bool)
    if court:
        missing = sum(1 for c in chunks if not c.get("court"))
        mask &= np.array([c.get("court") == court for c in chunks], dtype=bool)
        notes["missing_metadata_excluded"]["court_unknown_excluded_by_court_filter"] = missing
    if date_to:
        missing = sum(1 for c in chunks if not c.get("decision_date"))
        mask &= np.array([bool(c.get("decision_date")) and c["decision_date"] <= date_to for c in chunks], dtype=bool)
        notes["missing_metadata_excluded"]["date_unknown_excluded_by_date_filter"] = missing
    notes["matching_chunks"] = int(mask.sum())
    notes["excluded_chunks"] = int(n - mask.sum())
    return mask, notes


def rrf_fuse(rankings: list[list[tuple[int, float]]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class SearchEngine:
    """Loads saved indexes and runs Sparse, Dense and Hybrid search over all chunks."""

    def __init__(self, prefer_minilm: bool = True, load_dense: bool = True):
        self.chunks = read_jsonl(config.CORPUS_DIR / "chunks.jsonl")
        self.meta = read_json(config.INDEX_DIR / "index_meta.json")
        self.bm25 = BM25Index.load(str(config.INDEX_DIR / "bm25.pkl"))
        self._embedder = None
        self._prefer_minilm = prefer_minilm
        self.embeddings: np.ndarray | None = None
        self.dense_available = False
        self.dense_error: dict[str, str] | None = None
        self._query_embed_cache: dict[str, np.ndarray] = {}
        self._search_cache: dict[str, list[dict[str, Any]]] = {}
        if load_dense:
            try:
                self.embeddings = np.load(config.INDEX_DIR / "dense_embeddings.npy").astype(np.float32)
                self.dense_available = True
            except Exception as exc:
                self.dense_error = {"message": f"Dense index not available: {exc}", "failed_step": "load_dense_index"}

    @property
    def embedder(self):
        if self._embedder is None:
            if self.meta["dense"].get("is_fallback"):
                self._embedder = HashingEmbedder()
            else:
                try:
                    self._embedder = MiniLMEmbedder()
                except Exception as exc:
                    raise DenseUnavailable(
                        "Local embedding model could not be loaded. Sparse search is still usable.",
                        f"{type(exc).__name__}: {exc}",
                    ) from exc
        return self._embedder

    def embed_query(self, query: str) -> np.ndarray:
        if query not in self._query_embed_cache:
            vec = self.embedder.encode([query], batch_size=1)[0]
            self._query_embed_cache[query] = vec
        return self._query_embed_cache[query]

    def _rank_sparse(self, query: str, mask: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.score_all(query)
        scores = np.where(mask, scores, -np.inf)
        nz = np.where(np.isfinite(scores) & (scores > 0))[0]
        order = nz[np.argsort(-scores[nz], kind="stable")][:k]
        return [(int(i), float(scores[i])) for i in order]

    def _rank_dense(self, query: str, mask: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.dense_available or self.embeddings is None:
            raise DenseUnavailable(self.dense_error["message"] if self.dense_error else "Dense index unavailable")
        qv = self.embed_query(query)
        scores = self.embeddings @ qv
        scores = np.where(mask, scores, -np.inf)
        nz = np.where(np.isfinite(scores))[0]
        order = nz[np.argsort(-scores[nz], kind="stable")][:k]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, method: str = "hybrid", court: str | None = None,
               date_to: str | None = None, doc_type: str | None = None,
               top_k: int = 10, use_cache: bool = True) -> dict[str, Any]:
        """Run one method with filters applied consistently before ranking."""
        method = method.lower()
        filter_key = f"{court}|{date_to}|{doc_type}"
        cache_key = f"{method}|{filter_key}|{top_k}|{query}"
        if use_cache and cache_key in self._search_cache:
            results = self._search_cache[cache_key]
            return {"method": method, "query": query, "results": results, "filter_notes": self._search_cache.get(cache_key + "|notes"),
                    "cached": True, "dense_error": self.dense_error}
        mask, filter_notes = filter_mask(self.chunks, court=court, date_to=date_to, doc_type=doc_type)
        t0 = time.time()
        dense_used = False
        degraded = None
        if method == "sparse":
            sparse_rank = self._rank_sparse(query, mask, top_k)
            fused = sparse_rank
            per_scores = [{"bm25": s, "dense_cosine": None} for _, s in sparse_rank]
        elif method == "dense":
            dense_rank = self._rank_dense(query, mask, top_k)
            fused = dense_rank
            per_scores = [{"bm25": None, "dense_cosine": s} for _, s in dense_rank]
            dense_used = True
        elif method == "hybrid":
            sparse_c = self._rank_sparse(query, mask, config.CANDIDATES_PER_RETRIEVER)
            try:
                dense_c = self._rank_dense(query, mask, config.CANDIDATES_PER_RETRIEVER)
                dense_used = True
            except DenseUnavailable as exc:
                dense_c = []
                degraded = exc.as_dict()
                logger.warning("Dense unavailable during hybrid search; degrading to Sparse: %s", exc.message)
            fused = rrf_fuse([sparse_c, dense_c], k=config.RRF_K)[:top_k]
            s_map = dict(sparse_c)
            d_map = dict(dense_c)
            per_scores = [{"bm25": s_map.get(i), "dense_cosine": d_map.get(i)} for i, _ in fused]
        else:
            raise ValueError(f"Unknown search method: {method}")

        results = []
        for rank, ((idx, score), sc) in enumerate(zip(fused, per_scores), start=1):
            c = dict(self.chunks[idx])
            c["chunk_index"] = idx
            c["rank"] = rank
            c["score"] = score
            c["scores"] = sc
            c["method"] = method
            c["retrieval_source"] = "search"
            results.append(c)
        elapsed = round(time.time() - t0, 4)
        self._search_cache[cache_key] = results
        self._search_cache[cache_key + "|notes"] = filter_notes
        return {
            "method": method, "query": query, "results": results, "filter_notes": filter_notes,
            "elapsed_seconds": elapsed, "dense_used": dense_used, "degraded": degraded,
            "cached": False, "dense_error": self.dense_error,
        }

    def coverage(self) -> dict[str, Any]:
        stats = read_json(config.CORPUS_DIR / "chunk_stats.json")
        return {
            "records": self.meta["records"], "words": self.meta["words"], "chunks": self.meta["chunks"],
            "words_rule": "len(record['text'].split()) over all 244 supplied records",
            "sparse": self.meta["sparse"], "dense": self.meta["dense"], "hybrid": self.meta["hybrid"],
            "chunks_by_type": stats["chunks_by_type"],
        }
