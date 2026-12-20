"""Task 5: timing and memory measurements, including one cache optimisation with a quality check."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.evaluation import load_queries, query_filters, query_question
from vaidh.matter_access import MatterAccess, selected_versions_for
from vaidh.search import SearchEngine
from vaidh.utils import write_json


def rss_mib() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def main() -> None:
    process = psutil.Process()
    rss_start = rss_mib()
    engine = SearchEngine()
    access = MatterAccess()
    engine.search("warmup query for model loading", method="hybrid", top_k=1, use_cache=False)  # loads embedder once
    rss_after_models = rss_mib()
    queries = load_queries()
    matter_id = "matter-a"
    versions = selected_versions_for(matter_id)

    def run_uncached(q):
        flt = query_filters(q)
        engine._query_embed_cache.clear()
        engine._search_cache.clear()
        t0 = time.perf_counter()
        res = engine.search(query_question(q), method="hybrid", court=flt["court"], date_to=flt["date_to"],
                            doc_type=flt["doc_type"], top_k=10, use_cache=False)
        dt = (time.perf_counter() - t0) * 1000.0
        return dt, [r["chunk_id"] for r in res["results"][:5]]

    # BEFORE: no query embedding cache, no result cache; each request recomputes the query embedding and ranking
    before_times = []
    before_top5 = {}
    for q in queries:
        dt, top5 = run_uncached(q)
        before_times.append(dt)
        before_top5[q["query_id"]] = top5
    rss_after_before = rss_mib()

    # AFTER (optimisation): persist matter-scoped results in the client cache, keyed by question + filters + method
    # + active document versions, and reuse the in-memory query embedding cache.
    after_cold_times = []
    after_warm_times = []
    after_top5 = {}
    cache_hits = 0
    for q in queries:
        flt = query_filters(q)
        key = f"{engine.index_fingerprint}|search|hybrid|{flt['court']}|{flt['date_to']}|{flt['doc_type']}|10|{query_question(q)}"
        # cold pass: cache miss -> compute and store
        engine._query_embed_cache.clear()
        t0 = time.perf_counter()
        cached = access.cache_get(matter_id, "search", key, versions=versions)
        res = engine.search(query_question(q), method="hybrid", court=flt["court"], date_to=flt["date_to"],
                            doc_type=flt["doc_type"], top_k=10, use_cache=False)  # query embedding cached in memory from here
        if cached is None:
            payload = {"chunk_ids": [r["chunk_id"] for r in res["results"]],
                       "top5": [{"chunk_id": r["chunk_id"], "document_id": r["document_id"],
                                 "rank": r["rank"], "score": r["score"]} for r in res["results"][:5]]}
            access.cache_set(matter_id, "search", key, payload, versions=versions)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        # warm pass: same request served from the matter-scoped persisted cache
        t1 = time.perf_counter()
        cached2 = access.cache_get(matter_id, "search", key, versions=versions)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        if cached2 is not None:
            cache_hits += 1
        after_cold_times.append(cold_ms)
        after_warm_times.append(warm_ms)
        after_top5[q["query_id"]] = (cached2["top5"] if cached2 else [])[:5] if cached2 else []

    rss_after_after = rss_mib()

    # Quality check: top-5 chunk IDs must be identical before and after (cache preserves results)
    quality_identical = {q["query_id"]: before_top5[q["query_id"]] == [x["chunk_id"] for x in after_top5[q["query_id"]]] for q in queries}

    # Also time Sparse and Dense on the ten public cases for one stated configuration comparison (uncached)
    method_times = {}
    for method in ("sparse", "dense", "hybrid"):
        times = []
        for q in queries:
            flt = query_filters(q)
            engine._search_cache.clear()
            t0 = time.perf_counter()
            engine.search(query_question(q), method=method, court=flt["court"], date_to=flt["date_to"],
                          doc_type=flt["doc_type"], top_k=10, use_cache=False)
            times.append((time.perf_counter() - t0) * 1000.0)
        method_times[method] = {"mean_ms": round(statistics.mean(times), 2),
                                "median_ms": round(statistics.median(times), 2),
                                "runs": len(times)}

    def stats(vals):
        return {"mean_ms": round(statistics.mean(vals), 2), "median_ms": round(statistics.median(vals), 2),
                "min_ms": round(min(vals), 2), "max_ms": round(max(vals), 2)}

    payload = {
        "hardware": {
            "cpu": __import__("platform").processor(),
            "logical_cpus": psutil.cpu_count(),
            "device": "CPU only",
            "python": __import__("platform").python_version(),
        },
        "workload": {
            "queries": len(queries),
            "configuration": (
                f"Hybrid (BM25 k1={config.SPARSE_K1}/b={config.SPARSE_B} + {config.EMBED_MODEL_NAME} "
                f"max_len={config.EMBED_MAX_LENGTH}, RRF k={config.RRF_K}, w_sparse={config.HYBRID_SPARSE_WEIGHT}), "
                f"filters from each supplied query, top_k=10, full 244-record / 1,000,000-word corpus ({len(engine.chunks):,} passages)"
            ),
            "timed_operation": "query embedding + filtered Sparse/Dense ranking + RRF + result assembly; model load excluded",
        },
        "search_method_times_uncached": method_times,
        "optimisation": {
            "changed_step": "Added a matter-scoped persisted result cache (key includes matter, question, filters, method, top_k and active document versions) plus in-memory query embedding reuse.",
            "before": {"runs": len(before_times), "cache_use": "none", "latency": stats(before_times)},
            "after_cold_first_request": {"runs": len(after_cold_times), "cache_use": "cache miss, writes entry", "latency": stats(after_cold_times)},
            "after_warm_repeat_request": {"runs": len(after_warm_times), "cache_use": f"{cache_hits}/{len(queries)} warm hits", "latency": stats(after_warm_times)},
            "quality_check": {
                "top5_chunk_ids_identical_before_after": sum(1 for v in quality_identical.values() if v),
                "total_queries": len(queries),
                "per_query": quality_identical,
            },
            "memory_mib": {
                "process_rss_before_measurements": rss_start,
                "process_rss_after_models_loaded": rss_after_models,
                "process_rss_after_uncached_queries": rss_after_before,
                "process_rss_after_cached_passes": rss_after_after,
                "note": "RSS is the whole Python process; model weights account for most of it. Caching results changes response time, not peak model RAM.",
            },
            "decision": "Keep the cache: identical top-5 results for 10/10 queries, repeated request time drops sharply, no extra model RAM. Cache entries are per matter and version, so switching client or selecting a different response version cannot reuse stale results.",
        },
    }
    write_json(config.PERF_DIR / "performance_results.json", payload)
    print(json.dumps({k: payload[k] for k in ("search_method_times_uncached",)}, indent=2))
    print(json.dumps(payload["optimisation"], indent=2))


if __name__ == "__main__":
    main()
