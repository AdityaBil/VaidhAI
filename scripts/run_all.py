"""Run the full reproducible pipeline in order (CPU, local models).

Usage: python scripts/run_all.py [--skip-embeddings] [--skip-meeting-train]
Each step writes logs under artifacts/logs/ and artifacts under artifacts/.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ("01_prepare_documents.py", "Documents, OCR, entities, corpus chunks"),
    ("02_build_indexes.py", "Build BM25 + dense embeddings index"),
    ("03_make_checked_pairs.py", "Write manually checked reranker pairs"),
    ("04_evaluate_search.py", "Search + graph evaluation"),
    ("05_train_reranker.py", "Train/validate/freeze/evaluate reranker"),
    ("06_train_meeting_model.py", "Train/tune/evaluate meeting role model"),
    ("07_evaluate_review.py", "Claims, scenarios, comparison check, Client A minutes, answers"),
    ("08_measure_performance.py", "Timing/memory + cache optimisation measurement"),
]


def main() -> None:
    args = set(sys.argv[1:])
    for name, desc in STEPS:
        if "--skip-embeddings" in args and name == "02_build_indexes.py" and (ROOT / "artifacts/index/dense_embeddings.npy").exists():
            print(f"[skip] {name} ({desc}) — existing embeddings kept")
            continue
        if "--skip-meeting-train" in args and name == "06_train_meeting_model.py" and (ROOT / "artifacts/meeting/final_model/config.json").exists():
            print(f"[skip] {name} ({desc}) — existing meeting model kept")
            continue
        print(f"\n=== {name}: {desc} ===", flush=True)
        t0 = time.time()
        log = ROOT / "artifacts/logs" / f"run_{name.replace('.py', '')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
        print(f"exit={proc.returncode} elapsed={time.time() - t0:.1f}s log={log.relative_to(ROOT)}", flush=True)
        if proc.returncode != 0:
            print(f"Stopped at {name}. See {log}.", flush=True)
            sys.exit(proc.returncode)
    print("\nPipeline finished. Start the app with: streamlit run app.py", flush=True)


if __name__ == "__main__":
    main()
