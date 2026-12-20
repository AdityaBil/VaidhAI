"""Build Sparse BM25 and Dense embedding indexes over all 244 corpus records."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.search import build_indexes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-minilm", action="store_true", help="Force the deterministic hashing fallback embedder")
    args = ap.parse_args()
    meta = build_indexes(prefer_minilm=not args.no_minilm)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
