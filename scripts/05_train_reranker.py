"""Task 3: train reranker configurations, select on validation MRR@5, freeze, evaluate on public pools."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.reranker import train_and_freeze


def main() -> None:
    result = train_and_freeze()
    v = result["validation"]
    p = result["public"]
    print(json.dumps({
        "validation": {
            "question_count": v["question_count"],
            "families": v["family_count"],
            "configs": {k: {"selected_C": x["selected_C"], "validation_mrr_at_5": x["selected_validation_mrr_at_5"],
                            "train_rows": x["train_rows"], "removed_rows": x["removed_rows"]}
                        for k, x in v["configs"].items()},
            "preferred_config_selected_on_validation": v["preferred_config_selected_on_validation"],
        },
        "frozen": {k: {"C": m["C"], "train_rows": m["train_rows"], "coefficients": m["coefficients"],
                       "model_sha256": m["model_sha256"]} for k, m in result["frozen"]["models"].items()},
        "public_eval": {k: {"recall_at_5": x["recall_at_5"], "mrr_at_5": x["mrr_at_5"]}
                        for k, x in p["metrics"].items()},
        "preferred": p["preferred_configuration"],
        "pool_sizes": {pq["query_id"]: pq["pool_size"] for pq in p["per_query"]},
    }, indent=2))


if __name__ == "__main__":
    main()
