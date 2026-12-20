"""Task 4: fine-tune the meeting-role classifier, tune on dev, evaluate initial vs fine-tuned on public_eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.meeting_model import train_and_evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device for training (inference saved & evaluated on CPU)")
    ap.add_argument("--model-path", default=None, help="Optional local path overriding config.MEETING_BASE_MODEL")
    ap.add_argument("--input-mode", default=None, help="Optional override for config.MEETING_INPUT_MODE")
    ap.add_argument("--max-len", type=int, default=None, help="Optional override for config.MEETING_MAX_LEN")
    args = ap.parse_args()
    res = train_and_evaluate(device=args.device, model_path_override=args.model_path,
                             input_mode=args.input_mode, max_len=args.max_len)
    print(json.dumps({
        "dataset": res["dataset"],
        "initial_public_eval_macro_f1": res["initial_baseline"]["public_eval"]["macro_f1"],
        "fine_tuned_public_eval_macro_f1": res["fine_tuned"]["public_eval"]["macro_f1"],
        "delta": res["public_eval_macro_f1_delta"],
        "dev_initial_macro_f1": res["initial_baseline"]["dev"]["macro_f1"],
        "dev_fine_tuned_macro_f1": res["fine_tuned"]["dev"]["macro_f1"],
        "selected_config": res["fine_tuned"]["selected_config"],
        "per_class_fine_tuned": res["fine_tuned"]["public_eval"]["per_class"],
    }, indent=2))


if __name__ == "__main__":
    main()
