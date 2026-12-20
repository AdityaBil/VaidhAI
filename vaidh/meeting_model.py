"""Task 4: compact pretrained contextual span classifier for 12 meeting roles.

Same architecture, label mapping, span boundaries and context rule before and after fine-tuning.
Only train.jsonl updates weights; dev.jsonl tunes settings; public_eval.jsonl is evaluation only.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .utils import get_logger, read_json, read_jsonl, write_json, write_jsonl

logger = get_logger("vaidh.meeting", config.LOGS_DIR / "meeting_train.log")

MAX_LEN = 128
NEIGHBOUR_WORDS = 22
BATCH_SIZE = 32
TUNING_RUNS = [
    {"lr": 1e-4, "epochs": 4, "weight_decay": 0.01, "class_weight": "balanced"},
    {"lr": 5e-5, "epochs": 3, "weight_decay": 0.01, "class_weight": "balanced"},
]


def load_label_schema() -> tuple[list[int], list[str]]:
    schema = read_json(config.MEETINGS_DIR / "label_schema.json")
    labels = sorted(schema["labels"], key=lambda x: x["id"])
    return [l["id"] for l in labels], [l["name"] for l in labels]


def build_context_text(spans: list[dict[str, Any]], i: int) -> str:
    """Fixed context rule used for initial and fine-tuned models: previous + target + next span."""
    prev = spans[i - 1]["text"].strip() if i > 0 else ""
    target = spans[i]["text"].strip()
    nxt = spans[i + 1]["text"].strip() if i + 1 < len(spans) else ""
    prev = " ".join(prev.split()[-NEIGHBOUR_WORDS:])
    nxt = " ".join(nxt.split()[:NEIGHBOUR_WORDS])
    return f"{prev} [CTX] {target} [CTX] {nxt}".strip()


def load_split(split: str) -> list[dict[str, Any]]:
    path = config.MEETINGS_DIR / f"{split}.jsonl"
    rows = read_jsonl(path)
    out = []
    for row in rows:
        transcript_path = config.ROOT / row["source_file"]
        transcript = transcript_path.read_text(encoding="utf-8")
        spans = row["spans"]
        assert all(transcript[s["offset_start"]:s["offset_end"]] == s["text"] for s in spans), row["meeting_id"]
        out.append({"row": row, "transcript": transcript, "spans": spans})
    return out


def make_examples(split: str, label_to_id: dict[str, int]) -> list[dict[str, Any]]:
    examples = []
    for meeting in load_split(split):
        spans = meeting["spans"]
        row = meeting["row"]
        for i, s in enumerate(spans):
            if s["label"] not in label_to_id:
                raise ValueError(f"Unknown label {s['label']} in {row['meeting_id']} {s['span_id']}")
            examples.append({
                "meeting_id": row["meeting_id"],
                "span_id": s["span_id"],
                "turn_id": s["turn_id"],
                "speaker": s["speaker"],
                "text": s["text"],
                "offset_start": s["offset_start"],
                "offset_end": s["offset_end"],
                "label": s["label"],
                "label_id": label_to_id[s["label"]],
                "model_input": build_context_text(spans, i),
            })
    return examples


def _set_seed(seed: int = 42) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_examples(model, tokenizer, examples: list[dict[str, Any]], label_names: list[str], batch_size: int = 64) -> list[dict[str, Any]]:
    import torch
    model.eval()
    out = []
    texts = [e["model_input"] for e in examples]
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1)
            for j, e in enumerate(examples[start:start + batch_size]):
                out.append({
                    **{k: e[k] for k in ("meeting_id", "span_id", "turn_id", "speaker", "text",
                                          "offset_start", "offset_end", "label")},
                    "gold_id": int(e["label_id"]),
                    "pred_id": int(preds[j]),
                    "pred_label": label_names[int(preds[j])],
                    "confidence": round(float(probs[j, preds[j]]), 4),
                    "probabilities": {label_names[k]: round(float(probs[j, k]), 4) for k in range(len(label_names))},
                })
    return out


def score_predictions(preds: list[dict[str, Any]], label_ids: list[int], label_names: list[str]) -> dict[str, Any]:
    from sklearn.metrics import precision_recall_fscore_support
    y_true = [p["gold_id"] for p in preds]
    y_pred = [p["pred_id"] for p in preds]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average=None, zero_division=0
    )
    per_class = []
    for i, lid in enumerate(label_ids):
        per_class.append({
            "id": lid,
            "role": label_names[i],
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "reference_count": int(support[i]),
        })
    macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    accuracy = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))
    return {
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(accuracy, 4),
        "spans": len(preds),
        "per_class": per_class,
        "undefined_f1_rule": "zero_division=0; F1 is 0 when precision + recall is 0",
    }


def _train_one(tokenizer, base_name: str, train_examples: list[dict[str, Any]],
               lr: float, epochs: int, weight_decay: float, label_names: list[str],
               log_prefix: str, class_weight: str | None = None) -> tuple[Any, list[dict[str, Any]]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification

    loss_weight = None
    if class_weight == "balanced":
        counts = np.bincount([e["label_id"] for e in train_examples], minlength=len(label_names)).astype(float)
        weights = len(train_examples) / (len(label_names) * np.maximum(counts, 1.0))
        loss_weight = torch.tensor(weights, dtype=torch.float)

    _set_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=len(label_names))
    model.train()
    train_texts = [e["model_input"] for e in train_examples]
    train_labels = [e["label_id"] for e in train_examples]
    enc = tokenizer(train_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(train_labels, dtype=torch.long))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(0.1 * total_steps))
    log: list[dict[str, Any]] = []
    step = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        for input_ids, attention_mask, labels in loader:
            step += 1
            # linear warmup then linear decay
            if step <= warmup:
                lr_now = lr * step / warmup
            else:
                lr_now = lr * max(0.0, (total_steps - step) / max(1, total_steps - warmup))
            for g in optimizer.param_groups:
                g["lr"] = lr_now
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=loss_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
            if n_batches % 20 == 0:
                msg = f"{log_prefix} epoch {epoch} batch {n_batches}/{len(loader)} loss {epoch_loss / n_batches:.4f} lr {lr_now:.2e}"
                logger.info(msg)
                log.append({"event": "batch", "epoch": epoch, "batch": n_batches, "avg_loss": round(epoch_loss / n_batches, 4), "lr": lr_now})
        entry = {"event": "epoch_end", "epoch": epoch, "epoch_loss": round(epoch_loss / max(1, n_batches), 4),
                 "elapsed_seconds": round(time.time() - t0, 1)}
        log.append(entry)
        logger.info("%s epoch %s done: loss %.4f elapsed %.1fs", log_prefix, epoch, entry["epoch_loss"], entry["elapsed_seconds"])
    return model, log


def train_and_evaluate() -> dict[str, Any]:
    """Train initial/fine-tuned meeting models, tune on dev, evaluate on public_eval, save artifacts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config.ensure_dirs()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    label_ids, label_names = load_label_schema()
    label_to_id = {n: i for i, n in enumerate(label_names)}
    train_examples = make_examples("train", label_to_id)
    dev_examples = make_examples("dev", label_to_id)
    eval_examples = make_examples("public_eval", label_to_id)
    dataset_stats = {
        "train_meetings": len({e["meeting_id"] for e in train_examples}), "train_spans": len(train_examples),
        "dev_meetings": len({e["meeting_id"] for e in dev_examples}), "dev_spans": len(dev_examples),
        "public_eval_meetings": len({e["meeting_id"] for e in eval_examples}), "public_eval_spans": len(eval_examples),
        "base_model": config.MEETING_BASE_MODEL,
        "context_rule": f"previous span (last {NEIGHBOUR_WORDS} words) + ' [CTX] ' + target span + ' [CTX] ' + next span (first {NEIGHBOUR_WORDS} words); max_length={MAX_LEN}",
        "loss": "cross-entropy with inverse-frequency class weights (from train split only); initial baseline uses the untrained head",
        "model_inputs": ["context text only (neighbour spans + target span); no labels, split ids, origin fields or reference outputs"],
    }
    logger.info("Meeting dataset: %s", dataset_stats)

    tokenizer = AutoTokenizer.from_pretrained(config.MEETING_BASE_MODEL)
    # Initial baseline: same architecture, label mapping, spans and context rule; classification head is randomly
    # initialised and the model has NOT been fine-tuned on train.jsonl.
    _set_seed(42)
    initial_model = AutoModelForSequenceClassification.from_pretrained(config.MEETING_BASE_MODEL, num_labels=len(label_names))
    initial_dir = config.MEETING_DIR / "initial_model"
    initial_model.save_pretrained(str(initial_dir))
    tokenizer.save_pretrained(str(initial_dir))

    dev_initial = _predict_examples(initial_model, tokenizer, dev_examples, label_names)
    eval_initial = _predict_examples(initial_model, tokenizer, eval_examples, label_names)
    dev_initial_score = score_predictions(dev_initial, label_ids, label_names)
    eval_initial_score = score_predictions(eval_initial, label_ids, label_names)
    logger.info("Initial model: dev macro-F1 %.4f, public_eval macro-F1 %.4f", dev_initial_score["macro_f1"], eval_initial_score["macro_f1"])

    tuning_log = []
    best_run = None
    best_dev = -1.0
    best_model = None
    for run_cfg in TUNING_RUNS:
        model, run_log = _train_one(
            tokenizer, config.MEETING_BASE_MODEL, train_examples,
            lr=run_cfg["lr"], epochs=run_cfg["epochs"], weight_decay=run_cfg["weight_decay"],
            label_names=label_names, log_prefix=f"run(lr={run_cfg['lr']},ep={run_cfg['epochs']})",
            class_weight=run_cfg.get("class_weight"),
        )
        dev_preds = _predict_examples(model, tokenizer, dev_examples, label_names)
        dev_score = score_predictions(dev_preds, label_ids, label_names)
        entry = {
            "config": run_cfg,
            "dev_macro_f1": dev_score["macro_f1"],
            "dev_micro_f1": dev_score["micro_f1"],
            "dev_per_class": dev_score["per_class"],
            "train_log": run_log,
        }
        tuning_log.append(entry)
        logger.info("Tuning run lr=%s epochs=%s -> dev macro-F1 %.4f", run_cfg["lr"], run_cfg["epochs"], dev_score["macro_f1"])
        if dev_score["macro_f1"] > best_dev:
            best_dev = dev_score["macro_f1"]
            best_run = run_cfg
            best_model = model

    tuned_dir = config.MEETING_DIR / "final_model"
    best_model.save_pretrained(str(tuned_dir))
    tokenizer.save_pretrained(str(tuned_dir))

    dev_tuned = _predict_examples(best_model, tokenizer, dev_examples, label_names)
    eval_tuned = _predict_examples(best_model, tokenizer, eval_examples, label_names)
    dev_tuned_score = score_predictions(dev_tuned, label_ids, label_names)
    eval_tuned_score = score_predictions(eval_tuned, label_ids, label_names)

    # Save predictions (public_eval and dev), marking Client A meeting predictions as matter-a private.
    def _tag(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            out.append({**r, "split": split, "matter_id": "matter-a" if r["meeting_id"] == "matter-a-meeting" else None})
        return out

    write_jsonl(config.MEETING_DIR / "predictions_public_eval.jsonl", _tag(eval_tuned, "public_eval"))
    write_jsonl(config.MEETING_DIR / "predictions_public_eval_initial.jsonl", _tag(eval_initial, "public_eval"))
    write_jsonl(config.MEETING_DIR / "predictions_dev.jsonl", _tag(dev_tuned, "dev"))
    write_jsonl(config.MEETING_DIR / "predictions_dev_initial.jsonl", _tag(dev_initial, "dev"))

    # Error examples on public_eval
    errors = []
    for p in eval_tuned:
        if p["pred_id"] != p["gold_id"]:
            errors.append({
                "meeting_id": p["meeting_id"], "span_id": p["span_id"], "text": p["text"],
                "gold": p["label"], "predicted": p["pred_label"], "confidence": p["confidence"],
                "matter_id": "matter-a" if p["meeting_id"] == "matter-a-meeting" else None,
            })

    results = {
        "dataset": dataset_stats,
        "label_order": label_names,
        "initial_baseline": {
            "explanation": (
                f"A pretrained {config.MEETING_BASE_MODEL} encoder with a newly initialised 12-label classification head. "
                "Its weights are not trained on meeting labels, so its predictions are essentially untrained/random "
                "except for any tiny head initialisation bias. It uses the same spans, context rule and label mapping."
            ),
            "dev": dev_initial_score,
            "public_eval": eval_initial_score,
        },
        "fine_tuned": {
            "tuning_only_on": "dev.jsonl (10 meetings)",
            "selected_config": best_run,
            "dev": dev_tuned_score,
            "public_eval": eval_tuned_score,
            "trained_on": "train.jsonl (80 meetings, 3893 spans); public_eval and Client A meeting never used for training or tuning",
        },
        "tuning_log": [
            {k: v for k, v in e.items() if k != "train_log"} for e in tuning_log
        ],
        "selected_training_log": next(e["train_log"] for e in tuning_log if e["config"] == best_run),
        "public_eval_macro_f1_delta": round(eval_tuned_score["macro_f1"] - eval_initial_score["macro_f1"], 4),
        "error_count_public_eval": len(errors),
        "error_examples": errors[:30],
        "saved_artifacts": {
            "initial_model": "artifacts/meeting/initial_model",
            "fine_tuned_model": "artifacts/meeting/final_model",
            "predictions": "artifacts/meeting/predictions_public_eval.jsonl",
            "initial_predictions": "artifacts/meeting/predictions_public_eval_initial.jsonl",
            "dev_predictions": "artifacts/meeting/predictions_dev.jsonl",
        },
        "limitations": [
            "Synthetic meetings use recurring phrases/templates; high scores may not transfer to real transcripts.",
            "Client A's meeting is in public_eval but is private Client A evidence; it is excluded from training and tuning.",
            "Each span is classified with at most one neighbour on each side in a single 128-token window; long-range revision/cancellation is handled downstream in minutes rules, not by the classifier.",
            "Initial and fine-tuned models use the same architecture, label order, spans and context rule; only the weights change.",
        ],
    }
    write_json(config.MEETING_DIR / "evaluation.json", results)
    write_json(config.MEETING_DIR / "training_log.json", {
        "dataset": dataset_stats, "tuning_runs": tuning_log, "selected_config": best_run,
        "initial_dev_macro_f1": dev_initial_score["macro_f1"],
        "fine_tuned_dev_macro_f1": dev_tuned_score["macro_f1"],
        "initial_public_eval_macro_f1": eval_initial_score["macro_f1"],
        "fine_tuned_public_eval_macro_f1": eval_tuned_score["macro_f1"],
    })
    logger.info("Fine-tuned model: dev macro-F1 %.4f, public_eval macro-F1 %.4f (initial %.4f)",
                eval_tuned_score["macro_f1"], eval_tuned_score["macro_f1"], eval_initial_score["macro_f1"])
    return results


def saved_model_fingerprint() -> str:
    """Fingerprint of the saved fine-tuned meeting model, used in matter-scoped cache keys so stale minutes are not served."""
    model_dir = config.MEETING_DIR / "final_model"
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = model_dir / name
        if path.exists():
            st = path.stat()
            return f"{name}:{st.st_size}:{int(st.st_mtime)}"
    raise FileNotFoundError(f"Meeting model weights not found in {model_dir}. Run scripts/06_train_meeting_model.py")


def load_predictor(model_dir: Path | str | None = None):
    """Load the saved fine-tuned meeting model and tokenizer for inference."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir) if model_dir else config.MEETING_DIR / "final_model"
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Meeting model not found at {model_dir}. Run scripts/05_train_meeting_model.py")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    return model, tokenizer


def predict_meeting_row(meeting_row: dict[str, Any], model, tokenizer) -> list[dict[str, Any]]:
    label_ids, label_names = load_label_schema()
    spans = meeting_row["spans"]
    examples = []
    for i, s in enumerate(spans):
        examples.append({
            "meeting_id": meeting_row["meeting_id"], "span_id": s["span_id"], "turn_id": s["turn_id"],
            "speaker": s["speaker"], "text": s["text"], "offset_start": s["offset_start"],
            "offset_end": s["offset_end"], "label": s.get("label", ""),
            "label_id": label_ids.index(next(k for k, v in zip(label_ids, label_names) if v == s.get("label"))) if s.get("label") in label_names else 0,
            "model_input": build_context_text(spans, i),
        })
    preds = _predict_examples(model, tokenizer, examples, label_names)
    return [
        {
            "span_id": p["span_id"], "turn_id": p["turn_id"], "speaker": p["speaker"], "text": p["text"],
            "offset_start": p["offset_start"], "offset_end": p["offset_end"],
            "role": p["pred_label"], "confidence": p["confidence"], "probabilities": p["probabilities"],
            "reference_role_if_any": p["label"] or None,
        }
        for p in preds
    ]
