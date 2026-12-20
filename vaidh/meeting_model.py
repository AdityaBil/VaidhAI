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
    {"lr": 5e-5, "epochs": 6, "weight_decay": 0.01, "cw_alpha": 0.5, "label_smoothing": 0.05},
    {"lr": 3e-5, "epochs": 6, "weight_decay": 0.01, "cw_alpha": 0.5, "label_smoothing": 0.05},
]


def load_label_schema() -> tuple[list[int], list[str]]:
    schema = read_json(config.MEETINGS_DIR / "label_schema.json")
    labels = sorted(schema["labels"], key=lambda x: x["id"])
    return [l["id"] for l in labels], [l["name"] for l in labels]


def _pos_bucket(i: int, n: int) -> str:
    r = i / max(1, n)
    if r < 0.2:
        return "start"
    if r < 0.45:
        return "early_mid"
    if r < 0.75:
        return "late_mid"
    return "end"


def build_context_text(spans: list[dict[str, Any]], i: int, mode: str = "v0_baseline") -> str:
    """Fixed leak-free context rule used identically for initial and fine-tuned models.

    Never includes speaker names, gold labels, annotation-origin fields, or split IDs.
    """
    target = spans[i]["text"].strip()
    if mode == "v0_baseline":
        prev = spans[i - 1]["text"].strip() if i > 0 else ""
        nxt = spans[i + 1]["text"].strip() if i + 1 < len(spans) else ""
        prev = " ".join(prev.split()[-NEIGHBOUR_WORDS:])
        nxt = " ".join(nxt.split()[:NEIGHBOUR_WORDS])
        return f"{prev} [CTX] {target} [CTX] {nxt}".strip()
    n = len(spans)
    cur_t = spans[i].get("turn_id")
    cur_sp = spans[i].get("speaker")
    prev_same_turn = "same_turn" if (i > 0 and spans[i - 1].get("turn_id") == cur_t) else "new_turn"
    prev_same_spk = "same_spk" if (i > 0 and spans[i - 1].get("speaker") == cur_sp) else "chg_spk"
    nxt_same_turn = "same_turn_next" if (i + 1 < n and spans[i + 1].get("turn_id") == cur_t) else "end_turn"
    pb = _pos_bucket(i, n)
    pct = int(round(100 * i / max(1, n - 1)))
    is_q = "qmark" if target.endswith("?") else "stmt"
    wlen = len(target.split())
    meta = f"pos={pb}({pct}%) | {prev_same_turn} | {prev_same_spk} | {nxt_same_turn} | words={wlen} | {is_q}"
    if mode == "v2_meta_wide":
        prev2 = " ".join(spans[i - 2]["text"].strip().split()[-20:]) if i > 1 else ""
        prev1 = " ".join(spans[i - 1]["text"].strip().split()[-36:]) if i > 0 else ""
        nxt1 = " ".join(spans[i + 1]["text"].strip().split()[:36]) if i + 1 < n else ""
        nxt2 = " ".join(spans[i + 2]["text"].strip().split()[:20]) if i + 2 < n else ""
        pt = "same" if (i > 0 and spans[i - 1].get("turn_id") == cur_t) else "prev"
        nt = "same" if (i + 1 < n and spans[i + 1].get("turn_id") == cur_t) else "next"
        return f"{meta} | P2: {prev2} | P1({pt}): {prev1} [TGT] {target} [/TGT] N1({nt}): {nxt1} | N2: {nxt2}"
    if mode == "v3_deberta_clean":
        prev2 = " ".join(spans[i - 2]["text"].strip().split()[-24:]) if i > 1 else ""
        prev1 = " ".join(spans[i - 1]["text"].strip().split()[-40:]) if i > 0 else ""
        nxt1 = " ".join(spans[i + 1]["text"].strip().split()[:40]) if i + 1 < n else ""
        nxt2 = " ".join(spans[i + 2]["text"].strip().split()[:24]) if i + 2 < n else ""
        pt = "same turn" if (i > 0 and spans[i - 1].get("turn_id") == cur_t) else "prior turn"
        nt = "same turn" if (i + 1 < n and spans[i + 1].get("turn_id") == cur_t) else "next turn"
        head = f"Meeting position: {pb} ({pct}%). Turn: {prev_same_turn.replace('_', ' ')}, {nxt_same_turn.replace('_', ' ')}. Length: {wlen} words."
        return f"{head} Earlier: {prev2} // Previous ({pt}): {prev1} >> TARGET: {target} << Following ({nt}): {nxt1} // Later: {nxt2}"
    raise ValueError(f"Unknown meeting input mode: {mode}")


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


def make_examples(split: str, label_to_id: dict[str, int], input_mode: str = "v0_baseline") -> list[dict[str, Any]]:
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
                "model_input": build_context_text(spans, i, mode=input_mode),
            })
    return examples


def _set_seed(seed: int = 42) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_examples(model, tokenizer, examples: list[dict[str, Any]], label_names: list[str],
                      batch_size: int = 64, max_len: int | None = None, device: str = "cpu") -> list[dict[str, Any]]:
    import torch
    model.eval()
    ml = max_len or MAX_LEN
    out = []
    texts = [e["model_input"] for e in examples]
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=ml, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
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
               dev_examples: list[dict[str, Any]] | None,
               label_ids: list[int], label_names: list[str],
               lr: float, epochs: int, weight_decay: float,
               log_prefix: str, cw_alpha: float = 0.0, label_smoothing: float = 0.0,
               max_len: int = MAX_LEN, batch_size: int = BATCH_SIZE, grad_accum: int = 1,
               warmup_ratio: float = 0.1, patience: int = 2, seed: int = 42,
               device: str = "cpu") -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    import copy
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification

    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev_t = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda

    loss_weight = None
    if cw_alpha and cw_alpha > 0.0:
        counts = np.bincount([e["label_id"] for e in train_examples], minlength=len(label_names)).astype(float)
        weights = (len(train_examples) / (len(label_names) * np.maximum(counts, 1.0))) ** cw_alpha
        weights = weights / np.mean(weights)
        loss_weight = torch.tensor(weights, dtype=torch.float, device=dev_t)

    _set_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=len(label_names))
    model.to(dev_t)
    train_texts = [e["model_input"] for e in train_examples]
    train_labels = [e["label_id"] for e in train_examples]
    enc = tokenizer(train_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(train_labels, dtype=torch.long))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, math.ceil(len(loader) / max(1, grad_accum)))
    total_steps = max(1, steps_per_ep * epochs)
    warmup = max(1, int(warmup_ratio * total_steps))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log: list[dict[str, Any]] = []
    opt_step = 0
    best_dev_macro = -1.0
    best_dev_score = None
    best_epoch = 0
    best_state = None
    no_improve = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for bi, (input_ids, attention_mask, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(dev_t, non_blocking=use_cuda)
            attention_mask = attention_mask.to(dev_t, non_blocking=use_cuda)
            labels = labels.to(dev_t, non_blocking=use_cuda)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_loss = torch.nn.functional.cross_entropy(
                    outputs.logits, labels, weight=loss_weight, label_smoothing=label_smoothing
                )
                loss = raw_loss / max(1, grad_accum)
            scaler.scale(loss).backward()
            epoch_loss += float(raw_loss.item())
            n_batches += 1
            if bi % grad_accum == 0 or bi == len(loader):
                opt_step += 1
                if opt_step <= warmup:
                    lr_now = lr * opt_step / warmup
                else:
                    prog = (opt_step - warmup) / max(1, total_steps - warmup)
                    lr_now = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for g in optimizer.param_groups:
                    g["lr"] = lr_now
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        entry: dict[str, Any] = {
            "event": "epoch_end", "epoch": epoch,
            "epoch_loss": round(epoch_loss / max(1, n_batches), 4),
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        if dev_examples:
            dev_preds = _predict_examples(model, tokenizer, dev_examples, label_names,
                                          batch_size=64, max_len=max_len, device=str(dev_t))
            dev_sc = score_predictions(dev_preds, label_ids, label_names)
            entry["dev_macro_f1"] = dev_sc["macro_f1"]
            entry["dev_micro_f1"] = dev_sc["micro_f1"]
            logger.info("%s epoch %s/%s loss=%.4f dev_macro=%.4f dev_micro=%.4f elapsed=%.1fs",
                        log_prefix, epoch, epochs, entry["epoch_loss"], dev_sc["macro_f1"], dev_sc["micro_f1"], entry["elapsed_seconds"])
            if dev_sc["macro_f1"] > best_dev_macro:
                best_dev_macro = dev_sc["macro_f1"]
                best_dev_score = dev_sc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    log.append(entry)
                    logger.info("%s early stop at epoch %s (best epoch %s dev_macro=%.4f)", log_prefix, epoch, best_epoch, best_dev_macro)
                    break
        else:
            logger.info("%s epoch %s done: loss %.4f elapsed %.1fs", log_prefix, epoch, entry["epoch_loss"], entry["elapsed_seconds"])
        log.append(entry)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    meta = {"best_epoch": best_epoch or epochs, "device_used": str(dev_t), "amp_fp16": use_amp,
            "best_dev_score": best_dev_score}
    return model, log, meta


def train_and_evaluate(device: str = "auto", model_path_override: str | None = None,
                       input_mode: str | None = None, max_len: int | None = None,
                       runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Train initial/fine-tuned meeting models, tune on dev, evaluate on public_eval once, save artifacts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config.ensure_dirs()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    if device == "auto":
        run_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        run_device = device
    base_source = model_path_override or config.MEETING_BASE_MODEL
    mode = input_mode or config.MEETING_INPUT_MODE
    ml = int(max_len or config.MEETING_MAX_LEN)
    run_grid = runs or TUNING_RUNS

    label_ids, label_names = load_label_schema()
    label_to_id = {n: i for i, n in enumerate(label_names)}
    train_examples = make_examples("train", label_to_id, input_mode=mode)
    dev_examples = make_examples("dev", label_to_id, input_mode=mode)
    eval_examples = make_examples("public_eval", label_to_id, input_mode=mode)
    ctx_desc = (
        f"previous span (last {NEIGHBOUR_WORDS} words) + ' [CTX] ' + target span + ' [CTX] ' + next span (first {NEIGHBOUR_WORDS} words); max_length={ml}"
        if mode == "v0_baseline"
        else f"mode={mode} (position bucket/%, turn transition, same/change speaker flag, length, qmark, +/-2 neighbour spans, [TGT]/[/TGT] markers; no speaker names or labels); max_length={ml}"
    )
    dataset_stats = {
        "train_meetings": len({e["meeting_id"] for e in train_examples}), "train_spans": len(train_examples),
        "dev_meetings": len({e["meeting_id"] for e in dev_examples}), "dev_spans": len(dev_examples),
        "public_eval_meetings": len({e["meeting_id"] for e in eval_examples}), "public_eval_spans": len(eval_examples),
        "base_model": config.MEETING_BASE_MODEL,
        "input_mode": mode,
        "max_len": ml,
        "context_rule": ctx_desc,
        "device_trained": run_device,
        "loss": "cross-entropy with optional dampened class weights (from train split only) and label smoothing; cosine lr + early stopping on dev macro-F1",
        "model_inputs": ["leak-free span context + structural metadata only (no speaker names, labels, split ids, origin fields or reference outputs)"],
    }
    logger.info("Meeting dataset: %s", dataset_stats)

    tokenizer = AutoTokenizer.from_pretrained(base_source)
    # Initial baseline: same architecture, label mapping, spans and context rule; classification head is randomly
    # initialised and the model has NOT been fine-tuned on train.jsonl.
    _set_seed(42)
    initial_model = AutoModelForSequenceClassification.from_pretrained(base_source, num_labels=len(label_names))
    initial_dir = config.MEETING_DIR / "initial_model"
    initial_model.save_pretrained(str(initial_dir))
    tokenizer.save_pretrained(str(initial_dir))
    write_json(initial_dir / "vaidh_meta.json", {"base_model": config.MEETING_BASE_MODEL, "input_mode": mode, "max_len": ml, "trained": False})

    dev_initial = _predict_examples(initial_model, tokenizer, dev_examples, label_names, max_len=ml, device="cpu")
    eval_initial = _predict_examples(initial_model, tokenizer, eval_examples, label_names, max_len=ml, device="cpu")
    dev_initial_score = score_predictions(dev_initial, label_ids, label_names)
    eval_initial_score = score_predictions(eval_initial, label_ids, label_names)
    logger.info("Initial model: dev macro-F1 %.4f, public_eval macro-F1 %.4f", dev_initial_score["macro_f1"], eval_initial_score["macro_f1"])

    tuning_log = []
    best_run = None
    best_dev = -1.0
    best_model = None
    best_meta = None
    for run_cfg in run_grid:
        model, run_log, rmeta = _train_one(
            tokenizer, base_source, train_examples, dev_examples,
            label_ids=label_ids, label_names=label_names,
            lr=run_cfg["lr"], epochs=run_cfg["epochs"], weight_decay=run_cfg.get("weight_decay", 0.01),
            log_prefix=f"run(lr={run_cfg['lr']},ep={run_cfg['epochs']},a={run_cfg.get('cw_alpha',0.0)},ls={run_cfg.get('label_smoothing',0.0)})",
            cw_alpha=float(run_cfg.get("cw_alpha", 0.0)),
            label_smoothing=float(run_cfg.get("label_smoothing", 0.0)),
            max_len=ml,
            batch_size=int(run_cfg.get("batch_size", BATCH_SIZE)),
            grad_accum=int(run_cfg.get("grad_accum", 1)),
            warmup_ratio=float(run_cfg.get("warmup_ratio", 0.1)),
            patience=int(run_cfg.get("patience", 2)),
            seed=int(run_cfg.get("seed", 42)),
            device=run_device,
        )
        dev_score = rmeta["best_dev_score"] or score_predictions(
            _predict_examples(model, tokenizer, dev_examples, label_names, max_len=ml, device="cpu"),
            label_ids, label_names,
        )
        entry = {
            "config": {**run_cfg, "input_mode": mode, "max_len": ml, "best_epoch": rmeta["best_epoch"]},
            "dev_macro_f1": dev_score["macro_f1"],
            "dev_micro_f1": dev_score["micro_f1"],
            "dev_per_class": dev_score["per_class"],
            "train_log": run_log,
        }
        tuning_log.append(entry)
        logger.info("Tuning run %s -> best_ep=%s dev macro-F1 %.4f", run_cfg, rmeta["best_epoch"], dev_score["macro_f1"])
        if dev_score["macro_f1"] > best_dev:
            best_dev = dev_score["macro_f1"]
            best_run = entry["config"]
            best_model = model
            best_meta = rmeta

    tuned_dir = config.MEETING_DIR / "final_model"
    best_model.save_pretrained(str(tuned_dir))
    tokenizer.save_pretrained(str(tuned_dir))
    write_json(tuned_dir / "vaidh_meta.json", {
        "base_model": config.MEETING_BASE_MODEL,
        "input_mode": mode,
        "max_len": ml,
        "trained": True,
        "selected_config": best_run,
        "best_epoch": best_meta["best_epoch"] if best_meta else None,
        "device_trained": run_device,
    })

    # Always evaluate saved model on CPU so numbers match CPU app runtime
    dev_tuned = _predict_examples(best_model, tokenizer, dev_examples, label_names, max_len=ml, device="cpu")
    eval_tuned = _predict_examples(best_model, tokenizer, eval_examples, label_names, max_len=ml, device="cpu")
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
            f"Each span is classified with local neighbour context in a single {ml}-token window (mode={mode}); long-range revision/cancellation is handled downstream in minutes rules, not by the classifier.",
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
                dev_tuned_score["macro_f1"], eval_tuned_score["macro_f1"], eval_initial_score["macro_f1"])
    return results


def saved_model_fingerprint() -> str:
    """Fingerprint of the saved fine-tuned meeting model, used in matter-scoped cache keys so stale minutes are not served."""
    model_dir = config.MEETING_DIR / "final_model"
    meta_path = model_dir / "vaidh_meta.json"
    meta_tag = ""
    if meta_path.exists():
        mst = meta_path.stat()
        meta_tag = f"|meta:{mst.st_size}:{int(mst.st_mtime)}"
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = model_dir / name
        if path.exists():
            st = path.stat()
            return f"{name}:{st.st_size}:{int(st.st_mtime)}{meta_tag}"
    raise FileNotFoundError(f"Meeting model weights not found in {model_dir}. Run scripts/06_train_meeting_model.py")


def load_predictor(model_dir: Path | str | None = None):
    """Load the saved fine-tuned meeting model and tokenizer for inference."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir) if model_dir else config.MEETING_DIR / "final_model"
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Meeting model not found at {model_dir}. Run scripts/06_train_meeting_model.py")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    return model, tokenizer


def predict_meeting_row(meeting_row: dict[str, Any], model, tokenizer,
                        input_mode: str | None = None, max_len: int | None = None) -> list[dict[str, Any]]:
    meta_path = config.MEETING_DIR / "final_model" / "vaidh_meta.json"
    if (input_mode is None or max_len is None) and meta_path.exists():
        meta = read_json(meta_path)
        input_mode = input_mode or meta.get("input_mode", "v0_baseline")
        max_len = max_len or int(meta.get("max_len", MAX_LEN))
    input_mode = input_mode or config.MEETING_INPUT_MODE
    max_len = max_len or config.MEETING_MAX_LEN
    label_ids, label_names = load_label_schema()
    spans = meeting_row["spans"]
    examples = []
    for i, s in enumerate(spans):
        examples.append({
            "meeting_id": meeting_row["meeting_id"], "span_id": s["span_id"], "turn_id": s["turn_id"],
            "speaker": s["speaker"], "text": s["text"], "offset_start": s["offset_start"],
            "offset_end": s["offset_end"], "label": s.get("label", ""),
            "label_id": label_ids.index(next(k for k, v in zip(label_ids, label_names) if v == s.get("label"))) if s.get("label") in label_names else 0,
            "model_input": build_context_text(spans, i, mode=input_mode),
        })
    preds = _predict_examples(model, tokenizer, examples, label_names, max_len=max_len, device="cpu")
    return [
        {
            "span_id": p["span_id"], "turn_id": p["turn_id"], "speaker": p["speaker"], "text": p["text"],
            "offset_start": p["offset_start"], "offset_end": p["offset_end"],
            "role": p["pred_label"], "confidence": p["confidence"], "probabilities": p["probabilities"],
            "reference_role_if_any": p["label"] or None,
        }
        for p in preds
    ]
