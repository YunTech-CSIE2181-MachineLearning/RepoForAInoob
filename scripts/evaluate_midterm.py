"""One-time held-out evaluation of FROZEN Track A validation selections.

No training, no search, no model selection based on held-out observations.
Default --check reads metadata and validates nine local best.pt paths WITHOUT
opening held-out images. --run performs one locked held-out evaluation and
writes resumable outputs. Run from any working directory:
    uv run python scripts/evaluate_midterm.py --check
    uv run python scripts/evaluate_midterm.py --run

The model and preprocessing are reconstructed from the original training code.
DO NOT adjust hyperparameters, augmentations or validation thresholds based on
held-out results. Keep selected_config.json and selected_augmentations.json fixed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "outputs_midterm"
SPLITS = ROOT / "outputs_topic10" / "splits"
DATA_ROOT = (ROOT / "data" / "mvtec_ad").resolve()
CATEGORIES = ("carpet", "bottle", "transistor")
SEEDS = (0, 1, 2)
TARGET_FPR = 0.10
PROTOCOL = "track-a-heldout-evaluation-v1"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def checked_paths_and_labels(rows: list[dict], category: str) -> None:
    paths = [r["path"] for r in rows]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate image paths in {category} split")
    for r in rows:
        p = (ROOT / r["path"]).resolve()
        if not p.is_relative_to(DATA_ROOT):
            raise ValueError(f"Unsafe data path in split CSV: {r['path']}")
        if r["category"] != category or int(r["label"]) != int(r["defect_type"] != "good"):
            raise ValueError(f"Inconsistent category/label in split: {r}")


def choose_val_threshold(val_rows: list[dict], fpr_target: float) -> dict:
    """Highest-recall threshold constrained by empirical VALIDATION FPR.

    Scores >= threshold are classified as defective. With fewer than 10 normal
    validation images, the 10% FPR budget permits zero false positives.
    Ties among normal scores are conservatively handled via nextafter.
    """
    negatives = sorted((float(r["score_defect"]) for r in val_rows if int(r["label"]) == 0), reverse=True)
    positives = [float(r["score_defect"]) for r in val_rows if int(r["label"]) == 1]
    if not negatives or not positives:
        raise ValueError("Validation set must contain both labels")
    for r in val_rows:
        score = float(r["score_defect"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid validation probability: {score}")
    allowed = math.floor(fpr_target * len(negatives) + 1e-12)
    # If allowed < n, threshold must exceed the (allowed+1)-th highest normal.
    # If allowed == n, all normal scores may be included: min threshold zero.
    threshold = 0.0 if allowed == len(negatives) else float(np.nextafter(negatives[allowed], np.inf))
    val_fp = sum(s >= threshold for s in negatives)
    val_tp = sum(s >= threshold for s in positives)
    if val_fp / len(negatives) > fpr_target + 1e-12:
        raise AssertionError("Validation FPR budget violated")
    return {
        "threshold": threshold,
        "validation_fpr": val_fp / len(negatives),
        "validation_recall": val_tp / len(positives),
        "validation_good_count": len(negatives),
        "validation_defect_count": len(positives),
        "allowed_validation_false_alarms": allowed,
    }


def preflight() -> tuple[dict, list[dict]]:
    config_path = RESULTS / "selected_config.json"
    aug_path = RESULTS / "selected_augmentations.json"
    if not config_path.is_file() or not aug_path.is_file():
        raise FileNotFoundError("Missing FROZEN validation selection files; run summarize_midterm.py first")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    augs = json.loads(aug_path.read_text(encoding="utf-8"))
    if config.get("selected_on") != "validation only" or augs.get("heldout_used") is not False:
        raise ValueError("Cannot establish that final choices were made without held-out data")
    if augs["hyperparameters"] != config["configuration"]:
        raise ValueError("Hyperparameters differ between frozen selection files")
    frozen = augs["selected_augmentation_by_category"]
    if set(frozen) != set(CATEGORIES):
        raise ValueError("Frozen augmentation selection must cover exactly 3 categories")

    plans = []
    for category in CATEGORIES:
        split_file = SPLITS / f"{category}_split_seed42.csv"
        if not split_file.is_file():
            raise FileNotFoundError(split_file)
        split_rows = read_csv(split_file)
        checked_paths_and_labels(split_rows, category)
        if set(r["split"] for r in split_rows) != {"train", "val", "heldout"}:
            raise ValueError(f"Bad split labels in {split_file}")
        val = [r for r in split_rows if r["split"] == "val"]
        heldout = [r for r in split_rows if r["split"] == "heldout"]
        if not heldout or {int(r["label"]) for r in heldout} != {0, 1}:
            raise ValueError(f"Held-out split missing one class: {category}")
        for seed in SEEDS:
            augmentation = frozen[category]
            stage = "final" if augmentation == "none" else "augment"
            run_dir = RESULTS / stage / f"{category}_{augmentation}_seed{seed}"
            status_file, preds_file, checkpoint = (run_dir / "status.json", run_dir / "val_predictions.csv", run_dir / "best.pt")
            for p in (status_file, preds_file, checkpoint):
                if not p.is_file() or not p.stat().st_size:
                    raise FileNotFoundError(f"Required local file missing or empty: {p}")
            status = json.loads(status_file.read_text(encoding="utf-8"))
            spec = status.get("spec", {})
            expected = {"protocol": "track-a-midterm-finetune-v1", "category": category,
                        "seed": seed, "augmentation": augmentation, **config["configuration"]}
            if status.get("status") != "complete" or any(spec.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Run is incomplete or wrong configuration: {run_dir}")
            if spec.get("split_csv_sha256") != sha256(split_file):
                raise ValueError(f"Split has changed since training: {split_file}")
            if spec.get("input_size") != 224 or spec.get("cache_size") != 256:
                raise ValueError(f"Unsupported image preprocessing in {run_dir}")
            recorded = read_csv(preds_file)
            actual_val = {r["path"]: int(r["label"]) for r in val}
            if {r["path"]: int(r["label"]) for r in recorded} != actual_val or len(recorded) != len(val):
                raise ValueError(f"Validation predictions and fixed split mismatch: {preds_file}")
            thresh = choose_val_threshold(recorded, TARGET_FPR)
            plans.append({"category": category, "seed": seed, "augmentation": augmentation,
                          "stage": stage, "run": run_dir.name, "run_dir": run_dir,
                          "checkpoint": checkpoint, "checkpoint_sha256": sha256(checkpoint),
                          "status": status, "threshold_info": thresh,
                          "split_sha256": sha256(split_file), "heldout": heldout, "val": val,
                          "val_predictions": recorded})
    locked = {
        "protocol": PROTOCOL,
        "selection_config_sha256": sha256(config_path),
        "selection_augmentations_sha256": sha256(aug_path),
        "score": "softmax(class_defect)",
        "positive_label": 1,
        "decision": "score_defect >= validation_threshold",
        "validation_threshold_policy": "most permissive empirical threshold with validation FPR <= 0.10, conservative on ties",
        "heldout_recall_at_10pct_fpr": "max held-out ROC TPR over points with held-out FPR <= 0.10; evaluation metric only",
        "target_fpr": TARGET_FPR,
        "runs": [{"category": p["category"], "seed": p["seed"], "augmentation": p["augmentation"],
                  "checkpoint_sha256": p["checkpoint_sha256"],
                  "split_sha256": p["split_sha256"], "validation_threshold": p["threshold_info"]["threshold"]}
                 for p in plans],
    }
    return locked, plans


class EvalDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        p = (ROOT / row["path"]).resolve()
        if not p.is_relative_to(DATA_ROOT):
            raise ValueError(f"Invalid image path: {row['path']}")
        with Image.open(p) as image:
            resized = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        return self.transform(resized), int(row["label"]), i


def run_predictions(plan: dict, device: torch.device, batch_size: int, validation_only: bool = False) -> list[dict]:
    checkpoint = torch.load(plan["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint.get("signature") != plan["status"]["signature"] or checkpoint.get("spec") != plan["status"]["spec"]:
        raise ValueError(f"Checkpoint metadata mismatch: {plan['checkpoint']}")
    if checkpoint["epoch"] != plan["status"]["best_epoch"]:
        raise ValueError(f"Checkpoint is not the documented best epoch: {plan['checkpoint']}")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    # First reproduce the saved validation predictions from this exact checkpoint.
    def infer(rows: list[dict]) -> list[dict]:
        loader = DataLoader(EvalDataset(rows), batch_size=batch_size, shuffle=False, num_workers=0)
        records = []
        with torch.inference_mode():
            for x, y, indices in loader:
                probs = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().tolist()
                for label, i, score in zip(y.tolist(), indices.tolist(), probs):
                    row = rows[i]
                    records.append({"path": row["path"], "label": label, "score_defect": float(score),
                                    "defect_type": row["defect_type"], "mask": row.get("mask", "")})
        return records

    actual_val = infer(plan["val"])
    saved_val = {r["path"]: float(r["score_defect"]) for r in plan["val_predictions"]}
    # GPU kernels may show small numerical differences; stop on material mismatch.
    max_diff = max(abs(r["score_defect"] - saved_val[r["path"]]) for r in actual_val)
    if max_diff > 5e-4:
        raise RuntimeError(f"Validation predictions differ from saved checkpoint by {max_diff:g} in {plan['run']}; "
                           "stop BEFORE held-out. Check CUDA/PyTorch and checkpoint integrity.")
    print(f"  Saved validation scores reproduced (max delta {max_diff:.2g})", flush=True)
    if validation_only:
        return []  # Crucially, NO held-out images opened here.
    # The held-out set is accessed ONLY after all selections are locked.
    return infer(plan["heldout"])


def compute_metrics(plan: dict, predictions: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    y = np.asarray([int(r["label"]) for r in predictions])
    score = np.asarray([float(r["score_defect"]) for r in predictions])
    if len(predictions) != len(plan["heldout"]):
        raise ValueError("Held-out image count mismatch")
    if not np.isfinite(score).all():
        raise ValueError("Held-out scores contain NaN/inf")
    threshold = plan["threshold_info"]["threshold"]
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    fpr, tpr, roc_threshold = roc_curve(y, score, pos_label=1, drop_intermediate=False)
    constrained_recall = float(np.max(tpr[fpr <= TARGET_FPR + 1e-12]))
    metrics = {
        "category": plan["category"], "seed": plan["seed"], "augmentation": plan["augmentation"],
        "heldout_count": len(y), "heldout_good_count": int((y == 0).sum()),
        "heldout_defect_count": int((y == 1).sum()),
        "auroc": float(roc_auc_score(y, score)),
        "recall_at_10pct_fpr": constrained_recall,
        "validation_threshold": threshold,
        "validation_fpr": plan["threshold_info"]["validation_fpr"],
        "validation_recall": plan["threshold_info"]["validation_recall"],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "threshold_recall": float(tp / (tp + fn)),
        "threshold_fpr": float(fp / (fp + tn)),
        "threshold_accuracy": float((tp + tn) / len(y)),
    }
    output = []
    for i, r in enumerate(predictions):
        output.append({"category": plan["category"], "seed": plan["seed"],
                       "augmentation": plan["augmentation"], "path": r["path"],
                       "defect_type": r["defect_type"], "mask": r["mask"],
                       "label": int(r["label"]), "score_defect": float(r["score_defect"]),
                       "validation_threshold": threshold, "predicted_label": int(pred[i]),
                       "outcome": "FP" if (y[i] == 0 and pred[i] == 1) else
                                  "FN" if (y[i] == 1 and pred[i] == 0) else
                                  "TP" if y[i] == 1 else "TN"})
    roc_rows = [{"category": plan["category"], "seed": plan["seed"],
                 "fpr": float(f), "tpr": float(t),
                 "threshold": float(th)} for f, t, th in zip(fpr, tpr, roc_threshold)]
    return metrics, output, roc_rows


def make_summary(all_metrics: list[dict], all_predictions: list[dict], all_roc: list[dict], folder: Path) -> None:
    fields = list(all_metrics[0])
    write_csv(folder / "metrics_per_seed.csv", all_metrics, fields)
    write_csv(folder / "predictions.csv", all_predictions, list(all_predictions[0]))
    write_csv(folder / "roc_curves.csv", all_roc, list(all_roc[0]))

    metrics_to_average = ["auroc", "recall_at_10pct_fpr", "threshold_recall", "threshold_fpr", "threshold_accuracy"]
    summaries = []
    for category in CATEGORIES:
        group = [r for r in all_metrics if r["category"] == category]
        if len(group) != 3:
            raise RuntimeError(f"Need 3 seeds for {category}")
        row = {"category": category, "seeds": 3, "augmentation": group[0]["augmentation"]}
        for metric in metrics_to_average:
            values = [float(r[metric]) for r in group]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_std"] = statistics.stdev(values)
        row["fp_total"] = sum(int(r["fp"]) for r in group)
        row["fn_total"] = sum(int(r["fn"]) for r in group)
        summaries.append(row)
    macro = {"category": "macro_3_categories", "seeds": 3, "augmentation": "category_specific"}
    for metric in metrics_to_average:
        vals_by_seed = [statistics.mean(float(r[metric]) for r in all_metrics if r["seed"] == seed) for seed in SEEDS]
        macro[metric + "_mean"] = statistics.mean(vals_by_seed)
        macro[metric + "_std"] = statistics.stdev(vals_by_seed)
    macro["fp_total"] = sum(int(r["fp"]) for r in all_metrics)
    macro["fn_total"] = sum(int(r["fn"]) for r in all_metrics)
    summaries.append(macro)
    write_csv(folder / "metrics_summary.csv", summaries, list(summaries[0]))

    errors = [r for r in all_predictions if r["outcome"] in ("FN", "FP")]
    errors.sort(key=lambda r: (r["outcome"], float(r["score_defect"]) if r["outcome"] == "FN" else -float(r["score_defect"]), r["category"], r["seed"]))
    write_csv(folder / "all_errors.csv", errors, list(all_predictions[0]))
    examples = []
    for outcome in ("FN", "FP"):
        candidates = [r for r in errors if r["outcome"] == outcome]
        used = set()
        for r in candidates:
            if r["path"] in used:
                continue
            used.add(r["path"])
            examples.append({"rank": len([e for e in examples if e["outcome"] == outcome]) + 1, **r})
            if len(used) == 3:
                break
    write_csv(folder / "error_examples.csv", examples, ["rank"] + list(all_predictions[0]))
    report = {
        "protocol": PROTOCOL, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_and_definitions": {
            "auroc": "Held-out image-level AUROC, full continuous defect score ranking",
            "recall_at_10pct_fpr": "Maximum empirical held-out TPR on ROC at FPR <= 0.10; not used for threshold/model tuning",
            "threshold_recall_and_confusion": "Using previously fixed per-seed validation threshold (FPR <= 0.10 on validation)",
            "std": "Sample standard deviation (ddof=1), across seeds",
        },
        "selected_models": [{"category": r["category"], "seed": r["seed"], "augmentation": r["augmentation"]} for r in all_metrics],
        "error_examples": {"FN": sum(r["outcome"] == "FN" for r in examples),
                           "FP": sum(r["outcome"] == "FP" for r in examples)},
        "limitations": ["Small held-out sets; metric values are discrete and uncertain",
                        "Validation threshold selection is particularly conservative because validation normal counts are small",
                        "No model, augmentation, optimizer, or threshold was re-selected using held-out outcomes",
                        "If fewer than 3 distinct FNs or FPs exist, report all available examples; do not invent errors"],
    }
    write_json(folder / "evaluation_report.json", report)


def execute(locked: dict, plans: list[dict], output: Path, device: torch.device, batch_size: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    lock_file = output / "locked_manifest.json"
    if lock_file.exists():
        previous = json.loads(lock_file.read_text(encoding="utf-8"))
        if previous != locked:
            raise RuntimeError("Evaluation lock differs from current selection or checkpoints. "
                               "Do not modify or reselect after looking at held-out data.")
        print("Resuming the SAME locked evaluation; completed runs will not be re-evaluated.")
    else:
        if any(output.iterdir()):
            raise RuntimeError(f"Nonempty evaluation directory without lock: {output}; inspect manually")
        write_json(lock_file, locked)
        print("Selection and checkpoint hashes are LOCKED before held-out inference.")

    # Catch incompatible model weights/preprocessing across ALL 9 runs before
    # opening even the first held-out image. Existing resumed runs have the
    # same manifest/checkpoint SHA-256 and are safe to skip.
    print("Verifying saved validation predictions for all pending checkpoints first...")
    for p in plans:
        run_dir = output / "runs" / p["run"]
        if all((run_dir / name).is_file() for name in ("metrics.json", "predictions.csv", "roc.csv")):
            continue
        run_predictions(p, device, batch_size, validation_only=True)
    complete_metrics, complete_predictions, complete_roc = [], [], []
    for idx, plan in enumerate(plans, 1):
        run_output = output / "runs" / plan["run"]
        metrics_file = run_output / "metrics.json"
        pred_file = run_output / "predictions.csv"
        roc_file = run_output / "roc.csv"
        if all(p.is_file() for p in (metrics_file, pred_file, roc_file)):
            print(f"[{idx}/9] SKIP evaluated {plan['run']}", flush=True)
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            predicted = read_csv(pred_file)
            curve = read_csv(roc_file)
        else:
            print(f"[{idx}/9] EVALUATING {plan['run']} on held-out ({len(plan['heldout'])} images)", flush=True)
            predicted_raw = run_predictions(plan, device, batch_size)
            metrics, predicted, curve = compute_metrics(plan, predicted_raw)
            write_csv(pred_file, predicted, list(predicted[0]))
            write_csv(roc_file, curve, list(curve[0]))
            write_json(metrics_file, metrics)
            print(f"  AUROC={metrics['auroc']:.4f}, Recall@10%FPR={metrics['recall_at_10pct_fpr']:.4f},"
                  f" TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}", flush=True)
        complete_metrics.append(metrics)
        complete_predictions.extend(predicted)
        complete_roc.extend(curve)
    make_summary(complete_metrics, complete_predictions, complete_roc, output)
    print("\nFINAL HELD-OUT EVALUATION COMPLETE: 9 selected checkpoints evaluated once.", flush=True)
    print(f"Summary: {output / 'metrics_summary.csv'}", flush=True)
    print("Do not reselect models or thresholds based on these results.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    flags = ap.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check", action="store_true", help="Safe preflight, NO held-out pixels opened")
    flags.add_argument("--run", action="store_true", help="Lock and evaluate 9 selected checkpoints")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--allow-cpu", action="store_true", help="Allow CPU for inference if CUDA unavailable")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    locked, plans = preflight()
    print("FROZEN PLAN (validation only):")
    for p in plans:
        th = p["threshold_info"]
        print(f"  {p['category']:10s} seed {p['seed']} | {p['augmentation']:14s} "
              f"| val threshold={th['threshold']:.8f} "
              f"| val FPR={th['validation_fpr']:.3f} | heldout N={len(p['heldout'])}")
    print("All 9 local best.pt files and split/validation selection records verified.")
    if args.check:
        print("CHECK PASSED. Held-out image pixels were NOT opened.")
        return
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Evaluation device:", torch.cuda.get_device_name(0))
    elif args.allow_cpu:
        device = torch.device("cpu")
        print("Evaluation device: CPU")
    else:
        raise RuntimeError("CUDA unavailable. Use --allow-cpu for inference if needed; no training occurs.")
    execute(locked, plans, RESULTS / "heldout_evaluation", device, args.batch_size)


if __name__ == "__main__":
    main()
