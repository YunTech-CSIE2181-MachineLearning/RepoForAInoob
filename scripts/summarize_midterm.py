"""Summarize the 45 tuned full-fine-tuning runs and freeze validation-only augmentation choices.

Run only after: uv run python scripts/verify_midterm.py
    uv run python scripts/summarize_midterm.py

No held-out data is accessed. Selections are per category, from the mean of
three seed validation AUROCs (ties by mean validation loss, then no augmentation).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs_midterm"
CATEGORIES = ("carpet", "bottle", "transistor")
AUGMENTATIONS = ("none", "horizontal_flip", "rotation", "color_jitter", "gaussian_blur")
SEEDS = (0, 1, 2)


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    selected = OUTPUT / "selected_config.json"
    if not selected.is_file():
        raise RuntimeError("Run the 12-run hyperparameter search first")
    hyper = json.loads(selected.read_text(encoding="utf-8"))["configuration"]
    rows = []
    seedrows = []
    for category in CATEGORIES:
        for augmentation in AUGMENTATIONS:
            stats = []
            for seed in SEEDS:
                stage = "final" if augmentation == "none" else "augment"
                directory = OUTPUT / stage / f"{category}_{augmentation}_seed{seed}"
                status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
                spec = status["spec"]
                if status["status"] != "complete" or any(
                    spec[k] != v for k, v in {
                        "category": category, "augmentation": augmentation, "seed": seed,
                        "optimizer": hyper["optimizer"], "learning_rate": hyper["learning_rate"],
                        "weight_decay": hyper["weight_decay"],
                    }.items()
                ):
                    raise RuntimeError(f"Incomplete or mismatched run: {directory}")
                stats.append(status)
                seedrows.append({"category": category, "augmentation": augmentation, "seed": seed,
                                 "val_auroc": status["best_val_auroc"],
                                 "val_loss": status["best_val_loss"],
                                 "best_epoch": status["best_epoch"]})
            aucs = [s["best_val_auroc"] for s in stats]
            losses = [s["best_val_loss"] for s in stats]
            rows.append({"category": category, "augmentation": augmentation,
                         "mean_val_auroc": mean(aucs), "std_val_auroc": stdev(aucs),
                         "mean_val_loss": mean(losses), "std_val_loss": stdev(losses)})
    write_csv(OUTPUT / "augmentation_comparison.csv", list(rows[0]), rows)
    write_csv(OUTPUT / "augmentation_seed_results.csv", list(seedrows[0]), seedrows)
    macro = []
    for aug in AUGMENTATIONS:
        candidates = [r for r in rows if r["augmentation"] == aug]
        macro.append({"augmentation": aug, "macro_mean_val_auroc": mean(r["mean_val_auroc"] for r in candidates),
                      "macro_mean_val_loss": mean(r["mean_val_loss"] for r in candidates)})
    write_csv(OUTPUT / "augmentation_overall.csv", list(macro[0]), macro)

    by_category = {}
    for category in CATEGORIES:
        candidates = [r for r in rows if r["category"] == category]
        candidates.sort(key=lambda r: (-r["mean_val_auroc"], r["mean_val_loss"],
                                       r["augmentation"] != "none", r["augmentation"]))
        by_category[category] = candidates[0]["augmentation"]
    selection = {
        "method": "per-category validation AUROC mean over 3 seeds, tie by mean val loss and no augmentation",
        "heldout_used": False,
        "hyperparameters": hyper,
        "selected_augmentation_by_category": by_category,
    }
    outfile = OUTPUT / "selected_augmentations.json"
    if outfile.is_file():
        if json.loads(outfile.read_text(encoding="utf-8")) != selection:
            raise RuntimeError("Frozen augmentation selection has changed; do not overwrite it after evaluation.")
    else:
        outfile.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("15 category/augmentation comparisons and 5 macro rows written")
    for cat, aug in by_category.items():
        print(f"  {cat}: {aug}")
    print("Frozen validation-only choices:", outfile)
    print("Do NOT adjust these based on held-out evaluation results.")


if __name__ == "__main__":
    main()
