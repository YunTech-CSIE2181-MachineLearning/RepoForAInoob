"""Validate the Track A 57-run training matrix and CSV evidence (no GPU needed).

  uv run python scripts/verify_midterm.py

This verifier does NOT access held-out images or make any model-selection changes.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs_midterm"
CATEGORIES = ("carpet", "bottle", "transistor")
SEEDS = (0, 1, 2)
AUGS = ("horizontal_flip", "rotation", "color_jitter", "gaussian_blur")


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_run(directory: Path, expected: dict, errors: list[str]) -> None:
    sf, hf, pf, bf = (directory / name for name in
                      ("status.json", "history.csv", "val_predictions.csv", "best.pt"))
    if not directory.is_dir():
        errors.append(f"Missing run: {directory}")
        return
    for path in (sf, hf, pf, bf):
        if not path.is_file():
            errors.append(f"Missing {path}")
            return
    try:
        status = json.loads(sf.read_text(encoding="utf-8"))
        spec = status["spec"]
        if status["status"] != "complete":
            errors.append(f"Incomplete: {directory}")
        for k, v in expected.items():
            if spec[k] != v:
                errors.append(f"{directory.name}: {k}={spec[k]} != {v}")
        history = read_csv(hf)
        rows = read_csv(pf)
        if len(history) != status["epochs_run"]:
            errors.append(f"{directory.name}: mismatched epoch count")
        if len(rows) != status["val_count"]:
            errors.append(f"{directory.name}: mismatched validation prediction count")
        best = next((x for x in history if int(x["epoch"]) == status["best_epoch"]), None)
        if best is None:
            errors.append(f"{directory.name}: best epoch missing from history")
        else:
            if not math.isclose(float(best["val_loss"]), status["best_val_loss"], abs_tol=1e-7):
                errors.append(f"{directory.name}: checkpoint val loss mismatch")
            if not math.isclose(float(best["val_auroc"]), status["best_val_auroc"], abs_tol=1e-7):
                errors.append(f"{directory.name}: checkpoint AUROC mismatch")
        labels = [int(x["label"]) for x in rows]
        scores = [float(x["score_defect"]) for x in rows]
        if set(labels) != {0, 1}:
            errors.append(f"{directory.name}: validation needs both classes")
        elif not math.isclose(float(roc_auc_score(labels, scores)), status["best_val_auroc"], abs_tol=1e-7):
            errors.append(f"{directory.name}: val_predictions AUROC does not match best.pt metadata")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        errors.append(f"{directory.name}: {exc}")


def main():
    errors = []
    selected = OUT / "selected_config.json"
    if not selected.is_file():
        raise SystemExit("FAIL: missing outputs_midterm/selected_config.json. Finish search first.")
    selection = json.loads(selected.read_text(encoding="utf-8"))
    cfg = selection["configuration"]
    cat = selection["selection_category"]
    epochs = selection["search_settings"]["max_epochs"]
    batch = selection["search_settings"]["batch_size"]
    total = 0

    search_expected = set()
    for opt in ("sgd", "adamw"):
        for lr in (1e-3, 1e-4, 1e-5):
            for wd in (0.0, 0.05):
                lr_tag = {1e-3: "1e-3", 1e-4: "1e-4", 1e-5: "1e-5"}[lr]
                wd_tag = "0" if wd == 0 else "0p05"
                name = f"{cat}_{opt}_lr{lr_tag}_wd{wd_tag}_seed0"
                search_expected.add(name)
                validate_run(OUT / "search" / name, {
                    "category": cat, "seed": 0, "augmentation": "none",
                    "optimizer": opt, "learning_rate": lr, "weight_decay": wd,
                    "max_epochs": epochs, "batch_size": batch,
                }, errors)
                total += 1

    for stage, aug_list in (("final", ("none",)), ("augment", AUGS)):
        expected = set()
        for aug in aug_list:
            for cat2 in CATEGORIES:
                for seed in SEEDS:
                    name = f"{cat2}_{aug}_seed{seed}"
                    expected.add(name)
                    validate_run(OUT / stage / name, {
                        "category": cat2, "seed": seed, "augmentation": aug,
                        "optimizer": cfg["optimizer"],
                        "learning_rate": cfg["learning_rate"],
                        "weight_decay": cfg["weight_decay"],
                        "max_epochs": epochs, "batch_size": batch,
                    }, errors)
                    total += 1
        actual = {p.name for p in (OUT / stage).iterdir() if p.is_dir()} if (OUT / stage).is_dir() else set()
        if actual - expected:
            errors.append(f"Unexpected folders in {stage}: {', '.join(sorted(actual - expected))}")
    actual_search = {p.name for p in (OUT / "search").iterdir() if p.is_dir()} if (OUT / "search").is_dir() else set()
    if actual_search - search_expected:
        errors.append(f"Unexpected search folders: {', '.join(sorted(actual_search - search_expected))}")
    if total != 57:
        errors.append(f"Expected 57 runs, checked {total}")

    if errors:
        for e in errors[:100]:
            print("ERROR:", e)
        raise SystemExit(f"FAIL: {len(errors)} issues in midterm training results")
    print("PASS: 57/57 midterm runs complete: 12 search + 9 no augmentation + 36 augmentation")
    print("PASS: validation probabilities and checkpoint metrics agree")
    print("Held-out dataset was not accessed by this verification")


if __name__ == "__main__":
    main()
