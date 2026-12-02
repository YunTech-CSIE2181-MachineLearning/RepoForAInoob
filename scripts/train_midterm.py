"""Track A midterm: reproducible ResNet-18 hyperparameter and augmentation runs.

Based on the course's Topic 10 notebook (sections 1, 3-7, 9, 12).
Run from the repository root:
    uv run python scripts/train_midterm.py --phase all

This program NEVER reads held-out image pixels, performs held-out inference,
or changes outputs_topic10/. Use a separate final-evaluation program only AFTER
all model/augmentation choices have been frozen using validation results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ("carpet", "bottle", "transistor")
SEEDS = (0, 1, 2)
AUGMENTATIONS = ("none", "horizontal_flip", "rotation", "color_jitter", "gaussian_blur")
SPLIT_SEED = 42
IMAGE_SIZE = 224
CACHE_SIZE = 256
PATIENCE = 6
PROTOCOL = "track-a-midterm-finetune-v1"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "val_auroc", "seconds"]
SEARCH = tuple(itertools.product(("sgd", "adamw"), (1e-3, 1e-4, 1e-5), (0.0, 0.05)))


@dataclass(frozen=True)
class Config:
    optimizer: str
    learning_rate: float
    weight_decay: float

    def tag(self) -> str:
        # Stable, readable and filesystem-safe, even on Windows.
        lr = {1e-3: "1e-3", 1e-4: "1e-4", 1e-5: "1e-5"}[self.learning_rate]
        wd = "0" if self.weight_decay == 0 else "0p05"
        return f"{self.optimizer}_lr{lr}_wd{wd}"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Topic 10 §3 — locked two-stage split. Image files are ONLY opened in train/val.
def read_split(category: str) -> tuple[dict[str, list[dict]], str]:
    path = ROOT / "outputs_topic10" / "splits" / f"{category}_split_seed42.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixed split CSV: {path}. Run scripts/prepare_splits.py first.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(set(r["path"] for r in rows)) != len(rows):
        raise ValueError(f"Split missing rows or duplicate paths: {path}")
    if set(r["split"] for r in rows) != {"train", "val", "heldout"}:
        raise ValueError(f"Expected train/val/heldout labels in {path}")
    groups = {name: [r for r in rows if r["split"] == name] for name in ("train", "val")}
    for name, subset in groups.items():
        if set(int(r["label"]) for r in subset) != {0, 1}:
            raise ValueError(f"{category} {name} needs normal and defect examples")
        for r in subset:
            img = (ROOT / r["path"]).resolve()
            data_root = (ROOT / "data" / "mvtec_ad").resolve()
            if not img.is_relative_to(data_root):
                raise ValueError(f"Unexpected image path outside data/mvtec_ad: {r['path']}")
            if not img.is_file():
                raise FileNotFoundError(img)
    return groups, sha256_file(path)


# Topic 10 §4 — RGB, bilinear 256-pixel cache, 224-pixel normalized tensors.
_CACHE: dict[str, Image.Image] = {}


def cached_image(path: str) -> Image.Image:
    if path not in _CACHE:
        with Image.open(ROOT / path) as im:
            _CACHE[path] = im.convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.Resampling.BILINEAR)
    return _CACHE[path]


def make_transform(name: str, training: bool) -> T.Compose:
    transforms: list[Any] = [T.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        # Topic 10 §9 / project step 4: exactly ONE augmentation per experiment.
        if name == "horizontal_flip":
            transforms.append(T.RandomHorizontalFlip(p=0.5))
        elif name == "rotation":
            transforms.append(T.RandomRotation(degrees=15))
        elif name == "color_jitter":
            transforms.append(T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15))
        elif name == "gaussian_blur":
            transforms.append(T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2)))
        elif name != "none":
            raise ValueError(name)
    transforms.extend((T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)))
    return T.Compose(transforms)


class DefectDataset(Dataset):
    def __init__(self, rows: list[dict], transform: T.Compose):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        return self.transform(cached_image(row["path"])), int(row["label"]), index


def make_loaders(groups: dict, augmentation: str, batch_size: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(DefectDataset(groups["train"], make_transform(augmentation, True)),
                          batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_dl = DataLoader(DefectDataset(groups["val"], make_transform("none", False)),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    # Cache ONLY development images, never held-out.
    for row in groups["train"] + groups["val"]:
        cached_image(row["path"])
    return train_dl, val_dl, g


def select_device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        print("WARNING: CPU execution allowed for smoke testing only.", flush=True)
        return torch.device("cpu")
    raise RuntimeError("CUDA is unavailable. Use environment_check first. --allow-cpu is for tests only.")


def experiment_signature(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_spec(category: str, seed: int, augmentation: str, cfg: Config,
             epochs: int, batch_size: int, split_sha: str) -> dict:
    return {
        "protocol": PROTOCOL, "code_sha256": sha256_file(Path(__file__)),
        "category": category, "seed": seed,
        "strategy": "ImageNet ResNet-18 full fine-tuning", "augmentation": augmentation,
        "optimizer": cfg.optimizer, "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay, "momentum": 0.9 if cfg.optimizer == "sgd" else None,
        "scheduler": "CosineAnnealingLR", "train_loss": "class_weighted_cross_entropy",
        "val_loss": "unweighted_cross_entropy", "best_epoch_selection": "min_validation_loss",
        "max_epochs": epochs, "early_stopping_patience": PATIENCE, "batch_size": batch_size,
        "split_seed": SPLIT_SEED, "split_csv_sha256": split_sha,
        "input_size": IMAGE_SIZE, "cache_size": CACHE_SIZE,
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "normalize_mean": IMAGENET_MEAN, "normalize_std": IMAGENET_STD,
    }


def create_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def make_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.learning_rate,
                               momentum=0.9, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def predict(model: nn.Module, loader: DataLoader, device: torch.device, rows: list[dict]):
    model.eval()
    val_loss_sum = 0.0
    predictions = []
    with torch.no_grad():
        for x, y, indices in loader:
            logits = model(x.to(device))
            val_loss_sum += float(F.cross_entropy(logits, y.to(device), reduction="sum").item())
            scores = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            for i, label, score in zip(indices.tolist(), y.tolist(), scores):
                predictions.append({"path": rows[i]["path"], "label": label,
                                    "score_defect": score})
    if not predictions:
        raise ValueError("Empty validation predictions")
    auc = float(roc_auc_score([r["label"] for r in predictions],
                              [r["score_defect"] for r in predictions]))
    if not math.isfinite(auc):
        raise ValueError("Validation AUROC is non-finite")
    return val_loss_sum / len(predictions), auc, predictions


def execute_run(directory: Path, category: str, seed: int, augmentation: str,
                cfg: Config, epochs: int, batch_size: int, allow_cpu: bool) -> dict:
    groups, split_sha = read_split(category)
    spec = run_spec(category, seed, augmentation, cfg, epochs, batch_size, split_sha)
    sig = experiment_signature(spec)
    directory.mkdir(parents=True, exist_ok=True)
    status_file = directory / "status.json"
    progress_file = directory / "last.pt"
    best_file = directory / "best.pt"
    history_file = directory / "history.csv"
    preds_file = directory / "val_predictions.csv"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        if status.get("signature") != sig:
            raise RuntimeError(f"Different settings in existing run {directory}; never overwrite."
                               " Use a different --output-dir for changed training settings.")
        if status.get("status") == "complete":
            if not best_file.is_file() or not preds_file.is_file():
                raise RuntimeError(f"Completed metadata but missing .pt or predictions in {directory};"
                                   " restore checkpoints or archive this run and rerun.")
            print(f"SKIP complete {directory.relative_to(ROOT) if directory.is_relative_to(ROOT) else directory}", flush=True)
            return status

    device = select_device(allow_cpu)
    seed_everything(seed)
    train_dl, val_dl, g = make_loaders(groups, augmentation, batch_size, seed)
    model = create_model().to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    counts = np.bincount([int(r["label"]) for r in groups["train"]], minlength=2)
    class_weights = torch.tensor(len(groups["train"]) / (2 * np.maximum(counts, 1)),
                                 dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    start = 1
    best_loss, best_auc, best_epoch, bad = float("inf"), None, None, 0
    history = []
    total_seconds = 0.0
    if progress_file.is_file():
        # Local checkpoints are trusted; never deserialize untrusted .pt files.
        old = torch.load(progress_file, map_location="cpu", weights_only=False)
        if old.get("signature") != sig:
            raise RuntimeError(f"Incompatible checkpoint at {progress_file}")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
        g.set_state(old["rng_loader"])
        torch.set_rng_state(old["rng_torch"].cpu())
        np.random.set_state(old["rng_numpy"])
        random.setstate(old["rng_python"])
        if device.type == "cuda" and old["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(old["rng_cuda"])
        best_loss, best_auc, best_epoch = old["best_loss"], old["best_auc"], old["best_epoch"]
        bad, history = old["bad"], old["history"]
        total_seconds = old["total_seconds"]
        start = old["epoch"] + 1
        print(f"RESUME {directory.name} epoch {start}/{epochs}", flush=True)
    elif status_file.exists():
        raise RuntimeError(f"Found {status_file} but no resumable last.pt. Restore backup or archive the run.")

    print(f"START {directory.name}: {len(groups['train'])} train, {len(groups['val'])} val;"
          f" {cfg.optimizer} lr={cfg.learning_rate} wd={cfg.weight_decay}; augment={augmentation}", flush=True)
    if start > epochs:
        raise RuntimeError(f"Checkpoint epoch exceeds max epochs: {directory}")
    for epoch in range(start, epochs + 1):
        tic = time.perf_counter()
        model.train()
        train_sum = 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.item()) * len(y)
        scheduler.step()
        val_loss, val_auc, val_predictions = predict(model, val_dl, device, groups["val"])
        delta = time.perf_counter() - tic
        total_seconds += delta
        history.append({"epoch": epoch, "train_loss": train_sum / len(train_dl.dataset),
                        "val_loss": val_loss, "val_auroc": val_auc, "seconds": round(delta, 3)})

        if math.isfinite(val_loss) and val_loss < best_loss - 1e-4:
            best_loss, best_auc, best_epoch, bad = val_loss, val_auc, epoch, 0
            # Save probabilities from precisely the SAME checkpoint as best.pt.
            atomic_csv(preds_file, ["path", "label", "score_defect"], val_predictions)
            temp_best = directory / "best.tmp.pt"
            torch.save({"model": model.state_dict(), "signature": sig, "epoch": epoch,
                        "val_loss": val_loss, "val_auroc": val_auc, "spec": spec}, temp_best)
            os.replace(temp_best, best_file)
        else:
            bad += 1
        atomic_csv(history_file, HISTORY_FIELDS, history)
        finished = bad >= PATIENCE or epoch >= epochs
        status = {
            "spec": spec, "signature": sig, "status": "complete" if finished else "running",
            "epoch": epoch, "epochs_run": epoch, "best_epoch": best_epoch,
            "best_val_loss": best_loss if math.isfinite(best_loss) else None,
            "best_val_auroc": best_auc, "bad_epochs": bad,
            "train_count": len(groups["train"]), "val_count": len(groups["val"]),
            "elapsed_seconds": round(total_seconds, 2), "git_commit": git_sha(),
            "code_sha256": sha256_file(Path(__file__)),
            "device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        }
        if best_epoch is None:
            raise RuntimeError(f"No finite validation loss in {directory}; please inspect your LR and data")
        atomic_json(status_file, status)
        if finished:
            # Keep only best.pt to reduce disk usage; completed runs skip using status.json.
            progress_file.unlink(missing_ok=True)
        else:
            progress = {
                "signature": sig, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history,
                "best_loss": best_loss, "best_auc": best_auc, "best_epoch": best_epoch,
                "bad": bad, "total_seconds": total_seconds,
                "rng_loader": g.get_state(), "rng_torch": torch.get_rng_state(),
                "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
                "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            temp_last = directory / "last.tmp.pt"
            torch.save(progress, temp_last)
            os.replace(temp_last, progress_file)
        print(f"  epoch {epoch:02d}/{epochs}: train_loss={history[-1]['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} AUROC={val_auc:.4f} "
              f"best={best_auc:.4f}@{best_epoch} bad={bad}/{PATIENCE}", flush=True)
        if finished:
            break
    print(f"DONE {directory.name}: best val AUROC={best_auc:.4f} "
          f"at min val loss epoch {best_epoch}", flush=True)
    return status


def search_dir(output_dir: Path, category: str, cfg: Config) -> Path:
    return output_dir / "search" / f"{category}_{cfg.tag()}_seed0"


def final_dir(output_dir: Path, category: str, augmentation: str, seed: int) -> Path:
    stage = "final" if augmentation == "none" else "augment"
    return output_dir / stage / f"{category}_{augmentation}_seed{seed}"


def select_best_search(output_dir: Path, category: str, epochs: int, batch_size: int) -> dict:
    """Pick highest validation AUROC (not held-out); val loss deterministic tie-break."""
    groups, split_sha = read_split(category)
    choices = []
    for opt, lr, wd in SEARCH:
        cfg = Config(opt, lr, wd)
        directory = search_dir(output_dir, category, cfg)
        path = directory / "status.json"
        if not path.is_file() or not (directory / "best.pt").is_file():
            raise RuntimeError(f"Search incomplete: {directory}. Finish all 12 runs before selection.")
        status = json.loads(path.read_text(encoding="utf-8"))
        spec = run_spec(category, 0, "none", cfg, epochs, batch_size, split_sha)
        if status.get("signature") != experiment_signature(spec) or status.get("status") != "complete":
            raise RuntimeError(f"Search result is incompatible or incomplete: {path}")
        choices.append({"cfg": asdict(cfg), "dir": directory.relative_to(output_dir).as_posix(),
                        "val_auroc": status["best_val_auroc"],
                        "val_loss": status["best_val_loss"], "best_epoch": status["best_epoch"]})
    # Tie-breaker is declared in advance: max AUROC, then min val loss,
    # then stable alphabetical optimizer/config ordering. Never use held-out.
    ranked = sorted(choices, key=lambda c: (-c["val_auroc"], c["val_loss"],
                                            c["cfg"]["optimizer"], c["cfg"]["learning_rate"],
                                            c["cfg"]["weight_decay"]))
    selected = {
        "selection_protocol": PROTOCOL, "selected_on": "validation only",
        "selection_category": category, "selection_seed": 0,
        "criterion": "max validation AUROC at min-validation-loss checkpoint; ties by val loss",
        "configuration": ranked[0]["cfg"], "winning_run": ranked[0],
        "ranked_search_runs": ranked, "search_settings": {"max_epochs": epochs, "batch_size": batch_size},
        "split_csv_sha256": split_sha,
    }
    selected_path = output_dir / "selected_config.json"
    if selected_path.is_file():
        prior = json.loads(selected_path.read_text(encoding="utf-8"))
        if prior != selected:
            raise RuntimeError(f"Selection changed after it was frozen: {selected_path}."
                               " Do not overwrite selected hyperparameters after other experiments.")
    else:
        atomic_json(selected_path, selected)
    csv_rows = [
        {"rank": i, "optimizer": v["cfg"]["optimizer"],
         "learning_rate": v["cfg"]["learning_rate"], "weight_decay": v["cfg"]["weight_decay"],
         "best_val_auroc": v["val_auroc"], "best_val_loss": v["val_loss"],
         "best_epoch": v["best_epoch"], "directory": v["dir"]}
        for i, v in enumerate(ranked, 1)
    ]
    atomic_csv(output_dir / "search_summary.csv", list(csv_rows[0].keys()), csv_rows)
    print("FROZEN BEST PARAMS:", selected["configuration"],
          f"val AUROC={ranked[0]['val_auroc']:.4f}", flush=True)
    return selected


def load_selection(output_dir: Path, category: str, epochs: int, batch_size: int) -> Config:
    path = output_dir / "selected_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; finish --phase search first")
    selected = json.loads(path.read_text(encoding="utf-8"))
    if selected["selection_category"] != category:
        raise ValueError(f"Selected on {selected['selection_category']}, not {category}")
    if selected["search_settings"] != {"max_epochs": epochs, "batch_size": batch_size}:
        raise ValueError("Chosen parameters used a different epoch/batch setting")
    return Config(**selected["configuration"])


def summary(output_dir: Path):
    rows = []
    for stage in ("search", "final", "augment"):
        base = output_dir / stage
        if not base.is_dir():
            continue
        for directory in sorted(p for p in base.iterdir() if p.is_dir()):
            sf = directory / "status.json"
            if not sf.is_file():
                continue
            state = json.loads(sf.read_text(encoding="utf-8"))
            spec = state["spec"]
            rows.append({
                "stage": stage, "run": directory.name, "status": state["status"],
                "category": spec["category"], "seed": spec["seed"],
                "augmentation": spec["augmentation"], "optimizer": spec["optimizer"],
                "learning_rate": spec["learning_rate"], "weight_decay": spec["weight_decay"],
                "best_epoch": state["best_epoch"],
                "best_val_auroc": state["best_val_auroc"],
                "best_val_loss": state["best_val_loss"], "epochs_run": state["epochs_run"],
                "elapsed_seconds": state["elapsed_seconds"],
                "git_commit": state["git_commit"], "code_sha256": state["code_sha256"],
            })
    fields = ["stage", "run", "status", "category", "seed", "augmentation",
              "optimizer", "learning_rate", "weight_decay", "best_epoch", "best_val_auroc",
              "best_val_loss", "epochs_run", "elapsed_seconds", "git_commit", "code_sha256"]
    atomic_csv(output_dir / "runs_summary.csv", fields, rows)
    counts = Counter((r["stage"], r["status"]) for r in rows)
    print("RUN SUMMARY:", dict(sorted(counts.items())))
    print(f"  {len(rows)} run records; expected after all phases: 57 (12 search + 9 final + 36 augmentation)")
    print(f"  Wrote {output_dir / 'runs_summary.csv'}")
    if rows:
        complete = {r["run"]: r for r in rows if r["status"] == "complete"}
        return len(complete)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("search", "final", "augment", "all", "status"), default="all")
    p.add_argument("--search-category", choices=CATEGORIES, default="carpet")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs_midterm")
    p.add_argument("--allow-cpu", action="store_true", help="Testing only; full experiments should use CUDA")
    p.add_argument("--dry-run", action="store_true", help="Print intended jobs without loading data/GPU")
    p.add_argument("--max-runs", type=int, default=None, help="Debugging: stop after N jobs (not an experiment result)")
    args = p.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or any(s < 0 for s in args.seeds):
        p.error("epochs, batch-size must be positive; seeds nonnegative")
    if args.max_runs is not None and args.max_runs < 1:
        p.error("--max-runs must be >= 1")
    output_dir = args.output_dir.resolve()
    jobs = 0

    def job(stage: str, category: str, seed: int, augmentation: str, cfg: Config):
        nonlocal jobs
        directory = search_dir(output_dir, category, cfg) if stage == "search" else final_dir(output_dir, category, augmentation, seed)
        jobs += 1
        if args.dry_run:
            print(f"{jobs:02d}. [{stage}] {directory.name}  "
                  f"{'<selected from search>' if cfg.optimizer == '<selected>' else cfg}")
        else:
            execute_run(directory, category, seed, augmentation, cfg,
                        args.epochs, args.batch_size, args.allow_cpu)
        if args.max_runs is not None and jobs >= args.max_runs:
            print("STOPPED at --max-runs (debug/preview, not complete).")
            if not args.dry_run:
                summary(output_dir)
            raise SystemExit(0)

    if args.phase == "status":
        summary(output_dir)
        return

    # Phase 1: one category, seed 0, 2 x 3 x 2 = 12 optimizer configurations.
    if args.phase in ("search", "all"):
        for opt, lr, wd in SEARCH:
            job("search", args.search_category, 0, "none", Config(opt, lr, wd))
        if not args.dry_run:
            select_best_search(output_dir, args.search_category, args.epochs, args.batch_size)
    if args.phase in ("final", "augment", "all"):
        if args.dry_run:
            # Placeholder for preview only; use search selection for real jobs.
            cfg = Config("<selected>", 1e-4, 0.05)
        else:
            cfg = load_selection(output_dir, args.search_category, args.epochs, args.batch_size)
        if args.phase in ("final", "all"):
            for category in args.categories:
                for seed in args.seeds:
                    job("final", category, seed, "none", cfg)
        if args.phase in ("augment", "all"):
            for augmentation in AUGMENTATIONS[1:]:
                for category in args.categories:
                    for seed in args.seeds:
                        job("augment", category, seed, augmentation, cfg)
    if not args.dry_run:
        summary(output_dir)
    print("Training stages finished. Held-out set remains untouched; do NOT tune against it.")


if __name__ == "__main__":
    main()
