# Track A — finish training before building the notebook

This extension is designed for `RepoForAInoob_cache`. Copy the three Python files
from the ZIP into the existing repository's `scripts/` directory. Do not replace
`train_baseline.py`, `prepare_splits.py`, or the existing 27 experiment folders.

## Experiment plan (course PDF, pages 10–13)

Existing: **27 Topic 10 runs** (3 categories × scratch/frozen/finetune × 3 seeds)
under `outputs_topic10/`. These remain a separate reference experiment.

New, under `outputs_midterm/`:

| Stage | Runs | Fixed vs changed |
| --- | ---: | --- |
| `search` | 12 | ResNet-18 full fine-tuning; `carpet`, seed 0; SGD(momentum 0.9)/AdamW × LR 1e-3/1e-4/1e-5 × WD 0/0.05 |
| `final` | 9 | Selected hyperparameters held constant; 3 categories × seeds 0/1/2, **no augmentation** |
| `augment` | 36 | Selected hyperparameters held constant; 4 single augmentations × 3 categories × 3 seeds |

Total: **57 new training runs** (one search run and one final run repeat the
same configuration on the selection category/seed; kept separate for a simple
full comparison matrix). All selections use validation only.

### Why the configuration is chosen in two stages

Each training run uses the **minimum validation loss** checkpoint, matching the
Topic 10 notebook's early stopping. Then among all 12 runs, the hyperparameter
combination with the **highest validation AUROC at its saved checkpoint** is
chosen, as required by the project PDF. Exact ties use the lower validation
loss, followed by a deterministic configuration order.

Small validation sets make AUROC noisy. No held-out data is consulted.

### Augmentation definitions

All applied to **training images only**; validation images are untouched.
Each experiment introduces **exactly one** operation:

- `horizontal_flip`: RandomHorizontalFlip(p=0.5)
- `rotation`: RandomRotation(±15°)
- `color_jitter`: brightness/contrast ±20%; saturation ±15%
- `gaussian_blur`: kernel 5, sigma 0.1–1.2

These are investigative choices, not claims that augmentations preserve
labels. The report must include an actual *label corruption* image, e.g. a
transistor rotated into an invalid orientation or a subtle defect obscured by
blur. This evidence will be prepared during notebook visualization; it is not
created automatically by the training script.

### Training settings shared with Topic 10

- Same *existing* 50/50 held-out split and 20% development validation split,
  saved as `outputs_topic10/splits/{category}_split_seed42.csv`.
- ResNet-18 pretrained on ImageNet, full fine-tuning for new experiments.
- 224×224 normalized ImageNet inputs; 256×256 bilinear image cache.
- Batch size 16, up to 30 epochs, early stopping patience 6 on unweighted val CE.
- Weighted training CE, cosine LR schedule; independent fixed loader generators.
- All hyperparameters and all three training seeds are logged separately.

Unlike the earlier 27 Topic 10 runs, the new `final` and `augment` experiments
use the **same globally selected optimizer, LR, and weight decay**. This
supports a cleaner one-factor-at-a-time augmentation comparison.

## Commands (PowerShell from the repository root)

```powershell
# Check dependencies and split CSVs; do not recreate the 27 existing results.
uv sync --locked
uv run python scripts/prepare_splits.py

# Preview the full 57-run plan; no GPU or dataset accessed:
uv run python scripts/train_midterm.py --phase all --dry-run

# Recommended: explicitly run each stage (auto-resumable):
uv run python scripts/train_midterm.py --phase search
uv run python scripts/train_midterm.py --phase final
uv run python scripts/train_midterm.py --phase augment

# Review results and validate the complete training matrix:
uv run python scripts/train_midterm.py --phase status
uv run python scripts/verify_midterm.py
uv run python scripts/summarize_midterm.py
```

Alternatively, one command executes all stages in order:

```powershell
uv run python scripts/train_midterm.py --phase all
```

**Do not run the three stages in parallel.** `final` depends on the frozen
`selected_config.json` generated after all 12 search runs. `augment` depends
on the same selection. Re-running the same command skips already-completed
runs with saved `best.pt` and resumes interrupted runs from `last.pt`.

### Short training-function test

If you want to verify the new script on the actual MVTec dataset *before*
launching the study, use an isolated output directory:

```powershell
uv run python scripts/train_midterm.py --phase search --epochs 1 --max-runs 1 --output-dir "$env:TEMP\RepoForAInoob_midterm_smoke"
```

This is **not** part of the 57-run experiment and creates one short test run.
Delete the temporary smoke-test directory afterwards if desired. Do not run
`--phase all` with `--epochs 1` for the report.

### Outputs for the forthcoming notebook

```
outputs_midterm/
  search_summary.csv       # Sorted 12 hyperparameter results
  selected_config.json     # Frozen optimal parameters; no test leakage
  runs_summary.csv         # Combined result index, 57 rows
  augmentation_comparison.csv  # Mean ± sample std for each class and augmentation
  augmentation_seed_results.csv # Seed-wise comparison
  augmentation_overall.csv     # Macro mean over 3 categories
  selected_augmentations.json # Frozen per-category augmentation choices
  search/<category>_<optimizer>_lr..._wd..._seed0/
  final/<category>_none_seed{0,1,2}/
  augment/<category>_<augmentation>_seed{0,1,2}/
    history.csv             # Per-epoch train/val loss and validation AUROC
    status.json             # Protocol, split hash, parameters, seed, code hash
    val_predictions.csv     # Path, label, probability for validation images
    best.pt                 # Best checkpoint (local, ignored by Git)
```

**Keep `best.pt` files locally** for the later one-time held-out evaluation;
GitHub only contains text results because `.gitignore` excludes `*.pt`.
Completed models delete their large `last.pt` automatically to save space.
Do not discard the selected model checkpoints before final evaluation.

### Critical limitation: training is not final evaluation

The course requires a final held-out **image-level AUROC, Recall@10% FPR,
and confusion matrix at a validation-chosen threshold**, each with mean ± std
across 3 seeds, followed by 3 FN and 3 FP explanations. This training package
**never reads held-out images**, and therefore cannot yet satisfy those final
metrics. Select the augmentation/final pipeline using validation data, freeze
it, then conduct held-out evaluation once in the next step. Never choose an
augmentation based on its held-out results.

### Reproducibility

The source-file SHA-256 and split CSV SHA-256 are part of the configuration
signature. Changing source code or split files after training has begun will
cause the script to *refuse* silently mixing incompatible results. Keep the
script unchanged until all phases finish. If you need to change any training
settings, use a **new** `--output-dir`; never overwrite the stored experiments.
