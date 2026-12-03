# Track A — locked final held-out evaluation

## What is already frozen

All choices in this evaluation are taken **only from validation**:

- `outputs_midterm/selected_config.json`: AdamW, learning rate `1e-4`, weight decay `0`.
- `outputs_midterm/selected_augmentations.json`:
  - `carpet`: `gaussian_blur`
  - `bottle`: `color_jitter`
  - `transistor`: `none`
- For each category, use its three **existing `best.pt` checkpoints**, one per seed 0/1/2. No retraining and no selecting the best seed.

This is the final Track A evaluation mandated by the course. Do not tune on held-out images or change models after seeing their results.

## Add to the repository

Copy `scripts/evaluate_midterm.py` into the repository's existing `scripts/` folder. Do not replace or edit `train_midterm.py`. Checkpoints stay local and are intentionally not stored on GitHub because `*.pt` is ignored.

## Commands (Windows PowerShell, repository root)

```powershell
uv run python scripts/verify_midterm.py
uv run python scripts/summarize_midterm.py

# No held-out images are opened. Checks the 9 local checkpoints and fixed selection.
uv run python scripts/evaluate_midterm.py --check

# Run ONCE after the preflight passes. Does NOT train.
uv run python scripts/evaluate_midterm.py --run
```

If the nine saved models exist and you have no CUDA GPU for inference, you can use `--run --allow-cpu`; this is *inference*, not training. For a new computer, restoring the exact local trained `best.pt` files is required. They are *not* available from a GitHub clone. **Do not rerun the 57 experiments just to make the report** if the checkpoints still exist on your original PC.

## Why validation thresholds are unusual on this dataset

The course requires **Recall@10% FPR** and a **confusion matrix using a validation-chosen threshold**. We report these separately and explicitly:

1. `recall_at_10pct_fpr`: highest ROC recall (TPR) available on the held-out set with a false-positive rate at or below 10%. It is a *single evaluation statistic* from the test ROC curve, not a deployment threshold or a model-selection criterion.
2. `validation_threshold`: chosen **before held-out inference** as the most permissive score threshold satisfying <=10% *empirical* validation false-positive rate; applied unchanged to held-out images for the confusion matrix and thresholded Recall/FPR.

The validation sets have very few normal images (`carpet`: 3; `bottle`: 2; `transistor`: 6). At 10% FPR none can afford even one false positive, so the selected threshold is strictly greater than the highest validation normal score. This may be conservative and must be explained in the report. The held-out ROC TPR@10%FPR and the thresholded confusion matrix **will generally describe different operating points**.

## Files generated

```
outputs_midterm/heldout_evaluation/
  locked_manifest.json        # Frozen source selection, checkpoint hashes, 9 validation thresholds
  metrics_per_seed.csv        # 9 rows: AUROC, Recall@10%FPR, TN/FP/FN/TP, thresholded metrics
  metrics_summary.csv         # Mean ± sample std per category across 3 seeds and macro mean
  predictions.csv             # All held-out predictions for image inspection / plotting
  roc_curves.csv              # Held-out ROC points for the notebook
  all_errors.csv              # Every FP and FN across all runs
  error_examples.csv          # Up to 3 distinct image paths for FN, up to 3 for FP
  evaluation_report.json      # Metric definitions and analysis limitations
  runs/<run_name>/metrics.json
  runs/<run_name>/predictions.csv
  runs/<run_name>/roc.csv
```

The program locks the selected input JSON hashes, checkpoint hashes, split CSV hashes, and thresholds in a manifest **before** opening held-out image files. If interrupted, rerunning `--run` resumes the *same locked evaluation*, skipping already completed run files. It refuses to proceed if the selected configuration, checkpoints or split CSV have changed. The program first recomputes and checks the saved validation scores for each model, to catch incompatible checkpoints or preprocessing.

## Required reporting and limits

The report should give, per category and averaged across 3 seeds:

- Image-level held-out AUROC, and held-out Recall@10% FPR;
- Confusion matrix and recall / false-alarm rate at the *preselected validation threshold*;
- At least 3 false negatives and 3 false positives, **if available**, with real image explanations. If fewer distinct errors occur, disclose this honestly; never invent cases.
- The 12-run hyperparameter table, four separate augmentation comparisons, and at least one **visually demonstrated** label-corrupting transform (with the actual input image and mask). Corruption is not automatically proven by classification scores.

Never select a better model by inspecting held-out AUROC. The notebooks and plots should visualize these locked outcomes without changing the experiment.
