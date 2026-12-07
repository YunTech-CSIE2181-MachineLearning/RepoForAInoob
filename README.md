# Industrial Defect Classification on MVTec AD

CISE2181 Machine Learning · Fall 2026 · Track A · Team AInoob

Supervised binary defect classification using ResNet-18 on carpet, bottle and transistor. The project includes 84 training runs: 27 transfer-learning comparisons, 12 hyperparameter trials and 45 augmentation comparisons (including no augmentation).

## Setup

Install uv and place MVTec AD under `data/mvtec_ad/`. A CUDA GPU is required for training. Images and checkpoints are excluded from Git.

```powershell
uv sync
uv run python scripts/prepare_splits.py
```

Fixed split seed: 42. Training seeds: 0, 1, 2. The official test subset is stratified by defect type into training, validation and held-out subsets.

## Reproduce experiments

```powershell
uv run python scripts/train_baseline.py --mode all --seed 0
uv run python scripts/train_baseline.py --mode all --seed 1
uv run python scripts/train_baseline.py --mode all --seed 2
uv run python scripts/verify_results.py
uv run python scripts/train_midterm.py --phase all
uv run python scripts/verify_midterm.py
uv run python scripts/summarize_midterm.py
uv run python scripts/evaluate_midterm.py --check
uv run python scripts/evaluate_midterm.py --run
```

Do not change frozen validation selections after inspecting held-out results. The evaluation requires locally trained checkpoints. See `outputs_topic10/` and `outputs_midterm/` for logged settings and results. The original course notebook is in `notebooks/`; see `docs/TOPIC10_CODE_MAP.md` for implementation mapping.

## Protocol

224px input, 256px cache, batch size 16, up to 30 epochs, patience 6, cosine scheduling, class-weighted training cross-entropy and unweighted validation loss. Checkpoints are selected by validation loss. The tuning grid compares SGD (momentum 0.9) and AdamW, learning rates 1e-3/1e-4/1e-5 and weight decay 0/0.05. Selected configuration: AdamW, 1e-4, weight decay 0.

## Final held-out results

Mean ± sample standard deviation over three seeds.

| Category | Selected augmentation | AUROC | Recall@10% FPR |
|---|---|---|---|
| Carpet | Gaussian blur | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Bottle | Color jitter | 0.9990 ± 0.0018 | 1.0000 ± 0.0000 |
| Transistor | None | 0.8756 ± 0.0385 | 0.7167 ± 0.0289 |
| Macro | Category-specific | 0.9582 ± 0.0134 | 0.9056 ± 0.0096 |

The empirical ROC recall metric is distinct from recall at the validation-selected threshold. At that threshold, macro recall is 0.9278 ± 0.0192 and macro FPR is 0.2746 ± 0.0816. Small validation sets limit threshold reliability.

Results: `outputs_midterm/heldout_evaluation/metrics_summary.csv`.

## Augmentation label-risk audit

```powershell
uv run python scripts/find_label_corruption.py
```

This optional CPU audit examines training images only and writes candidate panels and CSV metadata under `data/label_corruption_audit/`. Scores are heuristics, not confirmed label changes. No model is retrained or selected using the audit.

## Attribution

MVTec AD: Bergmann et al., CVPR 2019 and IJCV 2021 (CC BY-NC-SA 4.0). ResNet: He et al., CVPR 2016. AdamW: Loshchilov and Hutter, ICLR 2019. Training methods adapt the course Topic 10 notebook. AI assistance was used in project scripts and documentation. Original images and model weights are not committed.
