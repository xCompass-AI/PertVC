# DRF Calculation

Python utilities for constructing positive and negative baselines, evaluating their metrics, and calculating DRF. This package contains no notebooks or plotting scripts.

## Files

| File | Purpose |
| --- | --- |
| `positive_negative_model.py` | Construct positive and negative baseline datasets |
| `calculate_metrics.py` | Evaluate cell-eval and custom metrics for each baseline |
| `calculate_drf.py` | Calculate DRF from the average baseline metrics |
| `run_local_pipeline.py` | Run all three steps for multiple datasets without plotting |
| `requirements-local.txt` | Python dependencies |

## Installation

Use Python 3.11. Run all commands below from this package directory with the intended Python environment activated:

```sh
python -m pip install -r requirements-local.txt
```

Installing cell-eval requires Git and an internet connection. Dependencies are not version-pinned; use the original experiment environment when strict reproducibility is required.

All example paths are relative to the current working directory. Replace the example filenames and directories with your own. Input data are not included.

## Input Requirements

- An AnnData expression file readable by Scanpy, with a nonempty expression matrix in `adata.X`.
- Perturbation labels in `adata.obs['target_gene']`, without missing values.
- Control cells labeled `non-targeting`.
- For the full metric evaluation, at least two non-control perturbation groups with at least two cells each, and enough control cells for differential expression analysis.

The perturbation column and control label are fixed in the baseline builder. Control cells are excluded from perturbation mean estimation and appended unchanged to every prediction and reference dataset.

## Positive and Negative Baselines

### Positive: Technical Duplicate

For each non-control perturbation, shuffle its cells using a random seed of 42 by default and divide them into two equally sized, nonoverlapping subsets. One subset is used as the prediction and the other as the reference. Both contain experimental cells from the same perturbation; this is a technical-replicate baseline, not a trained prediction model.

For an odd cell count, discard the final cell after shuffling. Skip perturbations with fewer than two cells. Save the outputs under `tech_duplicate/`.

### Negative: Global Mean

Calculate the mean expression of each gene using only the prediction subsets across all retained perturbations:

```text
mean_expression[g] = sum(X_prediction[:, g]) / n_prediction_cells
```

This is a cell-weighted global mean, not an equally weighted average of perturbation means or the control-group mean. Every perturbation receives the same predicted expression vector, so the baseline contains no perturbation-specific response. Its reference cells are identical to the positive baseline's reference cells. The held-out reference subsets do not contribute to the mean.

To reduce storage, each perturbation is represented by two identical mean-expression cells. This preserves the mean vector but does not guarantee equivalence to full replication for metrics that depend on cell counts or distributions. Save the outputs under `mean/`.

## DRF Definition

```text
DRF = (positive_score - negative_score) / (ideal_score - negative_score)
```

- Positive scores come from `tech_duplicate/average_merged_metrics.csv`.
- Negative scores come from `mean/average_merged_metrics.csv`.
- The ideal score is 0 for `mse`, `mae`, `mse_delta`, `mae_delta`, `custom_mse`, and `custom_wmse`; it is 1 for other metrics.
- Exclude `pr_auc`, `r2`, `delta_r2`, and `adj_r2`.
- Denominators with an absolute value below `1e-5` are clamped to that magnitude while preserving their sign; an exact zero uses a positive sign.
- Missing metric values are filled with 0, matching the existing calculation convention. Inspect the original metric tables before interpreting the results. Infinite values are rejected.
- Each input CSV must contain one average row, a `perturbation` column, and the same metric columns in both files.

## Expression Normalization

Choose the normalization mode explicitly when possible:

| Option | Behavior |
| --- | --- |
| `--normalization counts` | Apply `normalize_total(target_sum=1e4)` followed by `log1p` |
| `--normalization log1p` | Use already normalized, log-transformed expression without further conversion |
| `--normalization auto` | Apply normalization and `log1p` only when `X.max() >= 15`; this is the default |

The automatic threshold is a heuristic and cannot reliably identify every expression scale.

## Full Pipeline

Place input files directly in `./data/aligned_data/`, then run:

```sh
python run_local_pipeline.py --data_dir ./data/aligned_data --output_root ./results/drf --normalization log1p --threads 8
```

The pipeline scans only the top level for `.h5` and `.h5ad` files. It maps the dataset name `competition_train` to `h1` and skips `GSE133344_processed.h5`.

Outputs are organized as follows:

```text
results/drf/
  <dataset>/
    mean/
      adata_pred.h5ad
      adata_real.h5ad
      merged_metrics.csv
      average_merged_metrics.csv
    tech_duplicate/
      adata_pred.h5ad
      adata_real.h5ad
      merged_metrics.csv
      average_merged_metrics.csv
    DRF.csv
  DRF_summary.csv
```

The baseline builder refuses to overwrite existing baseline files. Use a new output directory, or add `--skip_baselines` after confirming that the existing data match your intended configuration. To recalculate DRF from existing average metrics, use both `--skip_baselines --skip_metrics`. Input filenames are still required to identify datasets in this mode.

## Individual Steps

### 1. Construct Baselines

```sh
python positive_negative_model.py --data_path ./data/dataset.h5ad --output_dir ./results/baselines --normalization log1p --seed 42
```

### 2. Evaluate Baseline Metrics

```sh
python calculate_metrics.py --root_dir ./results/baselines --output_root ./results/baselines --num_threads 8
```

The baseline root should contain only the `mean/` and `tech_duplicate/` data subdirectories. The metric implementation matches the separate [metrics calculation package](../metrics_calculator_package/README.md).

### 3. Calculate DRF

```sh
python calculate_drf.py --positive_metrics ./results/baselines/tech_duplicate/average_merged_metrics.csv --negative_metrics ./results/baselines/mean/average_merged_metrics.csv --output ./results/baselines/DRF.csv
```
