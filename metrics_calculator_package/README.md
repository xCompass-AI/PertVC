# Metrics Calculation

Evaluate predicted and reference single-cell expression data using cell-eval metrics and four custom metrics:

- `custom_mse`
- `custom_wmse`: differential-expression-weighted mean squared error
- `custom_r2`
- `custom_delta_r2`

## Installation

Use Python 3.11. Run all commands below from this package directory with the intended Python environment activated:

```sh
python -m pip install -r requirements-local.txt
```

Installing cell-eval requires Git and an internet connection. Dependencies are not version-pinned; use the original experiment environment when strict reproducibility is required.

All example paths are relative to the current working directory. Replace the example filenames and directories with your own. Input data are not included.

## Input Requirements

- Two `.h5ad` files containing predicted and reference expression, both with control cells and perturbation labels.
- Identical genes in the same order in both files. The script does not automatically reorder genes by name.
- Consistent normalization and log1p transformation applied beforehand. This entry point does not normalize expression automatically.
- Perturbation column `target_gene` and control label `non-targeting` by default.
- At least two non-control perturbation groups with at least two cells each for differential expression weighting, and enough control cells for differential expression analysis.

Although `--pert_col` is configurable, the custom differential expression weighting function currently reads `target_gene` directly. If using another perturbation column, also retain a `target_gene` column with identical labels.

## Evaluate One Data Pair

```sh
python calculate_metrics.py --pred ./data/adata_pred.h5ad --real ./data/adata_real.h5ad --output_root ./results/metrics --control_pert non-targeting --pert_col target_gene --num_threads 8
```

Results are written to `./results/metrics/adata_pred/`. The final directory name is the prediction filename without its extension.

The main output files are:

- `merged_metrics.csv`: metrics for each perturbation.
- `average_merged_metrics.csv`: average metrics across perturbations.

Use distinct prediction filenames or output roots when evaluating multiple data pairs to avoid output collisions.

## Batch Evaluation

Each method directory must contain `adata_pred.h5ad` and `adata_real.h5ad`. For example:

```text
data/inputs/
  method_a/
    adata_pred.h5ad
    adata_real.h5ad
  method_b/
    adata_pred.h5ad
    adata_real.h5ad
```

```sh
python calculate_metrics.py --root_dir ./data/inputs --output_root ./results/metrics --num_threads 8
```

The script supports data pairs at the input root, one directory level below it, or two levels below it; it does not recurse to arbitrary depths. Keep unrelated subdirectories out of the input tree. For two nested levels, output directories are named `<parent_directory>_<method_directory>`.

## Scope and Metric Definitions

This package evaluates existing predictions and references. It does not construct positive or negative baselines or calculate DRF. For that workflow, use the separate [DRF calculation package](../drf_calculator_package/README.md).

`custom_r2` and `custom_delta_r2` follow this script's custom definitions and should not be assumed equivalent to similarly named metrics in other software. See `calculate_metrics.py` for the exact formulas.
