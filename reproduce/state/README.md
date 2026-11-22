# Reproduce STATE

This adapter trains Arc's STATE transition model (arc-state 0.9.32) and decodes held-out predictions into gene expression. Run all commands from the PertVC repository root. [Upstream STATE](https://github.com/ArcInstitute/state)

## 1. Install and prepare the cohort

Use Python 3.12 and a prepared H5AD with log-normalized expression, unique gene symbols, cell embeddings in `obsm["X_state"]`, and `cell_type`, `batch_var` and `target_gene` in `obs`. The control label is `non-targeting`. The preprocessing guide explains how to generate the embeddings. [Preprocessing guide](../../data_preprocess/README.md)

```sh
uv sync --locked --python 3.12 --extra state
cohort=../runs/comparison/cohort
uv run --locked --extra state python -m reproduce.utils.prepare \
  --input /path/to/prepared.h5ad --cell-type ARC_H1 \
  --val KAT2A USP22 --test STAT1 STX4 --output "$cohort"
```

Choose one cell type and disjoint sets of observed single-gene targets. The remaining targets train the model. If GEARS or Linear already uses the same cohort, reuse its directory. The STATE training split records an absolute input path, so prepare it in its intended location.

## 2. Supply target features and train

Supply a Torch `.pt` dictionary mapping each training, validation and test target symbol to a same-width 1-D tensor. Match the perturbation encoding used for the comparison, for example the combined GenePT, DepMap and ESM vectors. These vectors describe targets. The H5AD embeddings describe individual cells.

```sh
out=../runs/comparison/state
uv run --locked --extra state python -m reproduce.state --cohort "$cohort" \
  --pert-features /path/to/perturbation-features.pt --output "$out" \
  --steps 40000 --cells 512 --batch-size 16 --seed 42
```

Use a fresh output directory. `--cells` is the cell-set length and `--batch-size` counts cell sets. The run records the training configuration and final checkpoint under `model/`. Inference pairs the held-out target labels with sampled control cells, decodes the resulting expression, and writes `adata_pred.h5ad`.

## 3. Score the holdout

```sh
uv run --locked --extra metrics pertvc-metrics --pred "$out/adata_pred.h5ad" \
  --real "$cohort/adata_real.h5ad" --output_root "$out/scores"
```

Inspect `scores/adata_pred/merged_metrics.csv` and `scores/adata_pred/average_merged_metrics.csv` for per-target scores and their averages.
