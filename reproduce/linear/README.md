# Reproduce Linear

Figure 2e uses an additive baseline for Norman double perturbations. After preparing the notebook's Norman cohort, run `uv run --locked --extra linear python -m reproduce.linear.additive --cohort /path/to/inputs/Norman --output ../runs/norman-additive`. The adapter sums the two training single-gene effects and adds the evaluation control mean. An unobserved single contributes zero. Inspect `missing_effects.json` for the unavailable terms and `adata_pred.h5ad` for the predictions. [Figure 2 cohort and scoring](../../notebooks/figure2/README.md)

Linear predicts single-gene perturbations in one cell type. Python handles the shared cohort and H5AD export. Base R fits the PCA and two-sided ridge model adapted from Ahlmann-Eltze, Huber and Anders. The model runs on CPU. [Reference R implementation](https://github.com/const-ae/linear_perturbation_prediction-Paper/blob/bfa6eeea2bd145a1af2ec0127a2e808cc38456a9/benchmark/src/run_linear_pretrained_model.R)

## 1. Install and prepare the cohort

Run from the PertVC repository root. Install the locked Python environment and make base R available on your PATH (for example, install `r-base-core` on Debian/Ubuntu). The adapter was tested with R 4.6.1 and uses only base and standard-library R functions.

```sh
uv sync --locked --python 3.12 --extra linear
Rscript --version
cohort=../runs/comparison/cohort
uv run --locked --extra linear python -m reproduce.utils.prepare \
  --input /path/to/prepared.h5ad --cell-type ARC_H1 \
  --val KAT2A USP22 --test STAT1 STX4 --output "$cohort"
```

Choose observed labels for one cell type. The input needs log-normalized expression, unique gene symbols, `obs` columns `target_gene`, `cell_type` and `batch_var`, and `obsm["X_state"]` for shared cohort preparation. Label controls `non-targeting`. Reuse an existing comparison cohort by setting `cohort` to its directory. Training and test target genes must have measured expression columns. [Preprocessing guide](../../data_preprocess/README.md)

## 2. Fit and predict

```sh
out=../runs/comparison/linear
uv run --locked --extra linear python -m reproduce.linear --cohort "$cohort" --output "$out"
```

Choose a new output directory. Use `--rscript /path/to/Rscript` when R is outside PATH. The Python adapter computes one mean log-expression profile per training perturbation and one for controls. It selects up to 5,000 genes by variance of log-expression across those cells. Validation and test response measurements do not enter feature selection or fitting.

The R backend fits PCA to the gene-by-condition matrix, retaining up to 10 components, and represents each target by its gene's PCA scores. Measured targets outside the selected panel are projected into the same PCA space. The training control has a zero perturbation embedding. The ridge penalty is 0.1 on each side of the fit, with a per-gene intercept equal to its mean across fitting conditions.

The run saves the fit in `model.rds`. In `adata_pred.h5ad`, cells with the same test target receive the same predicted profile. Genes outside the selected panel receive their control mean, and observed control rows retain their individual expression values.

## 3. Score or inspect the prediction

```sh
uv run --locked --extra metrics pertvc-metrics --pred "$out/adata_pred.h5ad" \
  --real "$cohort/adata_real.h5ad" --output_root "$out/scores"
```

Inspect `scores/adata_pred/merged_metrics.csv` for per-target results. For a small interface check, verify that the output matches the reference cell and gene order, has finite expression values, and reproduces each control row.
