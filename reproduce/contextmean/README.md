# Reproduce ContextMean

ContextMean predicts one expression vector per cell type. It averages normalized log-expression across individual **perturbed training cells**, giving each cell equal weight. Validation, test and non-targeting cells are excluded from this mean. The same vector is assigned to every test perturbation in that context. [Reference implementation](https://github.com/ArcInstitute/state/blob/main/src/state/tx/models/context_mean.py)

1. From the PertVC root, install the lightweight Python environment and prepare the target cohort. Follow the shared guide for the H1 and Norman inputs and split files. [Cohort preparation and three experiment settings](../README.md)

   ```sh
   uv sync --locked --extra contextmean
   ```

2. Set the cohort and run on CPU. For multi-cell-line training, append one `--source FILE.h5ad` for each additional training dataset. The held-out cell type needs perturbed training cells.

   ```sh
   cohort=../runs/comparison/h1
   out=../runs/comparison/contextmean-h1
   uv run --locked --extra contextmean python -m reproduce.contextmean \
     --cohort "$cohort" --output "$out"
   ```

3. Inspect `context_means.tsv` (one column per cell type) and `adata_pred.h5ad`. Observed control rows should match the reference exactly. Score against `$cohort/adata_real.h5ad` using the shared scoring command. For Norman, score the three combination subsets separately.
