# Reproduce PerturbMean

PerturbMean predicts a held-out H1 perturbation from its observed effects in other cell lines, as in Figure 2d. Install the base Python dependencies with `uv sync --locked --python 3.12 --extra perturbmean`. Prepare the H1 cohort and the four source H5AD files on the same log-expression scale and gene panel. [Figure 2 input guide](../../notebooks/figure2/README.md)

```bash
inputs=/path/to/inputs
uv run --locked --extra perturbmean python -m reproduce.perturbmean \
  --cohort "$inputs/H1_multi" --source "$inputs/Jurkat.h5ad" \
  --source "$inputs/K562-GWPS.h5ad" --source "$inputs/K562.h5ad" \
  --source "$inputs/RPE1.h5ad" --output ../runs/perturbmean
```

For each target, the adapter subtracts the source control mean from the source perturbed mean and averages the effects across available sources. It adds the H1 control mean and clips negative expression to zero. A target absent from all sources receives the H1 control mean. Use a new output directory and inspect `missing_effects.json` for these targets. Score `adata_pred.h5ad` against `$inputs/H1_multi/adata_real.h5ad` with the notebook.
