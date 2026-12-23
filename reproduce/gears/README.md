# Reproduce GEARS

For the three Figure 2 settings, the notebook calls `python -m reproduce.gears.figure2` with a prepared cohort, a GEARS `--gene2go` annotation and a fresh `--output`. It uses the upstream GEARS network, supports combination labels, and pairs each training sample with a control from its source context. [Figure 2 run guide](../../notebooks/figure2/README.md)

This adapter runs cell-gears 0.1.2 on a single-cell-type, single-gene holdout. Run the commands below from the PertVC repository root. [Upstream GEARS](https://github.com/snap-stanford/GEARS)

## 1. Install and prepare the cohort

Install the locked Python 3.12 environment. Start with log-normalized expression in `X`, unique gene symbols in `var["gene_name"]` or `var_names`, STATE embeddings in `obsm["X_state"]` for the shared preparation step, and `cell_type`, `batch_var` and `target_gene` in `obs`. Controls use `non-targeting`. [Preprocessing guide](../../data_preprocess/README.md)

```sh
uv sync --locked --python 3.12 --extra gears
cohort=../runs/comparison/cohort
uv run --locked --extra gears python -m reproduce.utils.prepare \
  --input /path/to/prepared.h5ad --cell-type ARC_H1 \
  --val KAT2A USP22 --test STAT1 STX4 --output "$cohort"
```

Replace the cell type and target names with observed labels. Preparation assigns the remaining perturbations to training. Reuse an existing comparison cohort by setting `cohort` to its directory and skipping preparation.

## 2. Train and predict

```sh
out=../runs/comparison/gears
uv run --locked --extra gears python -m reproduce.gears --cohort "$cohort" \
  --output "$out" --epochs 20 --batch-size 32 --seed 42
```

Use a new output directory. The first run downloads the upstream Gene Ontology assets. Pass `--gene2go /path/to/gene2go_all.pkl` to reuse a local annotation file. The default uses the upstream perturbation graph. Pass `--panel-graph` to construct the graph on the measured panel. All train, validation and test targets must occur in the graph. Each fitting condition needs at least two cells, and the training split including controls must fill one minibatch.

GEARS selects the checkpoint by validation MSE on the top 20 differentially expressed genes. It predicts held-out cells from sampled controls. The run writes the checkpoint in `model/`, the arguments in `settings.json`, and predictions in `adata_pred.h5ad`.

## 3. Score the holdout

```sh
uv run --locked --extra metrics pertvc-metrics --pred "$out/adata_pred.h5ad" \
  --real "$cohort/adata_real.h5ad" --output_root "$out/scores"
```

Inspect `scores/adata_pred/merged_metrics.csv` for per-target results and `average_merged_metrics.csv` in the same directory for averages.
