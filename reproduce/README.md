# Reproduce the baseline models

Use the [Figure 2c notebook](../notebooks/figure2_benchmarks.ipynb) for H1 scores and ranks across 150 test targets. The [reduced-scale notebook](https://github.com/xCompass-AI/PertVC/blob/03ccbed92afd769fc5f6f6d0d5153748d1accc9d/notebooks/figure2_benchmarks.ipynb) covers H1 single, H1 multi and the three Norman combination subsets. See the [Figure 2c run guide](../notebooks/figure2/README.md) for training and evaluation on H1.

Run from the repository root. Install all baseline adapters with `uv sync --locked --python 3.12 --extra reproduce`, or choose one model extra. Each model guide lists its inputs, any required weights and the prediction command.

| Model | Guide |
| --- | --- |
| ContextMean | [Train and predict](contextmean/README.md) |
| PerturbMean | [Predict held-out H1 from four source cell lines](perturbmean/README.md) |
| Linear | [Run single-gene Linear in R or the additive Norman baseline](linear/README.md) |
| GEARS | [Prepare the GO graph and train](gears/README.md) |
| STATE | [Prepare target features and train](state/README.md) |
| STAMP | [Load scGPT embeddings and train](stamp/README.md) |
| scGPT | [Fine-tune the human checkpoint](scgpt/README.md) |
| scFoundation | [Load the decoder and train the GEARS head](scfoundation/README.md) |

## Prepare each target cohort once

Use log1p-normalized H5AD files on the same gene panel and scale. Provide unique gene symbols and the observation columns `cell_type`, `batch_var`, and `target_gene`. Use `non-targeting` for controls and `A+B` for a double perturbation. Use one spelling and ordering for each combination. Save the experiment's validation and test assignments in two text files, one observed target label per line. The remaining target conditions form the training split.

```bash
mapfile -t val < /path/to/split/val.txt
mapfile -t test < /path/to/split/test.txt
cohort=../runs/comparison/h1
uv run --locked python -m reproduce.utils.prepare --expression-only \
  --input /path/to/H1.h5ad --cell-type ARC_H1 \
  --val "${val[@]}" --test "${test[@]}" --output "$cohort"
```

Preparation writes `cohort.h5ad`, `targets.json`, `adata_real.h5ad` and `split.toml`. Omit `--expression-only` when running STATE and supply `obsm["X_state"]` in the input. Model commands require a new output directory.

## Run the three settings

1. **Within-cell-line single-gene prediction (Fig. 2c).** Prepare the H1 cohort with its single-gene holdouts. Use the command in each model guide with `--cohort "$cohort"`.
2. **Multi-cell-line training, held-out H1 (Fig. 2d).** Reuse the H1 cohort. Supply the prepared training cells and controls for all four sources. For STATE, list the five H5AD paths in `datasets.full` in `split.toml` and keep the H1 holdout. For GEARS, use the Figure 2 adapter from its guide. The adapters that accept `--source` take these flags.

   ```bash
   --source /path/to/Jurkat.h5ad --source /path/to/K562-GWPS.h5ad \
   --source /path/to/K562.h5ad --source /path/to/RPE1.h5ad
   ```

3. **Norman combinatorial prediction (Fig. 2e).** Prepare the Norman cohort with its own validation and test targets. Train each applicable model once. Set `out` to its output directory and `cohort` to the Norman cohort. The subset command writes matched prediction and reference files grouped by the number of constituent genes seen as single-gene training perturbations.

   ```bash
   uv run --locked python -m reproduce.utils.combinations --cohort "$cohort" \
     --pred "$out/adata_pred.h5ad" --output "$out/norman-subsets"
   uv run --locked --extra metrics pertvc-metrics --root_dir "$out/norman-subsets" \
     --output_root "$out/subset-scores"
   ```

## Score a single holdout

Set `out` to the model output directory and `cohort` to its prepared cohort.

```bash
uv run --locked --extra metrics pertvc-metrics --pred "$out/adata_pred.h5ad" \
  --real "$cohort/adata_real.h5ad" --output_root "$out/scores" --num_threads 4
```

Read per-target `merged_metrics.csv` and aggregate `average_merged_metrics.csv` under `scores/adata_pred/`. For scoring, each subset needs at least two perturbed conditions with at least two observed cells each. Use the same inputs, split and scoring options across methods.
