# Figure 2 comparison experiments

scGPT, scFoundation, STAMP and ContextMean accept the same target cohort, optional training sources and output format. Run from the PertVC root. Choose a model extra or install all adapters with `uv sync --locked --extra reproduce`. The neural models need the external weights or source files listed in their model guides. [scGPT](scgpt/README.md) · [scFoundation](scfoundation/README.md) · [STAMP](stamp/README.md) · [ContextMean](contextmean/README.md)

## Prepare each target cohort once

Use log1p-normalized H5AD files on the same gene panel and scale. Provide unique gene symbols and the observation columns `cell_type`, `batch_var`, and `target_gene`. Use `non-targeting` for controls and `A+B` for a double perturbation. Use one spelling and ordering for each combination. Preserve the experiment's validation and test assignments in two text files, one observed target label per line. The remaining target conditions form the training split. The following Bash commands accept the study's split files.

```bash
mapfile -t val < /path/to/split/val.txt
mapfile -t test < /path/to/split/test.txt
cohort=../runs/comparison/h1
uv run --locked python -m reproduce.utils.prepare --expression-only \
  --input /path/to/H1.h5ad --cell-type ARC_H1 \
  --val "${val[@]}" --test "${test[@]}" --output "$cohort"
```

Preparation writes `cohort.h5ad`, `targets.json` and `adata_real.h5ad`. All four adapters fit on training responses, keep the validation partition separate and predict from observed controls. Neural predictions outside a modeled panel use the target-context control mean. Model commands require a new output directory.

## Run the three settings

1. **Within-cell-line single-gene prediction (Fig. 2c).** Prepare the H1 cohort with its single-gene holdouts. Use the command in each model guide with `--cohort "$cohort"`.
2. **Multi-cell-line training, held-out H1 (Fig. 2d).** Use the *same H1 cohort* and add the following flags to each model command. Supply permitted training cells and non-targeting controls for each source. The adapters match controls by source file and cell type. A target seen in a source can still be held out in H1. ContextMean learns separate context means, so adding source lines gives the same H1 prediction.

   ```bash
   --source /path/to/Jurkat.h5ad --source /path/to/K562-GWPS.h5ad \
   --source /path/to/K562.h5ad --source /path/to/RPE1.h5ad
   ```

3. **Norman combinatorial prediction (Fig. 2e).** Repeat preparation with the Norman file, its cell-type label and its validation/test target lists. Train each model once on that cohort. Export the held-out double perturbations by the number of constituent genes present as *single-gene training perturbations*. Each nonempty subset receives the observed controls and matched prediction/reference pairs. The generated `targets.json` records all three subsets, including any empty ones.

   ```bash
   uv run --locked python -m reproduce.utils.combinations --cohort "$cohort" \
     --pred "$out/adata_pred.h5ad" --output "$out/norman-subsets"
   uv run --locked --extra metrics pertvc-metrics --root_dir "$out/norman-subsets" \
     --output_root "$out/subset-scores"
   ```

## Score a single holdout

```bash
uv run --locked --extra metrics pertvc-metrics --pred "$out/adata_pred.h5ad" \
  --real "$cohort/adata_real.h5ad" --output_root "$out/scores" --num_threads 4
```

Read per-target `merged_metrics.csv` and aggregate `average_merged_metrics.csv` under `scores/adata_pred/`. For scoring, each subset needs at least two perturbed conditions with at least two observed cells each. Use the same inputs, split and scoring options across methods.
