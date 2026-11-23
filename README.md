# PertVC

PertVC predicts single-cell responses to perturbations from control-cell embeddings and perturbation features. Model definitions and conditional losses live in `pertvc/models/`, split templates in `pertvc/configs/`, Lightning hooks in `pertvc/callbacks/`, and evaluation code in `pertvc/metrics/`. Preprocessing scripts live in `data_preprocess/`.

## Environment

Run from the repository root with Python 3.11 or 3.12. The base installation contains the shared H5AD dependencies. Choose extras by workflow.

| Extra | What it installs |
| --- | --- |
| `linear` | Shared Python dependencies for cohort preparation and Linear. Install base R separately for fitting. |
| `gears` | GEARS, PyTorch and PyTorch Geometric. |
| `state` | Arc's STATE transition model and its dependencies, including cell-eval. |
| `metrics` | Expression scoring and DRF. Combine with a model extra to score its predictions. |
| `scgpt` | Pretrained scGPT perturbation fine-tuning. |
| `scfoundation` | Frozen scFoundation gene decoder and GEARS head. |
| `stamp` | Three-task STAMP model using scGPT gene embeddings. |
| `contextmean` | Per-context mean of training perturbations, using the base H5AD dependencies. |
| `reproduce` | All seven baseline adapters and scoring. Linear also requires `Rscript` on PATH. |
| `train` | PertVC training and checkpoint-based generation. Add `metrics` for expression-based validation. |
| `preprocess` | Raw data normalization, Parquet support and STATE embedding generation. |

For a locked GEARS installation, or an editable pip installation from this checkout, use one of these commands. Replace `gears` with the desired extra.

```sh
uv sync --locked --python 3.12 --extra gears
# Equivalent choice of extras with pip
python -m pip install -e '.[gears]'
```

To combine extras, use `uv sync --locked --extra gears --extra metrics` or `python -m pip install -e '.[gears,metrics]'`. To install every workflow, use `uv sync --locked --all-extras`.

## Preprocess expression data

Start with raw counts in H5AD format, an ordered gene panel, and a pretrained STATE checkpoint. Preprocessing aligns and sums counts by gene symbol, normalizes each cell to the requested library size, applies log1p, and writes embeddings to `obsm["X_state"]`. The preprocessing guide includes the model download, a sample run, the output schema, and verification commands. [Preprocessing guide](data_preprocess/README.md)

## Train a model

Prepare the following inputs outside the checkout.

- AnnData files with expression in `X` (dense or CSR, on the same normalized log-expression scale and in identical gene order across files), dense cell embeddings in `obsm["X_state"]`, and categorical `obs` columns `target_gene`, `cell_type`, and `batch_var`. The control label is `non-targeting`.
- A Torch `.pt` dictionary mapping perturbation names to equal-length feature vectors. The reference launcher uses combined GenePT, DepMap CRISPR, and ESM features. Supply vectors for the intended targets. The loader assigns zeros to missing names.
- A copy of the split for your recipe. Use `pertvc/configs/new-baseline-split.toml` for the five-file, 200-gene baseline or `pertvc/configs/final-split.toml` for the six-file final run. Replace the entries in `datasets.full` with absolute paths to your files. Keep the listed order because it affects sampling. The template retains the reference ARC_H1 holdout. Use a separate split file for other datasets.

```sh
uv run --locked --extra train pertvc-train --split /path/to/split.toml \
  --pert-features /path/to/perturbation-features.pt \
  --output ../runs/pertvc-seed42
```

Each run writes its arguments, gene order, package versions, split, local logs, periodic checkpoints, and `final.ckpt` to the specified new directory. Training uses a validation loader only when the split supplies validation cells. Keep the test split for final evaluation.

### Choose perturbation gene embeddings

Use `pertvc-prepare-features` from the `train` extra to build the feature dictionary for a run. Each vector describes the perturbed gene in `obs["target_gene"]`. Control-cell embeddings still come from `obsm["X_state"]`.

| File in `gene_embedding/` | Features per gene |
| --- | ---: |
| `ESM2_pert_features.pt` | 5120 |
| `genept_3_large.pt` | 3072 |
| `depmap_crispr_gene_effect.safetensors` or `.pt` | 1100 |
| `GO_all.pt`, `NCBI.pt`, `NCBI_UniProt.pt` | 1536 each |
| `SPACE_NetworkM.pt`, `WaveGC_51202M.pt` | 512 each |
| `SPACE_SequenceM.pt` | 1024 |

Pass one file for a single-source run. For a combination, list the files in the desired order. The example below produces a 9292-dimensional GenePT + DepMap + ESM2 vector. Point `--h5ad` at **all** datasets in the split to check coverage of training and held-out targets. Use `--targets SYMBOL ...` to include additional targets for generation.

```sh
emb=../gene_embedding
uv run --locked --extra train pertvc-prepare-features \
  --sources "$emb/genept_3_large.pt" "$emb/depmap_crispr_gene_effect.safetensors" "$emb/ESM2_pert_features.pt" \
  --h5ad /path/to/ARC_H1.h5ad /path/to/Jurkat.h5ad \
  --output ../features/genept-depmap-esm2

uv run --locked --extra train pertvc-train --split /path/to/split.toml \
  --pert-features ../features/genept-depmap-esm2/features.pt \
  --output ../runs/genept-depmap-esm2
```

Preparation matches exact gene symbols, concatenates float32 vectors without rescaling, and assigns zeros to `non-targeting`. By default, a missing target in any source stops preparation. With `--missing zero`, absent blocks receive zeros. Each target and each source must still have coverage. The output directory contains `features.pt` and `layout.json`, which records source order, column ranges and missing symbols. Reuse the same `features.pt` for checkpoint evaluation and generation. The two DepMap formats contain identical vectors, so choose either one.

## Training recipes and backbone ablation

| `--preset` | Reference launcher | Decoder | CondLoss sign targets |
| --- | --- | --- | --- |
| `new-baseline` | `scripts/zq.sh` | MLP with widths 1024, 1024, 512 | Three logits per gene. Mean-expression shifts at or beyond ±0.065 receive signed labels. |
| `hhx-final` (default) | `scripts/final/final-feng-42.sh` | Five residual MLP blocks of width 2058 | Seven logits per gene. Thresholds 0.05 and 0.08 assign offsets ±1 and ±3. The archived eight-channel branch skips ±2. |

Both recipes predict one magnitude per gene. The training loss is embedding energy distance plus 10 times sign classification loss plus magnitude energy distance. Both use 128 cells per group, 16 groups per batch, seed 42, and 40,000 Adam steps by default. [New baseline](https://github.com/xCompass-AI/VCCompass/tree/0300a0f39589f6d1968da40ab7a4fe189531320e) · [hhx final](https://github.com/xCompass-AI/VCCompass/tree/325234f04b78ef373aaac4263dfbf92828bf71a6)

Run the backbone comparison with the same split, perturbation features, and preset. Supply a new output directory for each run.

```sh
for backbone in unet llama; do
  uv run --locked --extra train pertvc-train --preset new-baseline --backbone "$backbone" \
    --split /path/to/new-baseline-split.toml \
    --pert-features /path/to/perturbation-features.pt \
    --output "../runs/new-baseline-$backbone"
done
```

The U-Net treats cells as channels and applies convolution and attention over projected features. The historical Llama treats cells as tokens, uses eight bidirectional attention layers with twelve heads and disables rotary positions. Its output projection adds the control embedding and passes through the original bottleneck. The comparison therefore includes the readout change introduced with the U-Net substitution. [Backbone change](https://github.com/xCompass-AI/VCCompass/commit/5885701dca8e8771ef00134a60669d8abfaa754d)

Validation logs full-epoch PDS by cell type and their unweighted mean. The score ranks each predicted perturbation pseudobulk against observed pseudobulks by L1 distance with its target gene excluded. Both reference split templates specify only a test holdout. To log PDS during training, declare a separate `val` split in your TOML.

## Generate predictions

Use a PertVC checkpoint and the perturbation feature dictionary used for training. The input H5AD may contain treated cells. Generation selects the observed non-targeting controls and processes each cell type separately. The ordered gene panel and STATE embedding width must match the checkpoint.

```sh
uv run --locked --extra train pertvc-generate --checkpoint ../runs/pertvc-seed42/final.ckpt \
  --input /path/to/prepared.h5ad --pert-features /path/to/perturbation-features.pt \
  --targets STAT1 KAT2A --output ../predictions/responses.h5ad
```

The output contains each observed control once and one predicted log-expression row per control and target. `obs["source_control"]` records the original barcode. Partial groups are padded for inference and trimmed on output. The command uses CUDA when available. Pass `--device cpu` for CPU inference. Peak host memory grows with the number of controls and requested targets for one cell type.

## Validation metrics and DRF

The default validation pass logs loss and PDS. Run with both extras (`uv run --locked --extra train --extra metrics pertvc-train ...`) for expression-based validation. Add `--validation-metrics metrics` to the training command for cell-eval and custom expression metrics, or `--validation-metrics full --metric-threads 4` to include DRF. Both modes require an explicit validation split. Each source and cell type is evaluated separately on its unique validation rows. Each cohort needs at least two controls and two held-out targets. Supply at least two observed cells per target for metrics and four per target for DRF's disjoint half-splits.

Each validation pass writes predictions, per-target scores and averages under `<run>/validation/step-<step>/cohort-<index>/`. The cohort manifest identifies the source and cell type. Baselines and DRF tables are computed once per cohort under `<run>/validation/reference/`. Lightning logs model scores under `val/cohort-<index>/metrics/` and reference DRF under `val/cohort-<index>/drf/`. DRF measures the separation of technical-duplicate and global-mean baselines for a given metric.

## Expression scale

`PertVC.expression` combines the decoded magnitude and direction with the control expression. For the optional baseline UMI scaling, supply the external `scaled_log6_linear2x.csv` table and one perturbation name per row.

```python
from pertvc.normalization import scale_expression

scaled = scale_expression(expression, perturbation_names, scale_csv, output_space="log1p")
```

The baseline commit appends the log1p-scaled row to the output list before assigning `expm1(row)` to a local variable. As written, the saved output is log1p-scaled. Choose `output_space="counts"` for the count-space transformation described in the notes. Use the same scale for both arms of a comparison. [Normalization source](https://github.com/xCompass-AI/VCCompass/blob/0300a0f39589f6d1968da40ab7a4fe189531320e/src/state/_cli/_tx/_norm.py) · [Reference UMI table](https://github.com/xCompass-AI/VCCompass/blob/0300a0f39589f6d1968da40ab7a4fe189531320e/scaled_log6_linear2x.csv)

## Evaluate predictions

To score one pair, supply predicted and observed log-normalized H5AD files with identical gene order, matching perturbation labels, and observed controls. Use `--pert_col` and `--control_pert` to override the defaults of `target_gene` and `non-targeting`.

```sh
uv run --locked --extra metrics pertvc-metrics --pred ../predictions/responses.h5ad \
  --real /path/to/reference.h5ad --output_root ../evaluation/metrics --num_threads 4
```

The output directory uses the prediction filename stem. It contains `merged_metrics.csv` with per-target scores and `average_merged_metrics.csv` with their means. Alongside cell-eval scores, PertVC reports MSE, differential-expression-weighted MSE, and the custom R² and delta R² defined in the scorer. For batch evaluation, pass `--root_dir` containing pairs named `adata_pred.h5ad` and `adata_real.h5ad`. [Metric definitions](pertvc/metrics/calculate_metrics.py)

## Calculate reference DRF

Place the observed H5AD files for evaluation directly inside a data directory. Choose `--normalization counts` for raw counts or `--normalization log1p` for previously normalized log-expression.

```sh
uv run --locked --extra metrics pertvc-drf --data_dir /path/to/cohorts \
  --output_root ../evaluation/drf --normalization log1p --threads 4
```

Within each target, the positive baseline compares two disjoint, equally sized subsets of observed cells. The negative baseline uses the cell-weighted global mean from the prediction subsets. Both include the same observed controls. DRF is `(positive − negative) / (ideal − negative)`. The ideal is zero for error metrics and one for the other retained metrics. Each dataset gets a `DRF.csv` alongside its baseline tables. The combined table is `DRF_summary.csv`. For metric exclusions and handling of missing scores or near-zero denominators, see the implementation. [DRF definition](pertvc/metrics/calculate_drf.py)

## Reproduce baseline models

Each guide covers environment setup, input preparation, model-specific settings, prediction and scoring. Run the commands from the repository root. Use the same cohort for every method being compared.

| Model | Reproduction guide |
| --- | --- |
| GEARS | [GO graph, training and held-out inference](reproduce/gears/README.md) |
| STATE | [Transition model, target features and expression decoding](reproduce/state/README.md) |
| Linear | [R PCA and ridge regression for single-gene perturbations](reproduce/linear/README.md) |
| scGPT | [Pretrained perturbation generator](reproduce/scgpt/README.md) |
| scFoundation | [Frozen decoder and GEARS head](reproduce/scfoundation/README.md) |
| STAMP | [scGPT embeddings and DEG-supervised prediction](reproduce/stamp/README.md) |
| ContextMean | [Context-specific training means](reproduce/contextmean/README.md) |

For the four new adapters, use the shared recipes for the H1 single-cell-line and multi-cell-line comparisons and the Norman combination subsets. [Figure 2 experiment guide](reproduce/README.md)

Shared cohort preparation and H5AD export live in `reproduce/utils/`. The preparation command writes `cohort.h5ad`, `targets.json`, `adata_real.h5ad` and a `split.toml` with the absolute cohort path. Recreate the split if you move the cohort. For all adapters, `adata_pred.h5ad` matches the reference cell and gene order and retains the observed controls. Negative estimates are floored at zero in `X`. When flooring occurs, `layers["raw_prediction"]` contains the original predictions.

## Tests

```sh
uv run --locked --extra train --extra metrics python -m unittest discover -s tests
uv run --locked --extra train python -m unittest discover -s tests -p test_generation.py
uv run --locked python -m unittest discover -s tests -p test_four_baselines.py \
  -k test_single_multi_context_and_combination_holdouts
```

## Provenance

This extraction removes unused model branches, cluster-specific paths, and experiment tracking hooks. Removing unused layers changes the seed-based initialization sequence and checkpoint layout. VCCompass builds on State by Abhinav Adduri, Yusuf Roohani, Noam Teyssier, Rajesh Ilango, and Dhruv Gautam. Its README identifies the State-derived code as CC BY-NC-SA 4.0. Cite State alongside the PertVC work when using this implementation. [State paper](https://arcinstitute.org/manuscripts/State) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## License and citation

PertVC source code and documentation are licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. Retain attribution and identify modifications when sharing adaptations. The GEARS implementation is distributed upstream under MIT. Arc distributes STATE model weights and covered outputs under its model license and acceptable use policy. Dataset providers specify the terms for their datasets. [PertVC license](LICENSE) · [GEARS license](https://github.com/snap-stanford/GEARS/blob/master/LICENSE) · [STATE model terms](https://github.com/ArcInstitute/state/blob/main/MODEL_LICENSE.md) · [Acceptable use policy](https://github.com/ArcInstitute/state/blob/main/MODEL_ACCEPTABLE_USE_POLICY.md)

Cite **xCompass-AI, PertVC (software)** with the repository URL and the commit used. GitHub can export the software citation from the citation file. Cite the source dataset and the relevant method papers alongside benchmark results. [Software citation](CITATION.cff)

- **GEARS.** Roohani, Huang and Leskovec. *Predicting transcriptional outcomes of novel multigene perturbations with GEARS*. Nature Biotechnology 42, 927–935 (2024). [Paper](https://doi.org/10.1038/s41587-023-01905-6)
- **STATE.** *Predicting cellular responses to perturbation across diverse contexts with State*. Cite this work when using STATE embeddings or the STATE transition baseline. [Manuscript](https://arcinstitute.org/manuscripts/State)
