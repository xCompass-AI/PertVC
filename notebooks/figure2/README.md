# Figure 2 benchmarks

## Figure 2c · H1

Open [the Figure 2c notebook](../figure2_benchmarks.ipynb) to view the saved results. To redraw the figure on CPU, first run the scoring phase below and leave `start_at` set to `plot`. The notebook reads `metrics/<method>/per_target.csv` from the run directory. With no local scores it displays setup instructions. Run the following command from the repository root.

```bash
uv run --no-project --python 3.11 --with numpy --with 'pandas<3' --with matplotlib --with ipykernel --with nbconvert \
  jupyter nbconvert --to notebook --execute notebooks/figure2_benchmarks.ipynb --output figure2c_executed.ipynb
```

The last cell draws the figure. See `local_outputs/figure2c/` for PNG, PDF, mean scores, ranks and per-target measurements. Set `PERTVC_FIG2C_OUT` to change the destination.

### Train and save all eight models

The [driver](figure2c.py) accepts `download`, `train`, `predict`, `score` and `all`. Use Python 3.12 with CUDA, two visible GPUs for scFoundation, base R with `Rscript` on PATH and a high-memory host. Use a trusted environment for the upstream code and checkpoints. The [public H1 dataset](https://huggingface.co/datasets/tevng/PertVCDataset) is available without signing in.

```bash
uv sync --locked --python 3.12 --extra figure2
source .venv/bin/activate
python notebooks/figure2/figure2c.py download
```

The download writes `local_inputs/figure2c/H1/train.h5ad` (213,636 cells), `H1/test.h5ad` (201,058 cells), `H1/targets.json`, `H1/summary.json`, and `features.pt`. It verifies the downloaded bytes and writes `H1/split.toml` for the local training file. For a specific Hub commit pass `--revision`. The two H5AD files use 18,080 genes and have disjoint cells and perturbation targets. Arc releases the [2025 H1 source data](https://arcinstitute.org/tools/virtualcellatlas) under CC0 1.0. Consult the dataset card for embedding and feature provenance.

Put [scGPT-human](../../reproduce/scgpt/README.md), [STAMP](../../reproduce/stamp/README.md), [scFoundation](../../reproduce/scfoundation/README.md), `models.ckpt` and [gene2go_all.pkl](../../reproduce/gears/README.md) inside the assets directory. Keep the same versions for training and prediction. The H1 files already contain the STATE embeddings.

```bash
export PERTVC_FIG2_ASSETS="$PWD/local_inputs/figure2_assets"
export CUDA_VISIBLE_DEVICES=0,1
python notebooks/figure2/figure2c.py train
python notebooks/figure2/figure2c.py predict
python notebooks/figure2/figure2c.py score
```

Alternatively, use `python notebooks/figure2/figure2c.py all` after downloading. Each phase accepts `--data`, `--assets`, `--out` and a subset such as `--methods ContextMean Linear`. The training phase saves a complete directory for each method before the next model starts. A repeat train command verifies and skips completed models. Specify a fresh output directory to retrain. To reuse an H1-only final checkpoint, pass `--pertvc-checkpoint /path/to/final.ckpt` during training. The public multi-context PertVC checkpoint has a different training history.

| Under `local_outputs/figure2c_run/` | Contents |
| --- | --- |
| `weights/<method>/` | Fitted parameters, required auxiliary files and a split and checksum manifest |
| `predictions/<method>/adata_pred.h5ad` | Generated expression on the original test axes, including unchanged test controls |
| `metrics/<method>/` | `per_target.csv` and `scores.tsv` |

The notebook can start at any of the same phases. Set `PERTVC_FIG2C_START` to `download`, `train`, `predict`, `score` or `plot` before starting the kernel. For example, after a CLI training run use `predict` to load weights, predict, score and draw the figure. Use `PERTVC_FIG2C_DATA`, `PERTVC_FIG2C_RUN` and `PERTVC_H1_CHECKPOINT` to override the data directory, model run directory and initial H1 checkpoint. The default run directory is `local_outputs/figure2c_run/`. Generated tables are ignored by Git. Select a new run directory or move existing prediction or metric folders before repeating their stages. Full-size scoring needs enough RAM for several dense 201,058 × 18,080 matrices.

### Test the H1 workflow

With the benchmark environment active, run `python -m unittest discover -s tests -p 'test_figure2*.py'`. To check one model's save and reload path, run `python -m unittest tests.test_figure2c.Figure2cTest.test_reload_without_training_file`. The test removes the synthetic training file from the input directory before predicting, then checks that all predicted values equal the training mean and controls are unchanged.

## Reduced-scale Figure 2c–e benchmark

Run every method shown in panels 2c–e on a seeded sample of the H1 and Norman benchmarks. Each Norman fit is scored on three held-out subsets defined by the number of constituent single-gene conditions seen in training. [Notebook](https://github.com/xCompass-AI/PertVC/blob/03ccbed92afd769fc5f6f6d0d5153748d1accc9d/notebooks/figure2_benchmarks.ipynb)

The optional legacy script `audit.py` uses `paper_bars.csv` to compare sample ranks with bar lengths in pixels and rank bands from the published figure. The H1 notebook computes all scores and ranks from model predictions independently of this file.

The following commands use the earlier sample notebook. To save it under a separate name, run this command from the root of a Git checkout with the project history.

```sh
git show 03ccbed92afd769fc5f6f6d0d5153748d1accc9d:notebooks/figure2_benchmarks.ipynb |
  sed -e 's/reproduce\.figure2/notebooks.figure2/g' -e 's|../reproduce/figure2/|figure2/|g' > notebooks/figure2_sample.ipynb
```

## Prepare the inputs

Set these paths on a CUDA host. Keep the raw counts and model weights outside Git. Filenames below are relative to each path.

| Variable | Required files or directories |
| --- | --- |
| `PERTVC_RAW` | ARC's `adata_Training.h5ad`, `adata_Validation.h5ad`, `adata_Test.h5ad`, ordered `gene_names.csv`, and `GSE264667_jurkat_raw_singlecell_01.h5ad` |
| `PERTVC_RAW/norman/` | The four filtered GEO files from GSE133344. The conversion writes `norman_counts.h5ad` here. |
| `PERTVC_REPLOGLE` | `K562_gwps_raw_singlecell_01.h5ad`, `K562_essential_raw_singlecell_01.h5ad`, `rpe1_raw_singlecell_01.h5ad` |
| `PERTVC_EMBEDDINGS` | `NCBI_UniProt.pt`, `depmap_crispr_gene_effect.safetensors`, `ESM2_pert_features.pt` |
| `PERTVC_FIG2_ASSETS` | Directories or symlinks named `SE-600M`, `scGPT-human`, `STAMP`, `scFoundation`, plus `models.ckpt` and `gene2go_all.pkl` |

Use the original scGPT checkpoint, vocabulary and configuration together in `scGPT-human/`. The scFoundation weights must be the released multi-branch checkpoint. The preprocessing guide lists the SE-600M files, and the adapter guides describe the upstream releases. [SE-600M](../../data_preprocess/README.md) · [scGPT](../../reproduce/scgpt/README.md) · [scFoundation](../../reproduce/scfoundation/README.md) · [STAMP](../../reproduce/stamp/README.md) · [GEARS](../../reproduce/gears/README.md)

```bash
export PERTVC_RAW="$PWD/data/raw"
export PERTVC_REPLOGLE="$PWD/data/replogle"
export PERTVC_EMBEDDINGS="$PWD/data/gene_embedding"
export PERTVC_FIG2_ASSETS="$PWD/data/models/figure2"
mkdir -p "$PERTVC_RAW/norman"
geo=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl
for suffix in barcodes.tsv.gz genes.tsv.gz matrix.mtx.gz cell_identities.csv.gz; do
  name="GSE133344_filtered_$suffix"
  curl --fail --location --continue-at - "$geo/$name" -o "$PERTVC_RAW/norman/$name"
done
```

## Execute

From this checkout, run the commands below with Python 3.12, CUDA and base R. By default each invocation creates a new directory under `local_outputs/`. To resume, set `PERTVC_FIG2_RUN` to the original directory and keep the same code, inputs and settings. To share completed cohorts across runs, set `PERTVC_FIG2_INPUTS` to the directory containing `manifest.json`. The split TOML files store absolute paths.

```bash
uv sync --locked --python 3.12 --extra figure2
source .venv/bin/activate
Rscript --version
jupyter nbconvert --to notebook --execute notebooks/figure2_sample.ipynb \
  --output figure2_executed.ipynb --ExecutePreprocessor.timeout=7200
```

## Recompute scores from saved predictions

With an existing set of predictions, run the same notebook using the prepared cohorts and the original run directory. Each method needs its `completed.json` and the corresponding `attempt-*/fit/adata_pred.h5ad`. The notebook reads the predictions and observed cells, recomputes all six metrics and writes results to a new directory. This step runs on CPU without training.

```bash
export PERTVC_FIG2_INPUTS=/path/to/inputs
export PERTVC_FIG2_PREDICTIONS=/path/to/completed-run
unset PERTVC_FIG2_RUN
jupyter nbconvert --to notebook --execute notebooks/figure2_sample.ipynb \
  --output figure2_rescored.ipynb --ExecutePreprocessor.timeout=7200
```

## Read the results

Check `sample_scores.tsv` for 34 method–setting rows and `target_scores.tsv` for 200 target rows. Each fit also saves a prediction H5AD and per-target scores under `metrics/`. DE Spearman is calculated across perturbations and can be undefined when the significant-gene counts are constant.

Open `figure2_benchmarks.png` to see panels 2c–e. The bars show performance scaled within each setting and metric, with the direction of wMSE reversed. Colors show ranks calculated from the measured scores. The 22 rows in `mean_ranks.tsv` give the average rank and number of valid scores per method and panel. Panel 2e pools the ranks across all three Norman subsets.

The sample scores 512 genes with 40 observed cells per test target. PertVC and STATE run for 100 steps and the other neural methods run for two epochs. The Norman additive baseline assigns a zero effect to an unobserved constituent. Keep the splits and scores from your run for comparison when you rerun the notebook.
