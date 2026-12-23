# Reproduce PertVC

The [pretrained checkpoint](https://huggingface.co/tevng/PertVC/blob/main/pertvc_unet_7fc_h1_40k_pertvc_repo_compat.ckpt) and [matching gene features](https://huggingface.co/tevng/PertVC/blob/main/genept_3_large_depmap_crispr_ESM_gene_embeddings.pt) are in the [tevng/PertVC repository on Hugging Face](https://huggingface.co/tevng/PertVC).

## Environment

Run the commands from the repository root with `uv` and Python 3.12. Training all Figure 2c models requires two CUDA GPUs for scFoundation and base R's `Rscript` on `PATH` for the Linear baseline.

```sh
uv sync --locked --python 3.12 --extra figure2
```

The `figure2` extra includes the notebook, preprocessing, training and scoring dependencies. Use `--extra reproduce` for the baseline suite and scoring tools. For one baseline, use its extra, such as `--extra gears`, and add `--extra metrics` to score its predictions.

## Reproduce Figure 2c

Open [the H1 notebook](notebooks/figure2_benchmarks.ipynb) to view the measured scores and ranks on 150 held-out targets. Follow the [Figure 2 guide](notebooks/figure2/README.md) to download the H1 train and test files, fit all eight models, reload their weights and score predictions with [figure2c.py](notebooks/figure2/figure2c.py).

After scoring, run the notebook on CPU to plot the per-target results from `local_outputs/figure2c_run/metrics/`. Set `PERTVC_FIG2C_RUN` if you chose a different run directory. The notebook writes a PNG, a PDF and three TSV tables to `local_outputs/figure2c/`. Generated results stay out of Git.

```sh
uv run --no-project --python 3.11 --with numpy --with 'pandas<3' --with matplotlib --with ipykernel --with nbconvert \
  jupyter nbconvert --to notebook --execute notebooks/figure2_benchmarks.ipynb --output figure2c_executed.ipynb
```

The earlier [reduced-scale notebook](https://github.com/xCompass-AI/PertVC/blob/03ccbed92afd769fc5f6f6d0d5153748d1accc9d/notebooks/figure2_benchmarks.ipynb) and its [run guide](https://github.com/xCompass-AI/PertVC/blob/03ccbed92afd769fc5f6f6d0d5153748d1accc9d/reproduce/figure2/README.md) cover panels 2c–e.

## Train PertVC on a prepared split

1. Prepare the raw counts with the same ordered gene panel across datasets. Each input H5AD must contain log-normalized expression in `X`, STATE cell embeddings in `obsm["X_state"]` and the observation columns `target_gene`, `cell_type` and `batch_var`. Label controls `non-targeting`. [Preprocessing commands](data_preprocess/README.md)
2. Copy `pertvc/configs/final-split.toml` and replace `datasets.full` with the absolute paths to your prepared H5AD files in dataset order. The template contains an H1 test holdout. Use the holdout for your experiment and add a disjoint validation partition to log scores during training.
3. Build the perturbation features from external embeddings. In `--h5ad`, list every file in your split. Pass one embedding file to `--sources` for a single prior or list the files in concatenation order for a combined prior. Inspect `layout.json` for feature coverage and the final column layout.

```sh
emb=/path/to/gene_embedding
features=local_outputs/features
run=local_outputs/pertvc-seed42
uv run --locked --extra train pertvc-prepare-features \
  --sources "$emb/NCBI_UniProt.pt" "$emb/depmap_crispr_gene_effect.safetensors" \
    "$emb/ESM2_pert_features.pt" \
  --h5ad /path/to/prepared-dataset-1.h5ad /path/to/prepared-dataset-2.h5ad \
  --output "$features"
uv run --locked --extra train pertvc-train \
  --split /path/to/split.toml --pert-features "$features/features.pt" \
  --seed 42 --max-steps 40000 --cells 128 --batch-size 16 --output "$run"
```

Choose fresh feature and training output directories. Training writes its settings and `final.ckpt` under `$run`.

## Generate and score held-out predictions

Use one held-out H5AD per evaluation context. Include the observed controls and the measured responses for the test targets. Use the same gene order and feature file as in training. Replace `STAT1 KAT2A` with the test labels you want to score.

```sh
reference=/path/to/held-out.h5ad
uv run --locked --extra train pertvc-generate \
  --checkpoint "$run/final.ckpt" --input "$reference" \
  --pert-features "$features/features.pt" --targets STAT1 KAT2A \
  --output "$run/adata_pred.h5ad"
uv run --locked --extra metrics pertvc-metrics \
  --pred "$run/adata_pred.h5ad" --real "$reference" \
  --output_root "$run/scores" --num_threads 4
```

Generation predicts one treated cell per control and target. Read per-target results in `$run/scores/adata_pred/merged_metrics.csv` and averages in `average_merged_metrics.csv` in the same directory. Use the Figure 2 notebook to compute all six metrics and plot panels 2c–e.

## Calculate the reference DRF

Place the observed H5AD files directly inside the input directory. Use `--normalization log1p` for preprocessed expression or `--normalization counts` for raw counts. Read the per-cohort `DRF.csv` files and the combined `DRF_summary.csv` under the output directory.

```sh
uv run --locked --extra metrics pertvc-drf --data_dir /path/to/held-out-cohorts \
  --output_root local_outputs/drf --normalization log1p --threads 4
```
