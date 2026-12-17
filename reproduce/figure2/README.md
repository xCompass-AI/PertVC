# Figure 2c–e benchmark

Run every method shown in panels 2c–e on a seeded sample of the H1 and Norman benchmarks. Each Norman fit is scored on three held-out subsets defined by the number of constituent single-gene conditions seen in training. [Notebook](../../notebooks/figure2_benchmarks.ipynb)

## Prepare the inputs

Set these paths on a CUDA host. Keep the raw counts and model weights outside Git. Filenames below are relative to each path.

| Variable | Required files or directories |
| --- | --- |
| `PERTVC_RAW` | ARC's `adata_Training.h5ad`, `adata_Validation.h5ad`, `adata_Test.h5ad`, ordered `gene_names.csv`, and `GSE264667_jurkat_raw_singlecell_01.h5ad` |
| `PERTVC_RAW/norman/` | The four filtered GEO files from GSE133344. The conversion writes `norman_counts.h5ad` here. |
| `PERTVC_REPLOGLE` | `K562_gwps_raw_singlecell_01.h5ad`, `K562_essential_raw_singlecell_01.h5ad`, `rpe1_raw_singlecell_01.h5ad` |
| `PERTVC_EMBEDDINGS` | `NCBI_UniProt.pt`, `depmap_crispr_gene_effect.safetensors`, `ESM2_pert_features.pt` |
| `PERTVC_FIG2_ASSETS` | Directories or symlinks named `SE-600M`, `scGPT-human`, `STAMP`, `scFoundation`, plus `models.ckpt` and `gene2go_all.pkl` |

Use the original scGPT checkpoint, vocabulary and configuration together in `scGPT-human/`. The scFoundation weights must be the released multi-branch checkpoint. The preprocessing guide lists the SE-600M files, and the adapter guides describe the upstream releases. [SE-600M](../../data_preprocess/README.md) · [scGPT](../scgpt/README.md) · [scFoundation](../scfoundation/README.md) · [STAMP](../stamp/README.md) · [GEARS](../gears/README.md)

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
jupyter nbconvert --to notebook --execute notebooks/figure2_benchmarks.ipynb \
  --output figure2_executed.ipynb --ExecutePreprocessor.timeout=7200
```

## Check the outputs

Check `sample_scores.tsv` for 34 method–setting rows and `target_scores.tsv` for 200 target rows. Each fit also saves a prediction H5AD and per-target scores under `metrics/`. DE Spearman is calculated across perturbations and can be undefined when the significant-gene counts are constant.

The packaged `paper_bars.csv` records the visible rank bands and bar widths from the manuscript. Inspect `metric_audit.tsv` for the 204 metric comparisons, `metric_winners.tsv` for the first-place methods and `mean_ranks.tsv` for the aggregate ordering. [Reference table](paper_bars.csv)

The sample scores 512 genes with 40 observed cells per test target. PertVC and STATE run for 100 steps and the other neural methods run for two epochs. The Norman additive baseline assigns a zero effect to an unobserved constituent. Use the recorded splits and sample outputs to verify a rerun. [Cohort manifest](../../notebooks/figure2_gpue/cohort_manifest.json) · [Sample scores](../../notebooks/figure2_gpue/sample_scores.tsv) · [Rank plot](../../notebooks/figure2_gpue/rank_comparison.png)
