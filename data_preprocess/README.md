# Prepare expression matrices and STATE embeddings

Use `preprocess.py` to turn raw H5AD counts into aligned, log-normalized expression and pretrained STATE embeddings. Each input produces one H5AD with the same filename in a separate output directory. Start with a sample to verify the gene mapping, normalization scale, and checkpoint on your data.

## Inputs

| Input | Expected format |
| --- | --- |
| Expression | One or more `*.h5ad` files directly inside `--input-dir`. `X` contains finite, nonnegative integer counts, with observations in rows and genes in columns. Dense and CSR matrices are supported. |
| Gene reference | A UTF-8 file with one unique gene symbol per line, no header, and no blank lines. Line order defines the output gene order. The PertVC reference has 18,080 genes. |
| Gene identifiers | Symbols in `var_names` or a `var` column. By default the pipeline also checks `gene_name`, `gene_symbol`, `gene_symbols`, `feature_name`, and `symbol`. |
| STATE assets | A model directory containing `config.yaml` and `protein_embeddings.pt`, plus an explicit checkpoint from the same release. The example uses SE-600M epoch 16. |

## Installation and model assets

Create a dedicated preprocessing environment from the repository root. The GPU sample run used Python 3.12, PyTorch 2.7.1 with CUDA 12.6, Scanpy 1.11.5, Lightning 2.6.6, and Arc STATE 0.9.32. The following example targets Linux with CUDA 12.6. Choose the PyTorch wheel appropriate for your hardware.

```sh
python3.12 -m venv .venv-preprocess
. .venv-preprocess/bin/activate
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install "arc-state==0.9.32" "scanpy==1.11.5" "lightning==2.6.6" huggingface_hub
python data_preprocess/preprocess.py --help
```

Place the raw H5AD files in `data/raw/` and supply the ordered gene panel at `data/gene_names.csv`. Use the same panel as the downstream model. The protein vocabulary is a separate input supplied with the encoder. Download its three required assets from the pinned [SE-600M release](https://huggingface.co/arcinstitute/SE-600M/tree/5a9a80f44f7ce32ce57059933ef0d735d7c10ce5).

```sh
python - <<'PYTHON'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="arcinstitute/SE-600M",
    revision="5a9a80f44f7ce32ce57059933ef0d735d7c10ce5",
    allow_patterns=["config.yaml", "protein_embeddings.pt", "se600m_epoch16.ckpt"],
    local_dir="data/models/SE-600M",
)
PYTHON
```

## Run a representative sample

From the repository root with the environment active, run the pipeline on up to 32 observations per file.

```sh
model_dir=data/models/SE-600M
out_dir=local_outputs/preprocess-sample

python data_preprocess/preprocess.py \
  --input-dir data/raw \
  --gene-names data/gene_names.csv \
  --model-dir "$model_dir" \
  --checkpoint "$model_dir/se600m_epoch16.ckpt" \
  --output-dir "$out_dir" \
  --sample-cells 32 --target-sum 10000 \
  --chunk-size 16 --batch-size 8 --seed 42
```

Choose a fresh output directory for each run. With `--sample-cells 32`, a file with at least 32 observations contributes 32 evenly spaced rows including both endpoints. Smaller files contribute every observation. Row selection preserves source order. The seed controls random choices in STATE tokenization.

## Processing steps

1. **Align gene symbols.** The pipeline selects the identifier field covering the most distinct reference genes. A tie favors the first candidate, starting with `var_names`. Use `--gene-column gene_name` when all inputs share that explicit symbol column. Counts from duplicate source symbols are summed into their reference column. Genes outside the reference are dropped and missing reference genes receive zeros.
2. **Normalize library size.** `sc.pp.normalize_total` rescales each nonempty row to `--target-sum`, using the sum of its *aligned* counts. The default is 10,000. For a target of 5,000, pass `--target-sum 5000` to both preprocessing and verification.
3. **Apply natural log1p.** `sc.pp.log1p` transforms each normalized count. For example, aligned counts of `[3, 1, 0]` with a target of 100 become `[log(76), log(26), 0]`. Empty expression rows remain zero through these two Scanpy operations.
4. **Extract STATE embeddings.** The encoder loads once per run. STATE uses its protein vocabulary to tokenize each block of log-expression, performs inference in observation order, and concatenates the cell vector and dataset vector. Genes outside the protein vocabulary retain their positions in the saved expression matrix.

For full preprocessing, omit `--sample-cells`. Set `--chunk-size` to control how many expression rows are materialized together and `--batch-size` to control how many observations enter a model forward pass. Reducing the latter lowers GPU memory demand. Files are published individually after both expression and embeddings have been written.

## Output schema

| H5AD field | Contents |
| --- | --- |
| `obs` | Source annotations for the selected observations, in the same order as the expression and embedding rows. |
| `var_names`, `var["gene_name"]` | Reference gene symbols in the exact CSV order. |
| `var["source_columns"]` | Number of source columns mapped to each reference gene. Zero indicates a missing gene and values above one indicate merged duplicates. |
| `X` | Float32 CSR matrix of aligned, normalized, log1p expression. |
| `obsm["X_state"]` | Float32 embedding matrix. The tested SE-600M checkpoint produces 2,058 features per observation. |
| `uns["preprocess"]` | Source dimensions, chosen gene field, matched-gene count, target sum, checkpoint path, STATE version, seed, sampling and batch settings. |

## Verify the sample

In the same shell, validate the completed outputs against the original counts. Pass the same sample size, reference file, and target sum as the preprocessing run.

```sh
python data_preprocess/verify_sample.py \
  --input-dir data/raw --gene-names data/gene_names.csv \
  --output-dir "$out_dir" --sample-cells 32 --target-sum 10000 \
  --report "$out_dir/verification.tsv"
```

The verifier checks cell identifiers and annotations, reference gene order, and gene mapping multiplicities. For every sampled row it independently aggregates the original counts and checks each log-expression value. It also checks that reversing log1p recovers the requested library size for nonempty rows and that every SE-600M embedding has the expected width, finite values, and nonzero norm. A successful run prints one verification line per file and creates a new TSV report after every file passes.

## Standalone normalization

Use `normalize_log1p.py` when an expression matrix already has the desired gene axis and only needs normalization and log1p. This utility also accepts a cell-by-gene expression Parquet file. Install a pandas Parquet engine such as `pyarrow` to use this format. Optional `obs.parquet` and `var.parquet` sidecars must follow the matrix row and column order. Use `--obs` and `--var` to supply alternative paths. The standalone utility reads the input into memory.

```sh
python data_preprocess/normalize_log1p.py \
  --input /path/to/expression.parquet --output /path/to/normalized.h5ad \
  --target_sum 10000
```
