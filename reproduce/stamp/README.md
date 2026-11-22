# Reproduce scGPT + STAMP

STAMP predicts differential expression, direction and fold change for each target. This adapter trains the authors' three-head network with the released scGPT gene-embedding matrix. A combination uses the mean of its constituent gene embeddings. [STAMP reference](https://github.com/bm2-lab/STAMP/tree/f40e2887c013647bb01570bd61bdfa01d6a05b00)

1. Install Python dependencies and fetch the reference model code outside the checkout. Place scGPT's matched `best_model.pt` and `vocab.json` in a model directory. [scGPT weights](../scgpt/README.md)

   ```sh
   uv sync --locked --extra stamp
   git clone https://github.com/bm2-lab/STAMP ../upstream-STAMP
   git -C ../upstream-STAMP checkout f40e2887c013647bb01570bd61bdfa01d6a05b00
   ```

2. Prepare the target cohort with the shared guide. Each training/validation condition and its source-matched controls need at least two cells for Welch's t-test. The default panel contains up to 5,000 measured vocabulary genes ranked by training variance. Each perturbation target uses its scGPT embedding independently of output-panel membership. For multi-cell-line training, pass the extra source files. [Experimental splits](../README.md)
3. Train the network with the upstream AdamW learning rate of 0.0001 and the three task weights of 0.1, 0.5 and 0.4.

   ```sh
   cohort=../runs/comparison/h1
   out=../runs/comparison/stamp-h1
   uv run --locked --extra stamp python -m reproduce.stamp \
     --cohort "$cohort" --model-dir /path/to/scGPT-human --stamp-repo ../upstream-STAMP \
     --epochs 10 --batch-size 64 --seed 888 --output "$out"
   ```

Supervision uses Benjamini–Hochberg-adjusted p-values (default FDR 0.01), direction and fold changes against controls from the same dataset and cell type. The adapter selects the DEG and downstream heads separately on validation loss. A batch with no significant DEGs only contributes to the first loss. If validation contains no DEGs, the last epoch supplies the downstream heads.

Inference uses the **predicted** DEG mask (threshold 0.5), predicted direction and fold-change magnitude. It scales the back-transformed control pseudobulk and returns log1p expression for the common scorer. Inspect `deg.pt`, `model.pt`, `genes.txt` and `adata_pred.h5ad`, then run the H1 or Norman scoring command in the shared guide.
