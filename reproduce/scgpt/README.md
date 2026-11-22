# Reproduce scGPT

This adapter fine-tunes the whole-human scGPT gene, continuous value and transformer encoders. As in the perturbation tutorial it adds binary target flags and an affine expression decoder. It uses PyTorch attention and loads all pretrained encoder tensors strictly, including converted FlashAttention QKV weights. scGPT learns from expression in sampled control cells. [scGPT perturbation tutorial](https://github.com/bowang-lab/scGPT/blob/cebd6fae655b9c585a4807daa3ac31bb764f06b4/tutorials/Tutorial_Perturbation.ipynb)

1. Run `uv sync --locked --extra scgpt` in the PertVC root. Download `args.json`, `vocab.json` and `best_model.pt` from the same whole-human release into one directory. [Official checkpoint listing](https://github.com/bowang-lab/scGPT#pretrained-scgpt-checkpoints) · [Tested checkpoint mirror](https://huggingface.co/wanglab/scGPT-human/tree/a24c237737a40f3720f75abb555489e9fe753be6)
2. Prepare H1 or Norman using the shared guide. Each targeted gene, including both members of a combination, must occur in the measured panel and scGPT vocabulary. For multi-cell-line training, append the additional `--source` flags. [Experiment setup](../README.md)
3. Train and predict in a fresh output directory.

   ```sh
   cohort=../runs/comparison/h1
   out=../runs/comparison/scgpt-h1
   uv run --locked --extra scgpt python -m reproduce.scgpt \
     --cohort "$cohort" --model-dir /path/to/scGPT-human --output "$out" \
     --epochs 15 --batch-size 32 --lr 0.0001 --seed 42
   ```

Training samples up to 1,536 genes per batch while retaining target tokens. Inference covers the measured vocabulary in blocks and includes the target flags in each block. To check the interface on a small cohort, use `--epochs 1 --batch-size 4 --panel-size 64 --max-seq-len 32` with at most 64 distinct target genes. The fit with the lowest validation expression MSE is saved in `model.pt`. The run also writes `settings.json` and `adata_pred.h5ad`. Use the shared scoring command for H1 or the three Norman subsets.
