# Reproduce scFoundation + GEARS

The adapter loads the released scFoundation **gene** decoder as a frozen feature extractor and trains the authors' GEARS head in its cell-specific `v2` mode. It propagates decoder features over the training co-expression graph and target embeddings over the Gene Ontology graph. [Reference model and GEARS integration](https://github.com/biomap-research/scFoundation/tree/397631c495eddf9ad6644fc00c6ea8139e651245/GEARS)

1. Install dependencies and obtain the reference source, the released `models.ckpt`, and the GEARS gene-to-GO mapping. The vocabulary comes from the source checkout. Use a CUDA device for the released model. [Checkpoint](https://huggingface.co/genbio-ai/scFoundation/tree/cb434153a1acfacd215eefc956ea445f7cc39cc3)

   ```sh
   uv sync --locked --extra scfoundation
   git clone --filter=blob:none --sparse https://github.com/biomap-research/scFoundation ../upstream-scFoundation
   git -C ../upstream-scFoundation sparse-checkout set model GEARS/gears
   git -C ../upstream-scFoundation checkout 397631c495eddf9ad6644fc00c6ea8139e651245
   curl -fL https://dataverse.harvard.edu/api/access/datafile/6153417 -o ../gene2go_all.pkl
   ```

2. Prepare a log-normalized target cohort. Target symbols must have GO annotations. The modeled expression panel contains measured genes in the scFoundation vocabulary. Append source files for multi-cell-line training or use the Norman target cohort for double perturbations. [Cohorts and splits](../README.md)
3. Run training and inference.

   ```sh
   cohort=../runs/comparison/h1
   out=../runs/comparison/scfoundation-h1
   uv run --locked --extra scfoundation python -m reproduce.scfoundation \
     --cohort "$cohort" --foundation-repo ../upstream-scFoundation \
     --checkpoint /path/to/models.ckpt --gene2go ../gene2go_all.pkl \
     --epochs 20 --batch-size 2 --output "$out"
   ```

Inputs follow the release's pre-normalized single-cell mode with target resolution `t4`. Measured vocabulary genes are aligned to 19,264 positions, and missing positions are zero-filled. For a quick test, `--panel-size 64 --epochs 1` restricts both the decoder input genes and graph/output panel. The co-expression graph uses absolute training correlations above 0.4 and up to 21 neighbors. The perturbation graph uses GO Jaccard similarities above 0.1 with the same neighbor limit.

This cohort adapter fits the head with the GEARS perturbation-weighted fourth-power error and direction term (weight 0.1), using expressed genes and source-matched control means. It selects the epoch by validation expression MSE and exports full-panel predictions on the common reference axes. The saved `model.pt` contains the fitted head, feature projection, gene order and best epoch. Keep the original frozen checkpoint with it. Use `adata_pred.h5ad` and the shared scoring commands for comparison.
