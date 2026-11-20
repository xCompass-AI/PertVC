"""Inference with Arc's STATE SE-600M expression tokenizer and pretrained encoder."""

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from state.emb.data.loader import FilteredGenesCounts, VCIDatasetSentenceCollator
from state.emb.inference import Inference
from state.emb.utils import get_precision_config
from torch.utils.data import DataLoader


class LogExpressionCollator(VCIDatasetSentenceCollator):
    """Use STATE's inference tokenizer on an explicitly log-transformed block."""

    def is_raw_integer_counts(self, counts):
        # The immediately preceding Scanpy step guarantees log1p input, even
        # when a non-default target_sum exceeds the tokenizer's heuristic.
        return False


class StateEncoder:
    """Load one SE checkpoint and reuse it across expression blocks and files."""

    def __init__(self, folder: Path, checkpoint: Path, batch_size: int):
        config = OmegaConf.load(folder / "config.yaml")
        self.batch_size = batch_size
        self.config = config
        # STATE uses the protein vectors to map gene symbols into its vocabulary.
        # The config, vectors, and checkpoint must belong to the same SE release.
        self.proteins = torch.load(
            folder / "protein_embeddings.pt", map_location="cpu", weights_only=False
        )
        self.inference = Inference(cfg=config, protein_embeds=self.proteins)
        self.inference.load_model(str(checkpoint))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.inference.model.to(device).eval()
        self.precision = get_precision_config(device_type=device)

    def encode(self, block):
        """Return one embedding per input cell, in the order of block.obs."""
        # Preserve the full reference axis in X. The tokenizer uses a separate
        # mask for genes with a known protein embedding.
        dataset = FilteredGenesCounts(
            self.config,
            adata=block,
            adata_name="aligned",
            protein_embeds=self.proteins,
            gene_column="gene_name",
        )
        collator = LogExpressionCollator(
            self.config,
            valid_gene_mask=dataset.valid_gene_index,
            ds_emb_mapping_inference=dataset.ds_emb_map,
            is_train=False,
            precision=self.precision,
        )
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, collate_fn=collator
        )
        # STATE returns two vectors per cell. Join features within a batch
        # before joining batches along the observation axis.
        batches = [
            np.concatenate([cell, dataset_embedding], axis=1)
            for cell, dataset_embedding in self.inference.encode(loader)
        ]
        result = np.concatenate(batches, axis=0)
        if result.shape[0] != block.n_obs or not np.isfinite(result).all():
            raise ValueError("STATE returned missing rows or non-finite embeddings")
        return result
