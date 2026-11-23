"""Keep perturbation features aligned by gene across files and training recipes."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import pandas as pd
import torch
from safetensors.torch import save_file

from pertvc.gene_embeddings import prepare_features, target_names


class GeneEmbeddingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.first = self.root / "first.pt"
        self.second = self.root / "second.safetensors"
        torch.save(
            {"A": torch.tensor([1.0, 2]), "B": torch.tensor([3.0, 4])}, self.first
        )
        save_file(
            {"embeddings": torch.tensor([[6.0], [5.0]])},
            self.second,
            metadata={"genes": json.dumps(["B", "A"])},
        )

    def test_ordered_alignment_across_formats(self):
        path = self.root / "cells.h5ad"
        obs = pd.DataFrame(
            {
                "target_gene": pd.Categorical(
                    ["B", "A", "non-targeting"],
                    categories=["unused", "A", "B", "non-targeting"],
                )
            },
            index=["1", "2", "3"],
        )
        ad.AnnData(obs=obs).write_h5ad(path)
        targets = target_names([path], ["B"])
        self.assertEqual(targets, ["A", "B"])
        for paths, expected in [
            ([self.first, self.second], [1.0, 2.0, 5.0]),
            ([self.second, self.first], [5.0, 1.0, 2.0]),
        ]:
            features, manifest = prepare_features(paths, targets, "error")
            self.assertEqual(features["A"].tolist(), expected)
            self.assertEqual(features["non-targeting"].tolist(), [0.0, 0.0, 0.0])
            self.assertEqual(manifest["width"], 3)
            self.assertEqual(manifest["sources"][1]["stop"], 3)

    def test_missing_blocks_and_unknown_genes(self):
        torch.save({"A": torch.tensor([2.0])}, self.first)
        with self.assertRaisesRegex(ValueError, "missing.*B"):
            prepare_features([self.first, self.second], ["A", "B"], "error")
        features, manifest = prepare_features(
            [self.first, self.second], ["A", "B"], "zero"
        )
        self.assertEqual(features["B"].tolist(), [0.0, 6.0])
        self.assertEqual(manifest["sources"][0]["missing"], ["B"])
        with self.assertRaisesRegex(ValueError, "No source covers: C"):
            prepare_features([self.first], ["A", "C"], "zero")

    def test_reject_invalid_values_and_duplicate_source(self):
        with self.assertRaisesRegex(ValueError, "only once"):
            prepare_features([self.first, self.first], ["A"], "error")
        torch.save({"A": torch.tensor([float("nan")])}, self.first)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            prepare_features([self.first], ["A"], "error")
