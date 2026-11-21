"""Regression checks for group padding, sparse controls and gene identity."""

import unittest

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from pertvc.generate import generate_expression
from pertvc.train import TrainingModule


class GenerationTest(unittest.TestCase):
    def setUp(self):
        self.genes = ["A", "B", "C"]
        self.controls = ad.AnnData(
            sparse.csr_matrix(np.ones((5, 3), dtype=np.float32)),
            obs=pd.DataFrame(
                {"target_gene": ["non-targeting"] * 5, "cell_type": ["sample"] * 5},
                index=[f"cell-{i}" for i in range(5)],
            ),
            var=pd.DataFrame(index=self.genes),
        )
        self.controls.obsm["X_state"] = np.ones((5, 8), dtype=np.float32)
        self.module = TrainingModule(
            8, 2, 3, 4, 8, 8, 1e-4, gene_names=self.genes
        ).eval()
        self.features = {"A": torch.ones(2), "B": -torch.ones(2)}

    def test_padding_is_trimmed_and_observed_controls_are_preserved(self):
        result = generate_expression(
            self.module, self.controls, self.features, ["A", "B"]
        )
        self.assertEqual(result.shape, (15, 3))
        self.assertTrue(result.obs_names.is_unique)
        self.assertEqual(list(result.var_names), self.genes)
        for label in ["A", "B", "non-targeting"]:
            rows = result[result.obs.target_gene == label]
            self.assertEqual(
                list(rows.obs.source_control), list(self.controls.obs_names)
            )
        np.testing.assert_array_equal(result.X[:5].toarray(), self.controls.X.toarray())

    def test_gene_order_and_missing_features(self):
        with self.assertRaisesRegex(ValueError, "gene names and order"):
            generate_expression(
                self.module, self.controls[:, ::-1], self.features, ["A"]
            )
        with self.assertRaisesRegex(ValueError, "Missing perturbation features"):
            generate_expression(self.module, self.controls, self.features, ["unknown"])
