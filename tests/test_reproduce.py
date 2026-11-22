"""Verify shared holdouts and expression export for the reference baselines."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from reproduce.prepare import main, write_predictions


class BaselineComparisonTest(unittest.TestCase):
    def test_shared_holdout_and_prediction_axes(self):
        labels = ["non-targeting", "A", "B", "C"] * 2
        obs = pd.DataFrame(
            {
                "target_gene": labels,
                "cell_type": ["T1"] * 4 + ["T2"] * 4,
                "batch_var": "b1",
            },
            index=[f"c{i}" for i in range(8)],
        )
        source = ad.AnnData(
            np.ones((8, 2), dtype=np.float32),
            obs=obs,
            var=pd.DataFrame(index=["g1", "g2"]),
        )
        source.obsm["X_state"] = np.zeros((8, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.h5ad"
            out = Path(tmp) / "cohort"
            source.write_h5ad(path)
            with patch(
                "sys.argv",
                [
                    "prepare",
                    "--input",
                    str(path),
                    "--cell-type",
                    "T1",
                    "--val",
                    "B",
                    "--test",
                    "C",
                    "--output",
                    str(out),
                ],
            ):
                main()
            self.assertEqual(
                json.loads((out / "targets.json").read_text()),
                {"train": ["A"], "val": ["B"], "test": ["C"]},
            )
            split = tomllib.loads((out / "split.toml").read_text())
            self.assertEqual(split["fewshot"]["full.T1"], {"val": ["B"], "test": ["C"]})
            ref = ad.read_h5ad(out / "adata_real.h5ad")
            self.assertEqual(list(ref.obs_names), ["c0", "c3"])
            values = np.array([[1, 1], [-0.2, 0.4]], dtype=np.float32)
            ref.obs_names = ref.obs_names.astype("string")
            dest = Path(tmp) / "pred.h5ad"
            write_predictions(values, ref, dest)
            pred = ad.read_h5ad(dest)
            self.assertTrue(pred.obs_names.equals(ref.obs_names))
            self.assertTrue(pred.var_names.equals(ref.var_names))
            np.testing.assert_array_equal(pred.X, np.maximum(values, 0))
            np.testing.assert_array_equal(pred.layers["raw_prediction"], values)
