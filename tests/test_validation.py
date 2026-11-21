"""Keep validation replicate counts independent of sampler padding."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from pertvc.metrics.validation import score_cohort


class ValidationTest(unittest.TestCase):
    def test_drf_requires_distinct_held_out_cells(self):
        labels = ["non-targeting"] * 4 + ["A"] * 4 + ["B"] * 4
        obs = pd.DataFrame(
            {"target_gene": labels, "cell_type": ["example"] * len(labels)},
            index=[f"cell-{i}" for i in range(len(labels))],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.h5ad"
            ad.AnnData(np.ones((len(obs), 3), np.float32), obs=obs).write_h5ad(source)
            # Each target has four cells in the source but just two distinct
            # validation cells. Repeated sampler indices cannot fill a DRF split.
            subset = SimpleNamespace(
                dataset=SimpleNamespace(h5_path=source),
                indices=[0, 1, 4, 5, 4, 5, 8, 9, 8, 9],
            )
            with self.assertRaisesRegex(ValueError, "4 unique cells per target"):
                score_cohort(
                    None,
                    subset,
                    {},
                    root / "scores",
                    root / "reference",
                    mode="full",
                    threads=1,
                    seed=42,
                )
            self.assertFalse((root / "scores").exists())
