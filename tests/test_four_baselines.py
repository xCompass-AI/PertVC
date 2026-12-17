"""Regression checks for Fig. 2 splits, training-only means and combo subsets."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from reproduce.contextmean.run import main as contextmean
from reproduce.utils.benchmark import Benchmark
from reproduce.utils.combinations import main as combinations
from reproduce.utils.expression import CONTROL
from reproduce.utils.mean_effects import predict_mean_effects


class BenchmarkTest(unittest.TestCase):
    def test_single_multi_context_and_combination_holdouts(self):
        train = ["A", "B", "A+C"]
        tests = ["C+D", "A+D", "A+B"]
        labels = [CONTROL, "A", "A", "B", "A+C", "D", *tests]
        values = [
            [8, 2],
            [1, 0],
            [3, 4],
            [2, 2],
            [6, 2],
            [800, 800],
            [999, 999],
            [999, 999],
            [999, 999],
        ]
        a = ad.AnnData(
            sparse.csr_matrix(values, dtype=np.float32),
            obs=pd.DataFrame(
                {"target_gene": labels, "cell_type": "H1"},
                index=[f"c{i}" for i in range(len(labels))],
            ),
            var=pd.DataFrame(index=["g0", "g1"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a.write_h5ad(root / "cohort.h5ad")
            ref = a[a.obs.target_gene.isin([CONTROL, *tests])].copy()
            ref.write_h5ad(root / "adata_real.h5ad")
            (root / "targets.json").write_text(
                json.dumps({"train": train, "val": ["D"], "test": tests})
            )
            source = a[[0, -1]].copy()
            source.obs["cell_type"] = "K562"
            source.X = sparse.csr_matrix([[5, 12], [7, 8]], dtype=np.float32)
            source.write_h5ad(root / "source.h5ad")
            data = Benchmark(root, [root / "source.h5ad"])
            self.assertTrue(
                (
                    data.fit[data.fit.obs.target_gene == "A+B"].obs.cell_type == "K562"
                ).all()
            )
            self.assertEqual(sum(data.labels[data.train] == "A+B"), 1)
            for args in [[], ["--source", str(root / "source.h5ad")]]:
                out = root / ("multi" if args else "single")
                with patch(
                    "sys.argv",
                    ["contextmean", "--cohort", str(root), "--output", str(out), *args],
                ):
                    contextmean()
                pred = ad.read_h5ad(out / "adata_pred.h5ad")
                np.testing.assert_array_equal(pred.X, [[8, 2], [3, 2], [3, 2], [3, 2]])
                self.assertTrue(pred.obs_names.equals(ref.obs_names))
            for name, sources, expected in [
                ("additive", [], [[8, 2], [8, 2], [2, 2], [0, 2]]),
                (
                    "perturbmean",
                    [root / "source.h5ad"],
                    [[8, 2], [8, 2], [8, 2], [10, 0]],
                ),
            ]:
                dest = root / name
                predict_mean_effects(
                    Namespace(cohort=root, source=sources, output=dest),
                    additive=name == "additive",
                )
                pred = ad.read_h5ad(dest / "adata_pred.h5ad")
                np.testing.assert_array_equal(pred.X, expected)
                self.assertEqual(
                    json.loads((dest / "missing_effects.json").read_text())["A+B"], []
                )
            with patch(
                "sys.argv",
                [
                    "combinations",
                    "--cohort",
                    str(root),
                    "--pred",
                    str(out / "adata_pred.h5ad"),
                    "--output",
                    str(root / "pairs"),
                ],
            ):
                combinations()
            for i, name in enumerate(tests):
                subset = root / "pairs" / f"cmbs{i}"
                expected = [CONTROL, name]
                for file in ["adata_real.h5ad", "adata_pred.h5ad"]:
                    self.assertEqual(
                        ad.read_h5ad(subset / file).obs.target_gene.tolist(), expected
                    )
