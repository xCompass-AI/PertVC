"""Small CPU checks for the H1 fit, checkpoint and prediction workflow."""

import json
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from notebooks.figure2.figure2c import main, validate_split
from notebooks.figure2.h1_models import training_pairs
from reproduce.utils.expression import CONTROL


class Figure2cTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.cohort = self.path / "H1"
        self.cohort.mkdir()
        self.genes = [f"G{i:03d}" for i in range(300)]
        self.split = {"train": self.genes[:150], "val": [], "test": self.genes[150:]}
        self.manifest = self.cohort / "targets.json"
        self.manifest.write_text(json.dumps(self.split))

    def fixture(self):
        # Test expression is deliberately far from every training value.
        for name, targets, controls in [
            ("train", self.split["train"], 8),
            ("test", self.split["test"], 4),
        ]:
            labels = targets + [CONTROL] * controls
            obs = pd.DataFrame(
                {"cell_type": "ARC_H1", "target_gene": labels},
                index=[f"{name}-{i}" for i in range(len(labels))],
            )
            x = np.full((len(labels), len(self.genes)), 2, dtype=np.float32)
            x[obs.target_gene.isin(self.split["test"])] = 25
            x[-controls:] = 0.125
            ad.AnnData(
                sparse.csr_matrix(x),
                obs=obs,
                var=pd.DataFrame(index=self.genes),
                obsm={"X_state": x[:, :3].copy()},
            ).write_h5ad(self.cohort / f"{name}.h5ad")

    def test_reload_without_training_file(self):
        self.fixture()
        options = [
            "--data",
            str(self.path),
            "--out",
            str(self.path / "run"),
            "--device",
            "cpu",
            "--methods",
            "ContextMean",
        ]
        main(["train", *options])
        weights = self.path / "run/weights/ContextMean/context_means.tsv"
        self.assertTrue(weights.is_file())
        (self.cohort / "train.h5ad").rename(self.path / "unused.h5ad")
        main(["predict", *options])
        pred = ad.read_h5ad(self.path / "run/predictions/ContextMean/adata_pred.h5ad")
        np.testing.assert_allclose(pred.X[:150], 2, rtol=1e-5)
        np.testing.assert_allclose(pred.X[150:], 0.125)
        weights.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
            main(["train", *options])

    def test_one_thousand_global_steps(self):
        rows, pairs, rng = training_pairs(
            np.arange(5000), np.arange(5000, 5020), "scFoundation"
        )
        self.assertEqual(rows.reshape(-1, 2, 2).shape, (1000, 2, 2))
        self.assertEqual(len(np.unique(rows)), 4000)
        self.assertTrue((pairs >= 5000).all())
        self.assertEqual(
            rng.bit_generator.state,
            training_pairs(np.arange(5000), np.arange(5000, 5020), "scFoundation")[
                2
            ].bit_generator.state,
        )

    def test_reject_overlap(self):
        self.split["test"][0] = self.genes[0]
        self.manifest.write_text(json.dumps(self.split))
        with self.assertRaises(ValueError):
            validate_split(self.manifest)

    def test_native_download(self):
        import hashlib
        import sys
        import tomllib
        from unittest.mock import Mock, patch

        self.fixture()
        (self.cohort / "summary.json").write_text("{}")
        (self.cohort / "targets.tsv").write_text("gene\\tsplit")
        (self.path / "features.pt").write_bytes(b"feature fixture")
        files = [*self.cohort.iterdir(), self.path / "features.pt"]
        (self.path / "SHA256SUMS").write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(self.path)}\n"
                for p in files
            )
        )
        hub = Mock()
        hub.snapshot_download.return_value = str(self.path)
        dest = self.path / "downloaded"
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            main(["download", "--data", str(dest)])
            self.assertFalse((dest / "H1/targets.tsv").exists())
            cfg = tomllib.loads((dest / "H1/split.toml").read_text())
            self.assertEqual(Path(cfg["datasets"]["full"]), dest / "H1/train.h5ad")
            self.assertEqual(cfg["fewshot"]["full.ARC_H1"]["test"], self.split["test"])
            self.assertEqual(
                {p.name for p in (dest / "H1").glob("*.h5ad")},
                {"train.h5ad", "test.h5ad"},
            )
            (self.cohort / "test.h5ad").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                main(["download", "--data", str(self.path / "incomplete")])

    def test_two_rank_command(self):
        from types import SimpleNamespace

        from notebooks.figure2.figure2c import command

        args = SimpleNamespace(
            data=self.path, assets=self.path, out=self.path, device="cuda", workers=0
        )
        train = command(args, "_train", "scFoundation", self.path)
        predict = command(args, "_predict", "scFoundation", self.path)
        for args in (train, predict):
            self.assertIn("notebooks.figure2.figure2c", args)
        self.assertIn("--nproc-per-node=2", train)
        self.assertIn("torch.distributed.run", train)
        self.assertNotIn("torch.distributed.run", predict)
