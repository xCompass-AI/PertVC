"""Train the upstream STATE transition model and decode held-out gene expression."""

import argparse
import json
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import sparse
from state._cli._tx._train import run_tx_train

from ..utils.expression import CONTROL, write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--pert-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--cells", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--one-epoch", action="store_true", help="One final epoch without validation"
    )
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.cells, args.batch_size) < 1 or args.workers < 0:
        parser.error("Specify positive training dimensions and nonnegative workers")
    cohort, out = args.cohort.resolve(), args.output.resolve()
    features = args.pert_features.resolve(strict=True)
    vectors = torch.load(features, map_location="cpu", weights_only=True)
    targets = json.loads((cohort / "targets.json").read_text())
    missing = set(targets["train"] + targets["val"] + targets["test"]) - vectors.keys()
    if missing:
        parser.error(f"Missing perturbation features: {sorted(missing)}")
    out.mkdir(parents=True, exist_ok=False)
    # Load the pinned package's model and optimizer defaults. The run config
    # records all input-specific overrides, including the external feature map.
    configs = files("state") / "configs"
    cfg = OmegaConf.create(
        {
            "model": OmegaConf.load(configs / "model/state.yaml"),
            "data": OmegaConf.load(configs / "data/perturbation.yaml"),
            "training": OmegaConf.load(configs / "training/default.yaml"),
            "output_dir": str(out),
            "name": "model",
            "overwrite": False,
            "use_wandb": False,
            "wandb": {"project": "state", "entity": None, "local_wandb_dir": str(out)},
        }
    )
    cfg.data.kwargs.update(
        {
            "toml_config_path": str(cohort / "split.toml"),
            "embed_key": "X_state",
            "output_space": "all",
            "pert_col": "target_gene",
            "batch_col": "batch_var",
            "control_pert": CONTROL,
            "perturbation_features_file": str(features),
            "num_workers": args.workers,
            "random_seed": args.seed,
        }
    )
    cfg.model.kwargs.cell_set_len = args.cells
    cfg.training.update(
        {
            "max_steps": args.steps,
            "batch_size": args.batch_size,
            "train_seed": args.seed,
            "val_freq": min(args.steps, 2000),
            "use_mfu": False,
            "wandb_track": False,
        }
    )
    if args.one_epoch:
        if targets["val"]:
            parser.error("--one-epoch expects the pooled H1 holdout")
        train_epoch(cfg)
    else:
        run_tx_train(cfg)
    if args.train_only:
        return
    predict_state(cohort, out / "model", features, out, args.seed)


def train_epoch(cfg):
    """Restrict the upstream step-based trainer to one epoch in this process."""
    from unittest.mock import patch

    import lightning.pytorch as pl
    from state.tx import utils

    cfg.training.update({"max_steps": -1, "max_epochs": 1, "val_freq": 2000})
    original = pl.Trainer.__init__

    def init(self, *args, **kwargs):
        kwargs.update(
            max_epochs=1, max_steps=-1, limit_val_batches=0, num_sanity_val_steps=0
        )
        original(self, *args, **kwargs)

    def callbacks(output_dir, name, val_freq, *args, **kwargs):
        return [
            pl.callbacks.ModelCheckpoint(
                dirpath=str(Path(output_dir) / name / "checkpoints"),
                monitor=None,
                save_top_k=0,
                save_last=True,
                every_n_train_steps=val_freq,
            )
        ]

    with (
        patch.object(pl.Trainer, "__init__", init),
        patch.object(utils, "get_checkpoint_callbacks", callbacks),
    ):
        run_tx_train(cfg)


def predict_state(
    cohort, model_dir, features, out, seed, *, reference_file="adata_real.h5ad"
):
    targets = json.loads((cohort / "targets.json").read_text())
    vectors = torch.load(features, map_location="cpu", weights_only=True)
    saved = torch.load(
        model_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=True
    )
    for target in targets["test"]:
        if target not in saved or not torch.equal(saved[target], vectors[target]):
            raise ValueError(f"STATE inference feature map differs for {target}")
    reference = ad.read_h5ad(cohort / reference_file)
    controls = reference.obs.target_gene == CONTROL
    # Simulate from observed controls. Fill treated input rows with sampled
    # controls so observed post-perturbation expression cannot enter inference.
    rows = np.arange(reference.n_obs)
    rows[~controls] = np.random.default_rng(seed).choice(
        rows[controls], size=(~controls).sum()
    )
    query = ad.AnnData(
        reference.X[rows],
        obs=reference.obs.copy(),
        var=reference.var.copy(),
        obsm={"X_state": reference.obsm["X_state"][rows]},
    )
    with TemporaryDirectory(dir=out) as tmp:
        input_path, pred_path = Path(tmp) / "query.h5ad", Path(tmp) / "pred.h5ad"
        query.write_h5ad(input_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "state",
                "tx",
                "infer",
                "--model-dir",
                str(model_dir),
                "--adata",
                str(input_path),
                "--output",
                str(pred_path),
                "--embed-key",
                "X_state",
                "--celltype-col",
                "cell_type",
                "--pert-col",
                "target_gene",
                "--batch-col",
                "batch_var",
                "--control-pert",
                CONTROL,
                "--seed",
                str(seed),
            ],
            check=True,
        )
        pred = ad.read_h5ad(pred_path)
    if not pred.obs_names.equals(reference.obs_names) or not pred.var_names.equals(
        reference.var_names
    ):
        raise ValueError("STATE inference changed the reference axes")
    x = pred.X.toarray() if sparse.issparse(pred.X) else np.asarray(pred.X)
    x[controls] = reference.X[controls.to_numpy()].toarray()
    write_predictions(x, reference, out / "adata_pred.h5ad")


if __name__ == "__main__":
    main()
