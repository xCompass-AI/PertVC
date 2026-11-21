"""Train the VCCompass hhx final configuration on prepared AnnData inputs."""

import argparse
import json
import math
import os
from importlib.metadata import version
from pathlib import Path

import lightning.pytorch as pl
import torch
from cell_load.data_modules import PerturbationDataModule
from geomloss import SamplesLoss
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from .callbacks.evaluation import ExpressionEvaluation
from .metrics.pds import ValidationPDS
from .models import ConditionalGeneLoss, PertVC


class TrainingModule(pl.LightningModule):
    def __init__(
        self,
        embedding_dim,
        pert_dim,
        genes,
        cells,
        hidden_dim,
        decoder_width,
        lr,
        preset="hhx-final",
        backbone="unet",
        gene_names=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = PertVC(
            embedding_dim,
            pert_dim,
            genes,
            cells,
            hidden_dim,
            decoder_width,
            preset,
            backbone,
        )
        self.embedding_loss = SamplesLoss(loss="energy", blur=0.05)
        self.gene_loss = ConditionalGeneLoss(self.model.channels)
        self.pds = ValidationPDS(gene_names) if gene_names is not None else None

    def _loss(self, batch, stage):
        cells = self.model.cells
        control = batch["ctrl_cell_emb"].reshape(-1, cells, self.hparams.embedding_dim)
        perturbation = batch["pert_emb"].reshape(-1, cells, self.hparams.pert_dim)
        latent, decoded = self.model(control, perturbation)
        target = batch["pert_cell_emb"].reshape_as(latent)
        embedding = self.embedding_loss(latent, target).nanmean()
        gene_shape = (control.size(0), cells, self.model.genes)
        sign, magnitude = self.gene_loss(
            decoded,
            batch["ctrl_cell_counts"].reshape(gene_shape),
            batch["pert_cell_counts"].reshape(gene_shape),
        )
        total = embedding + 10 * sign + magnitude
        self.log_dict(
            {
                f"{stage}/embedding": embedding,
                f"{stage}/sign": sign,
                f"{stage}/magnitude": magnitude,
                f"{stage}/loss": total,
            },
            batch_size=control.size(0),
        )
        if stage == "val" and self.pds is not None:
            predicted = self.model.expression(
                decoded, batch["ctrl_cell_counts"].reshape(gene_shape)
            )
            self.pds.update(
                predicted.flatten(0, 1),
                batch["pert_cell_counts"],
                batch["pert_name"],
                batch["cell_type"],
            )
        return total

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._loss(batch, "val")

    def on_validation_epoch_end(self):
        if self.pds is None:
            return
        scores = self.pds.compute()
        if scores:
            self.log("val/pds", sum(scores.values()) / len(scores))
            self.log_dict(
                {f"val/pds/{cell_type}": score for cell_type, score in scores.items()}
            )
        self.pds.groups.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        steps = self.trainer.max_steps
        warmup = min(int(0.05 * steps), 2000)

        def scale(step):
            if step < warmup:
                return step / warmup
            progress = (step - warmup) / (steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=Path, required=True, help="cell-load dataset and split TOML"
    )
    parser.add_argument(
        "--pert-features", type=Path, required=True, help="Torch feature dictionary"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for this run"
    )
    parser.add_argument(
        "--preset", choices=["hhx-final", "new-baseline"], default="hhx-final"
    )
    parser.add_argument("--backbone", choices=["unet", "llama"], default="unet")
    parser.add_argument(
        "--val-every",
        type=int,
        default=2000,
        help="steps between full validation passes",
    )
    parser.add_argument(
        "--validation-metrics",
        choices=["pds", "metrics", "full"],
        default="pds",
        help="Add expression metrics (metrics) and reference DRF (full) to PDS",
    )
    parser.add_argument("--metric-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=16, help="groups per batch")
    parser.add_argument(
        "--cells", type=int, default=128, help="cells per group (multiple of four)"
    )
    parser.add_argument("--hidden-dim", type=int, default=696)
    parser.add_argument(
        "--decoder-width",
        type=int,
        default=None,
        help="hhx-final decoder width (default 2058)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if args.preset == "new-baseline" and args.decoder_width is not None:
        parser.error(
            "--decoder-width applies to hhx-final; the new-baseline widths are 1024, 1024, 512"
        )
    if args.backbone == "llama" and args.hidden_dim % 24:
        parser.error("--hidden-dim must be divisible by 24 for the Llama backbone")
    if args.metric_threads < 1:
        parser.error("--metric-threads must be positive")
    if args.val_every < 1:
        parser.error("--val-every must be positive")
    decoder_width = 2058 if args.decoder_width is None else args.decoder_width
    if not args.split.is_file() or not args.pert_features.is_file():
        parser.error("--split and --pert-features must point to existing files")
    if args.output.exists():
        parser.error("--output must be a new run directory")
    if (
        min(args.batch_size, args.max_steps, decoder_width) < 1
        or args.workers < 0
        or args.lr <= 0
    ):
        parser.error(
            "invalid batch size, step count, decoder width, worker count, or learning rate"
        )
    if args.cells < 4 or args.cells % 4 or args.hidden_dim < 4:
        parser.error(
            "--cells must be a positive multiple of four and --hidden-dim at least four"
        )

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("medium")
    pl.seed_everything(args.seed, workers=True)
    data = PerturbationDataModule(
        toml_config_path=str(args.split.resolve()),
        perturbation_features_file=str(args.pert_features.resolve()),
        pert_col="target_gene",
        batch_col="batch_var",
        cell_type_key="cell_type",
        control_pert="non-targeting",
        embed_key="X_state",
        output_space="all",
        cell_sentence_len=args.cells,
        batch_size=args.batch_size,
        num_workers=args.workers,
        random_seed=args.seed,
        store_raw_basal=True,
        barcode=True,
    )
    data.setup("fit")
    if not data.train_datasets:
        parser.error("no training cells loaded; check dataset paths and split names")
    if args.validation_metrics != "pds" and not data.val_datasets:
        parser.error("Expression evaluation requires a validation split")
    dims = data.get_var_dims()
    # A decoder channel must refer to the same gene in every source file.
    seen = set()
    for subset in (*data.train_datasets, *data.val_datasets, *data.test_datasets):
        dataset = subset.dataset
        if dataset.h5_path in seen:
            continue
        seen.add(dataset.h5_path)
        if dataset.get_gene_names(output_space="all") != dims["gene_names"]:
            parser.error(f"inconsistent gene names or ordering in {dataset.h5_path}")
        if dataset.get_dim_for_obsm("X_state") != dims["input_dim"]:
            parser.error(f"inconsistent X_state embedding width in {dataset.h5_path}")
    model = TrainingModule(
        dims["input_dim"],
        dims["pert_dim"],
        dims["gene_dim"],
        args.cells,
        args.hidden_dim,
        decoder_width,
        args.lr,
        args.preset,
        args.backbone,
        dims["gene_names"],
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "split.toml").write_bytes(args.split.read_bytes())
    metadata = {
        "arguments": vars(args),
        "genes": list(dims["gene_names"]),
        "packages": {
            name: version(name)
            for name in ("torch", "lightning", "geomloss", "cell-load", "transformers")
        },
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints",
        every_n_train_steps=5000,
        save_top_k=-1,
        filename="step-{step}",
        auto_insert_metric_name=False,
    )
    # cell-load falls back to test cells when no validation split exists.
    validation = data.val_dataloader() if data.val_datasets else None
    callbacks = [checkpoint]
    if args.validation_metrics != "pds":
        callbacks.append(
            ExpressionEvaluation(
                data.val_datasets,
                args.pert_features,
                output / "validation",
                args.validation_metrics,
                args.metric_threads,
                args.seed,
            )
        )
    trainer = pl.Trainer(
        default_root_dir=output,
        accelerator="auto",
        devices=1,
        deterministic=True,
        max_steps=args.max_steps,
        gradient_clip_val=10,
        check_val_every_n_epoch=None,
        val_check_interval=args.val_every,
        limit_val_batches=1.0 if validation is not None else 0,
        logger=CSVLogger(str(output), name="logs"),
        callbacks=callbacks,
        log_every_n_steps=min(50, args.max_steps),
    )
    trainer.fit(
        model, train_dataloaders=data.train_dataloader(), val_dataloaders=validation
    )
    trainer.save_checkpoint(output / "final.ckpt")


if __name__ == "__main__":
    main()
