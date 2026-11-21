"""Generate perturbation responses from observed non-targeting cells."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

CONTROL = "non-targeting"


def gene_panel(adata):
    return list(map(str, adata.var.get("gene_name", adata.var_names)))


@torch.inference_mode()
def generate_expression(module, controls, features, targets):
    """Predict one response per input control and target within a single cell type."""
    model = module.model
    device = next(model.parameters()).device
    genes = gene_panel(controls)
    if genes != list(module.hparams.gene_names) or len(set(genes)) != len(genes):
        raise ValueError("Control gene names and order must match the checkpoint")
    if controls.n_obs == 0 or not (controls.obs["target_gene"] == CONTROL).all():
        raise ValueError("Generation requires observed non-targeting cells")
    if controls.obs["cell_type"].nunique(dropna=False) != 1:
        raise ValueError("Generate each cell type separately")
    embeddings = np.asarray(controls.obsm["X_state"], dtype=np.float32)
    if embeddings.shape != (controls.n_obs, module.hparams.embedding_dim):
        raise ValueError("X_state width must match the checkpoint")
    if not targets or len(set(targets)) != len(targets) or CONTROL in targets:
        raise ValueError("Provide unique, non-control perturbation targets")

    # Include observed controls once so cell-eval can compute expression deltas.
    obs = controls.obs.copy()
    obs["source_control"] = controls.obs_names
    var = controls.var.copy()
    var.index = pd.Index(genes)
    parts = [ad.AnnData(controls.X.copy(), obs=obs.copy(), var=var)]
    for target in targets:
        if target not in features:
            raise ValueError(f"Missing perturbation features for {target}")
        vector = torch.as_tensor(
            features[target], dtype=torch.float32, device=device
        ).reshape(-1)
        if (
            vector.numel() != module.hparams.pert_dim
            or not torch.isfinite(vector).all()
        ):
            raise ValueError(f"Invalid perturbation features for {target}")
        expression = np.empty((controls.n_obs, len(genes)), dtype=np.float32)
        for start in range(0, controls.n_obs, model.cells):
            stop = min(start + model.cells, controls.n_obs)
            # Every backbone expects a fixed cell group. Cycle within the last
            # group and discard its padded predictions before writing results.
            indices = start + np.arange(model.cells) % (stop - start)
            raw = controls.X[indices]
            if sparse.issparse(raw):
                raw = raw.toarray()
            basal = torch.as_tensor(raw, dtype=torch.float32, device=device)[None]
            state = torch.from_numpy(embeddings[indices]).to(device)[None]
            _, decoded = model(state, vector.expand(1, model.cells, -1))
            prediction = model.expression(decoded, basal)[0, : stop - start]
            if not torch.isfinite(prediction).all():
                raise ValueError(f"Non-finite expression generated for {target}")
            expression[start:stop] = prediction.cpu().numpy()
        target_obs = obs.copy()
        target_obs["target_gene"] = target
        parts.append(ad.AnnData(expression, obs=target_obs, var=var))
    return ad.concat(parts, merge="same", index_unique="-")


def main():
    from .train import TrainingModule

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--input", required=True, type=Path, help="Prepared control or mixed H5AD"
    )
    parser.add_argument("--pert-features", required=True, type=Path)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new H5AD file")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    module = (
        TrainingModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
        .eval()
        .to(device)
    )
    features = torch.load(args.pert_features, map_location="cpu", weights_only=True)
    source = ad.read_h5ad(args.input, backed="r")
    try:
        selected = source.obs["target_gene"] == CONTROL
        if not selected.any() or source.obs.loc[selected, "cell_type"].isna().any():
            parser.error(
                "Input must contain non-targeting controls with cell_type labels"
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            chunks = []
            for i, cell_type in enumerate(
                source.obs.loc[selected, "cell_type"].unique()
            ):
                rows = np.flatnonzero(selected & (source.obs["cell_type"] == cell_type))
                result = generate_expression(
                    module, source[rows].to_memory(), features, args.targets
                )
                chunk = Path(tmp) / f"type-{i}.h5ad"
                result.write_h5ad(chunk)
                chunks.append(chunk)
            # Assemble on disk, then publish only a complete file at the destination.
            combined = chunks[0]
            if len(chunks) > 1:
                combined = Path(tmp) / "combined.h5ad"
                ad.experimental.concat_on_disk(
                    chunks, combined, merge="same", index_unique=":"
                )
            args.output.hardlink_to(combined)
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
