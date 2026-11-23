"""Align gene embeddings to perturbation targets and concatenate selected sources."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import pandas as pd
import torch
from anndata.io import read_elem
from safetensors import safe_open

from .generate import CONTROL


def target_names(h5ads, extra):
    names = set(extra)
    for path in h5ads:
        with h5py.File(path, "r") as handle:
            labels = pd.Index(read_elem(handle["obs/target_gene"])).unique()
        if labels.hasnans or any(not isinstance(g, str) or not g for g in labels):
            raise ValueError(f"{path}: target_gene contains missing or invalid labels")
        names.update(labels)
    names.discard(CONTROL)
    if not names:
        raise ValueError("Provide at least one non-control perturbation target")
    return sorted(names)


def load_rows(path, targets):
    if path.suffix == ".pt":
        mapping = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(mapping, dict):
            raise ValueError(f"{path}: expected a gene-to-vector dictionary")
        return {gene: mapping[gene] for gene in targets if gene in mapping}
    if path.suffix != ".safetensors":
        raise ValueError(f"{path}: expected .pt or .safetensors")

    with safe_open(path, framework="pt", device="cpu") as handle:
        genes = json.loads((handle.metadata() or {}).get("genes", "null"))
        matrix = handle.get_slice("embeddings")
        shape = matrix.get_shape()
        if (
            not isinstance(genes, list)
            or any(not isinstance(g, str) for g in genes)
            or len(shape) != 2
            or len(genes) != shape[0]
            or len(set(genes)) != len(genes)
        ):
            raise ValueError(f"{path}: expected one unique gene label per matrix row")
        index = {gene: i for i, gene in enumerate(genes)}
        return {gene: matrix[index[gene]] for gene in targets if gene in index}


def prepare_features(sources, targets, missing):
    targets = sorted(set(targets) - {CONTROL})
    if not targets or not sources:
        raise ValueError("Provide at least one target and one source")
    if len({p.resolve().with_suffix("") for p in sources}) != len(sources):
        raise ValueError("Select each source only once, including alternative formats")

    blocks = {gene: [] for gene in targets}
    absent_everywhere = set(targets)
    layout = []
    offset = 0
    for path in sources:
        rows = load_rows(path, targets)
        absent = sorted(set(targets) - rows.keys())
        if not rows or (absent and missing == "error"):
            raise ValueError(
                f"{path}: missing {len(absent)} target(s): {', '.join(absent[:20])}"
            )
        width = None
        for gene, row in rows.items():
            if not isinstance(row, torch.Tensor) or row.ndim != 1 or not row.numel():
                raise ValueError(f"{path}: expected a nonempty vector for {gene}")
            if width is None:
                width = row.numel()
            row = row.to(dtype=torch.float32)
            if row.numel() != width or not torch.isfinite(row).all():
                raise ValueError(
                    f"{path}: invalid width or non-finite values for {gene}"
                )
            # Legacy files store short vector views into much larger storages.
            blocks[gene].append(row.clone())
        for gene in absent:
            blocks[gene].append(torch.zeros(width, dtype=torch.float32))
        absent_everywhere.difference_update(rows)
        layout.append(
            {
                "source": str(path.resolve()),
                "start": offset,
                "stop": offset + width,
                "covered": len(rows),
                "missing": absent,
            }
        )
        offset += width
    if absent_everywhere:
        raise ValueError(f"No source covers: {', '.join(sorted(absent_everywhere))}")

    features = {gene: torch.cat(parts) for gene, parts in blocks.items()}
    features[CONTROL] = torch.zeros(offset, dtype=torch.float32)
    return features, {
        "width": offset,
        "targets": len(targets),
        "missing_policy": missing,
        "sources": layout,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        required=True,
        help="Embedding files in concatenation order",
    )
    parser.add_argument(
        "--h5ad",
        type=Path,
        nargs="+",
        default=[],
        help="Collect observed target_gene labels from these datasets",
    )
    parser.add_argument(
        "--targets", nargs="+", default=[], help="Additional gene symbols"
    )
    parser.add_argument("--missing", choices=["error", "zero"], default="error")
    parser.add_argument(
        "--output", type=Path, required=True, help="New feature directory"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    try:
        targets = target_names(args.h5ad, args.targets)
        features, manifest = prepare_features(args.sources, targets, args.missing)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        torch.save(features, staging / "features.pt")
        (staging / "layout.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(args.output)
    print(
        f"{args.output / 'features.pt'}: {len(targets)} targets, {manifest['width']} features"
    )


if __name__ == "__main__":
    main()
