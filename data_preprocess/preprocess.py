"""Align raw H5AD counts, normalize, log-transform, and compute STATE embeddings."""

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from normalize_log1p import normalize_log1p
from state_embeddings import StateEncoder


def gene_mapping(source, target, gene_column):
    """Build the sparse source-gene by reference-gene map and its output annotations.

    Each matched source column contributes one unit to its reference column.
    Multiplying counts by this matrix sums repeated symbols and leaves an empty
    reference column at zero. The CSV order defines the decoder's gene axis.
    """
    if gene_column:
        candidates = {gene_column: source.var[gene_column]}
    else:
        candidates = {"var_names": source.var_names}
        for key in (
            "gene_name",
            "gene_symbol",
            "gene_symbols",
            "feature_name",
            "symbol",
        ):
            if key in source.var:
                candidates[key] = source.var[key]
    # Count distinct reference genes so duplicated symbols cannot inflate a
    # candidate's coverage. A tie follows insertion order (var_names first).
    indices = {key: target.get_indexer(values) for key, values in candidates.items()}
    key = max(
        indices, key=lambda name: np.unique(indices[name][indices[name] >= 0]).size
    )
    dest = indices[key]
    # get_indexer returns -1 for a symbol absent from the reference.
    rows = np.flatnonzero(dest >= 0)
    matched = np.unique(dest[rows])
    if not len(matched):
        raise ValueError(
            f"No gene symbols match the reference (checked {list(candidates)})"
        )
    projection = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, dest[rows])),
        shape=(source.n_vars, len(target)),
    )
    var = pd.DataFrame(
        {
            "gene_name": target.tolist(),
            "source_columns": np.bincount(dest[rows], minlength=len(target)),
        },
        index=target,
    )
    return projection, var, key, len(matched)


def count_block(matrix, indices):
    """Read sorted row positions from backed X and return validated float32 CSR counts."""
    # A slice issues one range read for a contiguous block. Sampling a large
    # file can span millions of rows, so read only the requested rows below.
    if indices[-1] - indices[0] + 1 == len(indices):
        raw = matrix[indices[0] : indices[-1] + 1]
    else:
        # Read only sampled rows from dense or backed sparse matrices.
        raw = sp.vstack(
            [sp.csr_matrix(matrix[i : i + 1]) for i in indices], format="csr"
        )
    counts = sp.csr_matrix(raw, dtype=np.float32)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("X must contain finite, nonnegative raw counts")
    if not np.equal(counts.data, np.floor(counts.data)).all():
        raise ValueError("X contains noninteger values; provide the raw count matrix")
    return counts


def process(path, dest, target, encoder, args):
    """Prepare one source file, keeping expression and inference memory bounded by chunk size."""
    source = ad.read_h5ad(path, backed="r")
    try:
        n = source.n_obs
        if not n:
            raise ValueError(f"Empty input: {path}")
        rows = (
            np.linspace(0, n - 1, min(args.sample_cells, n), dtype=np.int64)
            if args.sample_cells
            else np.arange(n)
        )
        projection, var, key, matched = gene_mapping(source, target, args.gene_column)
        obs = source.obs.iloc[rows].copy()
        settings = dict(
            source_file=path.name,
            source_cells=n,
            source_genes=source.n_vars,
            matched_genes=matched,
            gene_column=key,
            target_sum=args.target_sum,
            checkpoint=str(args.checkpoint.resolve()),
            seed=args.seed,
            state_version=version("arc-state"),
            sample_cells=args.sample_cells or 0,
            chunk_size=args.chunk_size,
            batch_size=args.batch_size,
        )
        # Sampling is deterministic by row position. The seed controls STATE's
        # stochastic token choices, including tie breaking among equal counts.
        torch.manual_seed(args.seed)
        metadata = ad.AnnData(
            obs=obs, var=var, uns={"preprocess": settings, "log1p": {"base": None}}
        )
        with TemporaryDirectory(dir=dest.parent) as tmp:
            temporary = Path(tmp) / "prepared.h5ad"
            metadata.write_h5ad(temporary)
            with h5py.File(temporary, "r+") as out:
                empty = sp.csr_matrix((0, len(target)), dtype=np.float32)
                # Full datasets can exceed 2^31 nonzero entries.
                empty.indptr = empty.indptr.astype(np.int64)
                ad.io.write_elem(out, "X", empty)
                output_x = ad.io.sparse_dataset(out["X"])
                for start in range(0, len(rows), args.chunk_size):
                    selection = rows[start : start + args.chunk_size]
                    # Discard out-of-reference counts before estimating library
                    # sizes. This order defines the denominator for normalization.
                    aligned = count_block(source.X, selection) @ projection
                    aligned.eliminate_zeros()
                    aligned.sort_indices()
                    block = ad.AnnData(
                        aligned,
                        obs=obs.iloc[start : start + len(selection)].copy(),
                        var=var,
                    )
                    block = normalize_log1p(block, args.target_sum)
                    embedding = encoder.encode(block)
                    # Allocate once using the model's actual embedding width.
                    # X and X_state use the same output rows as the sliced obs.
                    if start == 0:
                        output_embedding = out["obsm"].create_dataset(
                            "X_state",
                            shape=(len(rows), embedding.shape[1]),
                            dtype="float32",
                            chunks=(min(128, len(rows)), embedding.shape[1]),
                        )
                        output_embedding.attrs.update(
                            {"encoding-type": "array", "encoding-version": "0.2.0"}
                        )
                    output_embedding[start : start + len(selection)] = embedding
                    output_x.append(block.X)
                    # Release cached CSR pointers before appending the next block.
                    output_x = ad.io.sparse_dataset(out["X"])
            # The temporary file lives on the destination filesystem. Creating
            # its final hard link exposes a closed H5AD and fails if another
            # process has already claimed the same output name.
            dest.hardlink_to(temporary)
        print(
            f"{path.name}: {len(rows)}/{n} rows, {matched}/{len(target)} matched genes via {key}, "
            f"X_state width {embedding.shape[1]}",
            flush=True,
        )
    finally:
        source.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--gene-names",
        type=Path,
        required=True,
        help="One gene symbol per line, no header",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--gene-column", help="Explicit var column containing gene symbols"
    )
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument(
        "--sample-cells",
        type=int,
        help="Evenly spaced rows per file; default processes all rows",
    )
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.chunk_size, args.batch_size) < 1 or (
        args.sample_cells is not None and args.sample_cells < 1
    ):
        parser.error("chunk, batch, and sample sizes must be positive")
    if not np.isfinite(args.target_sum) or args.target_sum <= 0:
        parser.error("--target-sum must be positive and finite")
    files = sorted(args.input_dir.glob("*.h5ad"))
    if not files or args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("provide H5AD inputs and a separate output directory")
    target = pd.Index(
        args.gene_names.read_text(encoding="utf-8-sig").splitlines()
    ).str.strip()
    if target.empty or not target.is_unique or (target == "").any():
        parser.error("reference gene names must be nonempty and unique")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        if (args.output_dir / path.name).exists():
            parser.error(f"output already exists: {args.output_dir / path.name}")
    encoder = StateEncoder(args.model_dir, args.checkpoint, args.batch_size)
    for path in files:
        process(path, args.output_dir / path.name, target, encoder, args)


if __name__ == "__main__":
    main()
