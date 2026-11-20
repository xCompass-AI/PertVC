"""
Normalization and log1p preprocessing
Supported inputs: AnnData (.h5ad) or expression.parquet (cells x genes)

Usage:
  python normalize_log1p.py --input data.h5ad --output data_norm.h5ad
  python normalize_log1p.py --input expression.parquet --output data_norm.h5ad --target_sum 1e4
"""

import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
from pathlib import Path


def normalize_log1p(adata: ad.AnnData, target_sum: float = 1e4) -> ad.AnnData:
    """Return a copy with library-size normalization followed by natural log1p.

    For a nonempty row with library size L, gene count c becomes
    log(1 + c * target_sum / L). An all-zero row stays zero. In the batch
    pipeline, L is the total over genes retained after reference alignment.
    """
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be positive and finite")
    adata = adata.copy()
    if sp.issparse(adata.X):
        adata.X = adata.X.tocsr()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    return adata


def load_parquet(expr_path: Path, obs_path: Path = None, var_path: Path = None) -> ad.AnnData:
    df = pd.read_parquet(expr_path)
    # Metadata is paired with the expression matrix by position. If supplied,
    # obs rows must follow the cell order and var rows must follow the gene
    # order in the Parquet matrix. Without sidecars, use its axis labels.
    obs = pd.read_parquet(obs_path) if obs_path and obs_path.exists() else pd.DataFrame(index=df.index)
    var = pd.read_parquet(var_path) if var_path and var_path.exists() else pd.DataFrame(index=df.columns)
    X = sp.csr_matrix(df.values)
    return ad.AnnData(X=X, obs=obs, var=var)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input .h5ad or expression.parquet file")
    parser.add_argument("--output", required=True, help="Output .h5ad file")
    parser.add_argument("--target_sum", type=float, default=1e4, help="Target total counts per cell (default: 10000)")
    parser.add_argument("--obs", default=None, help="Path to obs.parquet for Parquet input")
    parser.add_argument("--var", default=None, help="Path to var.parquet for Parquet input")
    args = parser.parse_args()

    inp = Path(args.input)
    if inp.suffix == ".h5ad":
        adata = ad.read_h5ad(inp)
    elif inp.suffix == ".parquet":
        parent = inp.parent
        obs_path = Path(args.obs) if args.obs else parent / "obs.parquet"
        var_path = Path(args.var) if args.var else parent / "var.parquet"
        adata = load_parquet(inp, obs_path, var_path)
    else:
        raise ValueError(f"Unsupported format: {inp.suffix}")

    print(f"Input: {adata.shape[0]} cells x {adata.shape[1]} genes")

    adata = normalize_log1p(adata, target_sum=args.target_sum)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
