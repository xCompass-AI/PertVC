"""
归一化 + log1p 预处理
支持输入：AnnData (.h5ad) 或 expression.parquet (cell × gene 稀疏表)

用法：
  python normalize_log1p.py --input data.h5ad --output data_norm.h5ad
  python normalize_log1p.py --input expression.parquet --output data_norm.h5ad --target_sum 1e4
"""

import argparse
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from pathlib import Path


def normalize_log1p(adata: ad.AnnData, target_sum: float = 1e4) -> ad.AnnData:
    """每个细胞归一化到 target_sum counts，然后 log1p。"""
    X = adata.X
    if sp.issparse(X):
        row_sums = np.asarray(X.sum(axis=1)).ravel()
        # 避免除以 0
        row_sums[row_sums == 0] = 1
        scale = target_sum / row_sums
        X = X.multiply(scale[:, None])
    else:
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        X = X / row_sums * target_sum

    if sp.issparse(X):
        X.data = np.log1p(X.data)
    else:
        X = np.log1p(X)

    adata = adata.copy()
    adata.X = X
    return adata


def load_parquet(expr_path: Path, obs_path: Path = None, var_path: Path = None) -> ad.AnnData:
    df = pd.read_parquet(expr_path)
    # 自动识别：行为 cell，列为 gene
    obs = pd.read_parquet(obs_path) if obs_path and obs_path.exists() else pd.DataFrame(index=df.index)
    var = pd.read_parquet(var_path) if var_path and var_path.exists() else pd.DataFrame(index=df.columns)
    X = sp.csr_matrix(df.values)
    return ad.AnnData(X=X, obs=obs, var=var)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help=".h5ad 或 expression.parquet")
    parser.add_argument("--output", required=True, help="输出 .h5ad")
    parser.add_argument("--target_sum", type=float, default=1e4, help="归一化目标总 count，默认 10000")
    parser.add_argument("--obs", default=None, help="parquet 输入时的 obs.parquet 路径")
    parser.add_argument("--var", default=None, help="parquet 输入时的 var.parquet 路径")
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
        raise ValueError(f"不支持的格式：{inp.suffix}")

    print(f"输入：{adata.shape[0]} cells × {adata.shape[1]} genes")

    adata = normalize_log1p(adata, target_sum=args.target_sum)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    print(f"已保存：{out}")


if __name__ == "__main__":
    main()
