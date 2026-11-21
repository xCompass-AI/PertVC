import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

PERT_COL = "target_gene"
CONTROL_NAME = "non-targeting"


def generate_mean_tech_duplicate(data_path, out_dir, seed=42, normalization="auto"):
    """Build technical-duplicate (positive) and global-mean (negative) baselines."""
    out_dir = Path(out_dir)
    if normalization not in {"auto", "counts", "log1p"}:
        raise ValueError("normalization must be auto, counts, or log1p")
    for method in ("mean", "tech_duplicate"):
        for filename in ("adata_pred.h5ad", "adata_real.h5ad"):
            destination = out_dir / method / filename
            if destination.exists():
                raise FileExistsError(f"Use a new output directory: {destination}")

    adata = sc.read(data_path)
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("Input expression matrix must not be empty")
    if PERT_COL not in adata.obs:
        raise ValueError(f"Missing perturbation column: {PERT_COL}")
    if adata.obs[PERT_COL].isna().any():
        raise ValueError("Perturbation labels must not contain missing values")
    adata.obs[PERT_COL] = adata.obs[PERT_COL].astype(str)
    is_control = adata.obs[PERT_COL] == CONTROL_NAME
    if not is_control.any():
        raise ValueError(f"Missing control group: {CONTROL_NAME}")

    x_max = float(adata.X.max())
    if normalization == "counts" or (normalization == "auto" and x_max >= 15.0):
        print("Applying normalize_total(target_sum=1e4) + log1p", flush=True)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    adata_pert = adata[~is_control].copy()
    adata_ctrl = adata[is_control].copy()
    rng = np.random.default_rng(seed)
    pred_indices = []
    real_indices = []
    perturbations = []
    for perturbation in adata_pert.obs[PERT_COL].unique():
        indices = np.flatnonzero(adata_pert.obs[PERT_COL].values == perturbation)
        if len(indices) < 2:
            continue
        rng.shuffle(indices)
        half_size = len(indices) // 2
        pred_indices.extend(indices[:half_size])
        real_indices.extend(indices[half_size : 2 * half_size])
        perturbations.append(perturbation)
    if not perturbations:
        raise ValueError("At least one non-control perturbation needs two cells")

    ad_pred_tech = adata_pert[pred_indices].copy()
    ad_real = adata_pert[real_indices].copy()
    mean_expr = np.asarray(ad_pred_tech.X.mean(axis=0)).ravel()
    mean_obs = pd.DataFrame(
        {PERT_COL: np.repeat(perturbations, 2)},
        index=[f"mean_{index}" for index in range(len(perturbations) * 2)],
    )
    mean_matrix = sparse.csr_matrix(
        np.tile(mean_expr.astype(np.float32), (len(mean_obs), 1))
    )
    ad_pred_mean = sc.AnnData(X=mean_matrix, obs=mean_obs, var=adata.var.copy())

    for method, prediction in (
        ("mean", ad_pred_mean),
        ("tech_duplicate", ad_pred_tech),
    ):
        method_dir = out_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        sc.concat([prediction, adata_ctrl], index_unique=None).write_h5ad(
            method_dir / "adata_pred.h5ad"
        )
        sc.concat([ad_real, adata_ctrl], index_unique=None).write_h5ad(
            method_dir / "adata_real.h5ad"
        )
    print(
        f"Built {len(perturbations)} perturbations, {len(pred_indices)} cells per "
        f"technical split, {adata_ctrl.n_obs} controls -> {out_dir}",
        flush=True,
    )
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="Build positive and negative baselines."
    )
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--normalization", choices=("auto", "counts", "log1p"), default="auto"
    )
    args = parser.parse_args()
    generate_mean_tech_duplicate(
        args.data_path, args.output_dir, args.seed, args.normalization
    )


if __name__ == "__main__":
    main()
