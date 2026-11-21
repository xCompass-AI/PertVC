import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from cell_eval import MetricsEvaluator
from scipy import sparse


def mse(true, pred):
    return np.mean((pred - true) ** 2)


def wmse(true, pred, w):
    """Paper-faithful DEG-weighted MSE.

    Miller et al. normalize the per-gene DEG weights to sum to one before
    summing squared errors.  Using ``mean(w * error**2)`` introduces an extra
    factor of 1 / n_genes and is not the metric used in CellSimBench.
    """
    weights = np.asarray(w, dtype=float)
    weight_sum = np.nansum(weights)
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return np.nan
    normalized_weights = np.nan_to_num(weights / weight_sum, nan=0.0)
    return float(np.sum(normalized_weights * (pred - true) ** 2))


def r2_score(true, pred, weights=None):
    ss_res = (
        np.sum(((true - pred) ** 2) * weights)
        if weights is not None
        else np.sum((true - pred) ** 2)
    )
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    return 1 - ss_res / ss_tot


def r2_score_on_deltas(delta_true, delta_pred, weights=None):
    ss_res = (
        np.sum(((delta_true - delta_pred) ** 2) * weights)
        if weights is not None
        else np.sum((delta_true - delta_pred) ** 2)
    )
    ss_tot = np.sum((delta_true - np.mean(delta_true)) ** 2)
    return 1 - ss_res / ss_tot


def compute_deg_weights(adata, control, pert_col):
    # Scanpy's t-test requires at least two observations in every group.  Large
    # screens can contain singleton perturbations after the bounded sampling
    # used by the local pipeline.  Exclude those only from DEG weighting; their
    # downstream custom metric safely falls back to uniform weights.
    counts = adata.obs[pert_col].value_counts()
    valid_groups = counts[counts >= 2].index
    # The paper compares every perturbation against all *other perturbed*
    # cells. Controls are deliberately excluded from this DEG calculation.
    valid_perturbations = valid_groups[valid_groups != control]
    if len(valid_perturbations) < 2:
        raise ValueError(
            "DEG weighting requires two perturbations with at least two cells each"
        )
    deg_adata = adata[adata.obs[pert_col].isin(valid_perturbations)].copy()
    if hasattr(deg_adata.obs[pert_col], "cat"):
        deg_adata.obs[pert_col] = deg_adata.obs[pert_col].cat.remove_unused_categories()
    sc.tl.rank_genes_groups(
        deg_adata,
        groupby=pert_col,
        reference="rest",
        method="t-test_overestim_var",
    )
    results = deg_adata.uns["rank_genes_groups"]

    scores_df = pd.DataFrame(results["scores"])
    names_df = pd.DataFrame(results["names"])

    pert_weights = {}
    for pert in scores_df.columns:
        if pert == control:
            continue

        abs_scores = np.abs(scores_df[pert].values)
        score_range = abs_scores.max() - abs_scores.min()
        if not np.isfinite(score_range) or score_range == 0:
            norm = np.zeros_like(abs_scores)
        else:
            norm = (abs_scores - abs_scores.min()) / score_range
        norm = np.square(norm)

        weights = pd.Series(norm, index=names_df[pert].values)
        weights = (
            weights.groupby(level=0).max().reindex(deg_adata.var_names, fill_value=0.0)
        )
        pert_weights[pert] = np.nan_to_num(weights.values, nan=0.0)

    return pert_weights


def grouped_means(adata, groupby_key):
    """Compute exact group means without densifying the cell-by-gene matrix."""
    labels = adata.obs[groupby_key].astype(str).to_numpy()
    keys, codes = np.unique(labels, return_inverse=True)
    counts = np.bincount(codes).astype(np.float64)
    matrix = adata.X
    if sparse.issparse(matrix):
        reducer = sparse.csr_matrix(
            (1.0 / counts[codes], (codes, np.arange(len(codes)))),
            shape=(len(keys), len(codes)),
        )
        values = (reducer @ matrix).toarray()
    else:
        values = np.vstack(
            [np.asarray(matrix[codes == i]).mean(axis=0) for i in range(len(keys))]
        )
    return keys, values


def remove_jointly_zero_genes(adata_real, adata_pred):
    """Remove genes that are zero in every real and predicted cell."""

    def expressed_mask(matrix):
        if sparse.issparse(matrix):
            matrix = matrix.copy()
            matrix.eliminate_zeros()
            return np.asarray(matrix.getnnz(axis=0)).ravel() > 0
        return np.any(np.asarray(matrix), axis=0)

    keep = expressed_mask(adata_real.X) | expressed_mask(adata_pred.X)
    if not np.any(keep):
        raise ValueError("All genes are jointly zero in real and predicted data.")

    removed = int((~keep).sum())
    if removed:
        print(
            f">>> Removing {removed:,} jointly all-zero genes; "
            f"keeping {int(keep.sum()):,}/{len(keep):,} genes."
        )
        adata_real = adata_real[:, keep].copy()
        adata_pred = adata_pred[:, keep].copy()
    return adata_real, adata_pred


class CalculateScore:
    def __init__(
        self,
        adata_dir="",
        output_dir=None,
        control_pert="non-targeting",
        pert_col="target_gene",
        num_threads=64,
        adata_pred_path=None,
        adata_real_path=None,
    ):

        self.output_dir = output_dir
        self.control_pert = control_pert
        self.pert_col = pert_col
        self.num_threads = num_threads

        os.makedirs(output_dir, exist_ok=True)

        if adata_pred_path and adata_real_path:
            self.adata_pred_path = adata_pred_path
            self.adata_real_path = adata_real_path
        else:
            self.adata_pred_path = os.path.join(adata_dir, "adata_pred.h5ad")
            self.adata_real_path = os.path.join(adata_dir, "adata_real.h5ad")

    def compute(self):
        # Step1: Original cell-eval metrics
        adata_pred = sc.read_h5ad(self.adata_pred_path)
        adata_real = sc.read_h5ad(self.adata_real_path)
        if (
            not adata_real.var_names.equals(adata_pred.var_names)
            or not adata_real.var_names.is_unique
        ):
            raise ValueError(
                "Prediction and reference must have identical, unique genes in order"
            )
        if adata_pred.X.dtype != np.float32:
            adata_pred.X = adata_pred.X.astype(np.float32)
        if adata_real.X.dtype != np.float32:
            adata_real.X = adata_real.X.astype(np.float32)
        # Align predicted and reference perturbations
        common = set(adata_real.obs[self.pert_col]).intersection(
            set(adata_pred.obs[self.pert_col])
        )
        if self.control_pert not in common or len(common) < 3:
            raise ValueError(
                "Metrics require shared controls and at least two shared perturbations"
            )
        adata_real = adata_real[adata_real.obs[self.pert_col].isin(common)]
        adata_pred = adata_pred[adata_pred.obs[self.pert_col].isin(common)]
        adata_real, adata_pred = remove_jointly_zero_genes(adata_real, adata_pred)

        evaluator = MetricsEvaluator(
            adata_pred=adata_pred,
            adata_real=adata_real,
            control_pert=self.control_pert,
            pert_col=self.pert_col,
            num_threads=self.num_threads,
            outdir=self.output_dir,
        )
        # Populate this evaluator's cache without densifying a sparse expression
        # matrix or changing cell-eval behavior elsewhere in the process.
        real_keys, real_means = grouped_means(adata_real, self.pert_col)
        pred_keys, pred_means = grouped_means(adata_pred, self.pert_col)
        evaluator.anndata_pair.bulk_real["_default"] = (real_keys, real_means)
        evaluator.anndata_pair.bulk_pred["_default"] = (pred_keys, pred_means)
        results, _ = evaluator.compute(
            skip_metrics=["pearson_edistance", "clustering_agreement"]
        )

        # Step2: Custom metrics
        pert_means_real = pd.DataFrame(
            real_means.T, index=adata_real.var_names, columns=real_keys
        )
        pert_means_pred = pd.DataFrame(
            pred_means.T, index=adata_pred.var_names, columns=pred_keys
        )
        weights = compute_deg_weights(adata_real, self.control_pert, self.pert_col)

        rows = []
        for pert in pert_means_real.columns:
            if pert == self.control_pert:
                continue
            if pert not in pert_means_pred.columns:
                continue

            true_vals = pert_means_real[pert].values
            pred_vals = pert_means_pred[pert].values
            w = weights.get(pert, np.ones_like(true_vals))

            delta_true = true_vals - np.mean(true_vals)
            delta_pred = pred_vals - np.mean(pred_vals)

            rows.append(
                {
                    "perturbation": pert,
                    "custom_mse": mse(true_vals, pred_vals),
                    "custom_wmse": wmse(true_vals, pred_vals, w),
                    "custom_r2": r2_score(true_vals, pred_vals, w),
                    "custom_delta_r2": r2_score_on_deltas(delta_true, delta_pred, w),
                }
            )

        new_df = pd.DataFrame(rows)

        # Step3: merge & save
        results = results.to_pandas()
        merge = results.merge(new_df, on="perturbation", how="left")
        merge.to_csv(os.path.join(self.output_dir, "merged_metrics.csv"), index=False)

        avg_row = merge.drop(columns="perturbation").mean().to_frame().T
        avg_row.insert(0, "perturbation", "all_perturbations")
        avg_row.to_csv(
            os.path.join(self.output_dir, "average_merged_metrics.csv"), index=False
        )

        return merge, avg_row


def parse_args():
    parser = argparse.ArgumentParser(description="Run analysis script.")

    # Batch mode
    parser.add_argument(
        "--root_dir", type=str, help="Input root directory (batch mode)"
    )
    parser.add_argument(
        "--output_root", type=str, required=True, help="Output root directory"
    )

    # Single-pair mode
    parser.add_argument(
        "--pred", type=str, help="Predicted h5ad file (single-pair mode)"
    )
    parser.add_argument(
        "--real", type=str, help="Reference h5ad file (single-pair mode)"
    )

    # Optional arguments
    parser.add_argument(
        "--control_pert", type=str, default="non-targeting", help="Control group label"
    )
    parser.add_argument(
        "--pert_col", type=str, default="target_gene", help="Perturbation column name"
    )
    parser.add_argument("--num_threads", type=int, default=64, help="Number of threads")

    args = parser.parse_args()

    if args.num_threads < 1:
        parser.error("--num_threads must be positive")
    if args.root_dir and (args.pred or args.real):
        parser.error("Select one input mode")

    # Validate the input mode
    if args.root_dir is None and (args.pred is None or args.real is None):
        parser.error(
            "Provide --root_dir (batch mode) or both --pred and --real (single-pair mode)"
        )

    return args


def main():
    args = parse_args()
    options = {
        "control_pert": args.control_pert,
        "pert_col": args.pert_col,
        "num_threads": args.num_threads,
    }
    output = Path(args.output_root)
    if args.root_dir is None:
        CalculateScore(
            output_dir=output / Path(args.pred).stem,
            adata_pred_path=args.pred,
            adata_real_path=args.real,
            **options,
        ).compute()
        return

    root = Path(args.root_dir)
    # Recognize input pairs even when their result directories already exist.
    pairs = [
        p.parent
        for pattern in ("adata_pred.h5ad", "*/adata_pred.h5ad", "*/*/adata_pred.h5ad")
        for p in sorted(root.glob(pattern))
    ]
    if not pairs:
        raise ValueError(f"No prediction pairs found under {root}")
    for path in pairs:
        name = "_".join(path.relative_to(root).parts) or root.name
        CalculateScore(adata_dir=path, output_dir=output / name, **options).compute()


if __name__ == "__main__":
    main()
