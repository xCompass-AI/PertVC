import os
import sys
import scanpy as sc
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import spearmanr
from scipy import sparse
from cell_eval import MetricsEvaluator
from cell_eval._types import PerturbationAnndataPair
from pathlib import Path
import argparse

# Windows redirects stdout to a GBK-encoded file by default.  The status
# messages below contain Unicode symbols, so make redirected runs reliable.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# --------------------------
# Metric functions
# --------------------------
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
    ss_res = np.sum(((true - pred) ** 2) * weights) if weights is not None else np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    return 1 - ss_res / ss_tot

def r2_score_on_deltas(delta_true, delta_pred, weights=None):
    ss_res = np.sum(((delta_true - delta_pred) ** 2) * weights) if weights is not None else np.sum((delta_true - delta_pred) ** 2)
    ss_tot = np.sum((delta_true - np.mean(delta_true)) ** 2)
    return 1 - ss_res / ss_tot

def compute_deg_weights(adata, control):
    # Scanpy's t-test requires at least two observations in every group.  Large
    # screens can contain singleton perturbations after the bounded sampling
    # used by the local pipeline.  Exclude those only from DEG weighting; their
    # downstream custom metric safely falls back to uniform weights.
    counts = adata.obs["target_gene"].value_counts()
    valid_groups = counts[counts >= 2].index
    # The paper compares every perturbation against all *other perturbed*
    # cells. Controls are deliberately excluded from this DEG calculation.
    valid_perturbations = valid_groups[valid_groups != control]
    deg_adata = adata[adata.obs["target_gene"].isin(valid_perturbations)].copy()
    if hasattr(deg_adata.obs["target_gene"], "cat"):
        deg_adata.obs["target_gene"] = deg_adata.obs["target_gene"].cat.remove_unused_categories()
    sc.tl.rank_genes_groups(
        deg_adata,
        groupby="target_gene",
        reference="rest",
        method="t-test_overestim_var",
    )
    results = deg_adata.uns['rank_genes_groups']

    scores_df = pd.DataFrame(results['scores'])
    names_df = pd.DataFrame(results['names'])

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
        weights = weights.groupby(level=0).max().reindex(
            deg_adata.var_names, fill_value=0.0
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
        values = np.vstack([np.asarray(matrix[codes == i]).mean(axis=0) for i in range(len(keys))])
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


def sparse_aware_bulk_anndata(adata, groupby_key, embed_key=None):
    if embed_key is None:
        return grouped_means(adata, groupby_key)
    labels = adata.obs[groupby_key].astype(str).to_numpy()
    keys, codes = np.unique(labels, return_inverse=True)
    matrix = np.asarray(adata.obsm[embed_key])
    values = np.vstack([matrix[codes == i].mean(axis=0) for i in range(len(keys))])
    return keys, values


# cell-eval's default pseudobulk implementation densifies the complete
# cell-by-gene matrix. Keep the exact same group means with sparse reduction.
PerturbationAnndataPair._bulk_anndata = staticmethod(sparse_aware_bulk_anndata)

# --------------------------
# CalculateScore class
# --------------------------
class CalculateScore:
    def __init__(self, adata_dir="", output_dir=None,
                 control_pert="non-targeting",
                 pert_col="target_gene",
                 num_threads=64,
                 adata_pred_path=None,
                 adata_real_path=None):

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
        if adata_pred.X.dtype != np.float32:
            adata_pred.X = adata_pred.X.astype(np.float32)
        if adata_real.X.dtype != np.float32:
            adata_real.X = adata_real.X.astype(np.float32)
        # Align predicted and reference perturbations
        common = set(adata_real.obs[self.pert_col]).intersection(
                set(adata_pred.obs[self.pert_col]))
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
        results, agg_results = evaluator.compute(skip_metrics=["pearson_edistance","clustering_agreement"])
        print(results.head())
        print(agg_results.head())
        print("✔ Original cell-eval metrics completed")

        # Step2: Custom metrics
        print(">>> Computing r2 / delta_r2 / mse / wmse ...")
        real_keys, real_means = grouped_means(adata_real, self.pert_col)
        pred_keys, pred_means = grouped_means(adata_pred, self.pert_col)
        pert_means_real = pd.DataFrame(real_means.T, index=adata_real.var_names, columns=real_keys)
        pert_means_pred = pd.DataFrame(pred_means.T, index=adata_pred.var_names, columns=pred_keys)
        weights = compute_deg_weights(adata_real, self.control_pert)

        rows = []
        for pert in pert_means_real.columns:
            if pert == self.control_pert: continue
            if pert not in pert_means_pred.columns: continue

            true_vals = pert_means_real[pert].values
            pred_vals = pert_means_pred[pert].values
            w = weights.get(pert, np.ones_like(true_vals))

            delta_true = true_vals - np.mean(true_vals)
            delta_pred = pred_vals - np.mean(pred_vals)

            rows.append({
                "perturbation": pert,
                "custom_mse": mse(true_vals, pred_vals),
                "custom_wmse": wmse(true_vals, pred_vals, w),
                "custom_r2": r2_score(true_vals, pred_vals, w),
                "custom_delta_r2": r2_score_on_deltas(delta_true, delta_pred, w),
            })

        new_df = pd.DataFrame(rows)

        # Step3: merge & save
        results = results.to_pandas()
        merge = results.merge(new_df, on="perturbation", how="left")
        merge.to_csv(os.path.join(self.output_dir, "merged_metrics.csv"), index=False)

        avg_row = merge[merge.columns[1:]].mean().to_frame().T
        avg_row.insert(0, "perturbation", "all_perturbations")
        avg_row.to_csv(os.path.join(self.output_dir, "average_merged_metrics.csv"), index=False)

        print("🎉 Completed! Results saved to average_merged_metrics.csv")
        return merge, avg_row

# --------------------------
# process_directory helper
# --------------------------
def process_directory(path: Path, method_name: str):
    output_dir = Path(OUTPUT_ROOT) / method_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"⚙️ Running for: {method_name}")
    print(f"📥 adata_dir: {path}")
    print(f"📤 output_dir: {output_dir}")

    cs = CalculateScore(
        adata_dir=str(path),
        output_dir=str(output_dir),
        control_pert=CONTROL_PERT,
        pert_col=PERT_COL,
        num_threads=NUM_THREADS,
    )
    cs.compute()
    print(f"✅ Finished {method_name}\n")

# --------------------------
# argument parsing
# --------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Run analysis script.")

    # Batch mode
    parser.add_argument("--root_dir", type=str, help="Input root directory (batch mode)")
    parser.add_argument("--output_root", type=str, required=True, help="Output root directory")

    # Single-pair mode
    parser.add_argument("--pred", type=str, help="Predicted h5ad file (single-pair mode)")
    parser.add_argument("--real", type=str, help="Reference h5ad file (single-pair mode)")

    # Optional arguments
    parser.add_argument("--control_pert", type=str, default="non-targeting", help="Control group label")
    parser.add_argument("--pert_col", type=str, default="target_gene", help="Perturbation column name")
    parser.add_argument("--num_threads", type=int, default=64, help="Number of threads")

    args = parser.parse_args()

    # Validate the input mode
    if args.root_dir is None and (args.pred is None or args.real is None):
        parser.error("Provide --root_dir (batch mode) or both --pred and --real (single-pair mode)")

    return args

# --------------------------
# main
# --------------------------
if __name__ == "__main__":
    args = parse_args()

    OUTPUT_ROOT = args.output_root
    CONTROL_PERT = args.control_pert
    PERT_COL = args.pert_col
    NUM_THREADS = args.num_threads

    # Single-pair mode
    if args.root_dir is None:
        pred_path = Path(args.pred)
        real_path = Path(args.real)
        method_name = pred_path.stem
        output_dir = Path(OUTPUT_ROOT) / method_name
        output_dir.mkdir(parents=True, exist_ok=True)

        cs = CalculateScore(
            adata_dir="",  # Directory mode is not used
            output_dir=str(output_dir),
            control_pert=CONTROL_PERT,
            pert_col=PERT_COL,
            num_threads=NUM_THREADS,
            adata_pred_path=str(pred_path),
            adata_real_path=str(real_path)
        )
        cs.compute()

    # Batch directory mode
    else:
        ROOT_DIR = args.root_dir
        root = Path(ROOT_DIR)
        dirs = [d for d in root.iterdir() if d.is_dir()]
        if len(dirs) == 0:
            process_directory(root, root.name)
        else:
            for item in dirs:
                if item.is_dir():
                    sub_dirs = [d for d in item.iterdir() if d.is_dir()]
                    if len(sub_dirs) == 0:
                        process_directory(item, item.name)
                    else:
                        for sub in sub_dirs:
                            method_name = f"{item.name}_{sub.name}"
                            process_directory(sub, method_name)
