"""Fit the R Linear baseline on a prepared single-cell-type cohort."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..utils.expression import CONTROL, write_predictions


def training_profiles(cohort, conditions):
    """Average log-expression per condition and compute pooled gene variances."""
    conditions = pd.Index(conditions)
    totals = np.zeros((len(conditions), cohort.n_vars), dtype=np.float64)
    sums_squared = np.zeros(cohort.n_vars, dtype=np.float64)
    codes = conditions.get_indexer(cohort.obs.target_gene)
    counts = np.bincount(codes[codes >= 0], minlength=len(conditions))
    if np.any(counts == 0):
        raise ValueError("Each training target and the control need observed cells")
    rows = np.flatnonzero(codes >= 0)
    for start in range(0, len(rows), 1024):
        batch = rows[start : start + 1024]
        x = sparse.csr_matrix(cohort.X[batch], dtype=np.float64)
        groups = sparse.csr_matrix(
            (np.ones(len(batch)), (codes[batch], np.arange(len(batch)))),
            shape=(len(conditions), len(batch)),
        )
        totals += (groups @ x).toarray()
        sums_squared += np.asarray(x.power(2).sum(axis=0)).ravel()
    variance = sums_squared / len(rows) - (totals.sum(axis=0) / len(rows)) ** 2
    profiles = pd.DataFrame(
        (totals / counts[:, None]).T, index=cohort.var_names, columns=conditions
    )
    return profiles, variance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable")
    args = parser.parse_args()
    rscript = shutil.which(args.rscript)
    if not rscript:
        parser.error("Install base R or supply its executable using --rscript")
    if args.output.exists():
        parser.error("Choose a new --output directory")

    split = json.loads((args.cohort / "targets.json").read_text())
    train, test = split["train"], split["test"]
    names = train + split["val"] + test
    if not train or not test or len(set(names)) != len(names) or CONTROL in names:
        parser.error("Expected disjoint training, validation and test targets")
    if any("+" in name for name in names):
        parser.error("Linear expects single-gene perturbations")
    cohort = ad.read_h5ad(args.cohort / "cohort.h5ad", backed="r")
    try:
        missing = sorted(set(train + test) - set(cohort.var_names))
        if missing:
            parser.error(f"Target genes absent from the expression panel: {missing}")
        profiles, variance = training_profiles(cohort, [CONTROL, *train])
    finally:
        cohort.file.close()
    genes = profiles.index
    # Stable ordering resolves equal variances in the original panel order.
    hvg = genes[np.sort(np.argsort(-variance, kind="stable")[:5000])]
    ref = ad.read_h5ad(args.cohort / "adata_real.h5ad")
    if not ref.var_names.equals(genes) or set(ref.obs.target_gene) != {CONTROL, *test}:
        parser.error("Reference genes or target labels differ from the prepared cohort")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        work = Path(directory)
        inputs = genes[genes.isin(hvg.union(train).union(test))]
        profiles.loc[inputs].to_csv(work / "profiles.tsv", sep="\t", index_label="gene")
        (work / "hvg.txt").write_text("\n".join(hvg) + "\n")
        (work / "targets.txt").write_text("\n".join(test) + "\n")
        subprocess.run(
            [rscript, "--vanilla", Path(__file__).with_name("fit.R").resolve()],
            cwd=work, check=True,
        )
        scores = pd.read_csv(
            work / "predictions.tsv", sep="\t", keep_default_na=False
        ).to_numpy(dtype=np.float32)
        if scores.shape != (len(hvg), len(test)):
            raise ValueError("R predictions differ from the requested panel or targets")
        controls = (ref.obs.target_gene == CONTROL).to_numpy()
        observed = ref.X[controls]
        result = np.empty(ref.shape, dtype=np.float32)
        result[controls] = observed.toarray() if sparse.issparse(observed) else observed
        panel_indices = genes.get_indexer(hvg)
        for i, target in enumerate(test):
            profile = profiles[CONTROL].to_numpy(dtype=np.float32, copy=True)
            profile[panel_indices] = scores[:, i]
            result[ref.obs.target_gene == target] = profile
        write_predictions(result, ref, work / "adata_pred.h5ad")
        args.output.mkdir()
        for filename in ("model.rds", "adata_pred.h5ad"):
            (work / filename).rename(args.output / filename)
