"""Prepare a shared single-cell-type cohort and target holdouts for both baselines."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

CONTROL = "non-targeting"


def write_predictions(expression, reference, output):
    """Export on the reference axes and preserve unconstrained decoder estimates."""
    if expression.shape != reference.shape or not np.isfinite(expression).all():
        raise ValueError("Predictions must be finite and match the reference shape")
    pred = ad.AnnData(
        np.maximum(expression, 0), obs=reference.obs.copy(), var=reference.var.copy()
    )
    if np.any(expression < 0):
        pred.layers["raw_prediction"] = expression
    pred.write_h5ad(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cell-type", required=True)
    parser.add_argument("--val", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = ad.read_h5ad(args.input, backed="r")
    try:
        rows = np.flatnonzero(src.obs["cell_type"] == args.cell_type)
        if not len(rows):
            parser.error("No rows match --cell-type")
        a = src[rows].to_memory()
    finally:
        src.file.close()
    obs = a.obs[["cell_type", "batch_var", "target_gene"]].copy()
    if obs.isna().any().any() or not obs.index.is_unique:
        parser.error("Provide complete labels and unique observation names")
    obs = obs.astype(str).astype("category")
    labels = set(obs.target_gene)
    val, test = set(args.val), set(args.test)
    if (
        CONTROL not in labels
        or CONTROL in val | test
        or val & test
        or (val | test) - labels
    ):
        parser.error(
            "Holdouts must be disjoint observed targets alongside non-targeting controls"
        )
    train = sorted(labels - val - test - {CONTROL})
    if not train:
        parser.error("No perturbation targets remain for training")
    genes = pd.Index(a.var.get("gene_name", a.var_names)).astype(str)
    if not genes.is_unique or not a.n_vars:
        parser.error("Provide a nonempty panel of unique gene symbols")
    x = sparse.csr_matrix(a.X, dtype=np.float32)
    emb = np.asarray(a.obsm["X_state"], dtype=np.float32)
    if (
        not np.isfinite(x.data).all()
        or (x.data < 0).any()
        or not np.isfinite(emb).all()
    ):
        parser.error("Provide finite STATE embeddings and nonnegative log-expression")
    panel = pd.DataFrame(
        {"gene_name": genes.to_numpy()}, index=pd.Index(genes, name=None)
    )
    cohort = ad.AnnData(x, obs=obs, var=panel, obsm={"X_state": emb})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    path = out / "cohort.h5ad"
    cohort.write_h5ad(path)
    reference = cohort[obs.target_gene.isin(test | {CONTROL})].copy()
    reference.write_h5ad(out / "adata_real.h5ad")
    split = {"train": train, "val": sorted(val), "test": sorted(test)}
    (out / "targets.json").write_text(json.dumps(split, indent=2) + "\n")
    key = json.dumps("full." + args.cell_type)
    (out / "split.toml").write_text(
        f'[datasets]\nfull = {json.dumps(str(path))}\n[training]\nfull = "train"\n'
        f"[fewshot.{key}]\nval = {json.dumps(sorted(val))}\ntest = {json.dumps(sorted(test))}\n"
    )


if __name__ == "__main__":
    main()
