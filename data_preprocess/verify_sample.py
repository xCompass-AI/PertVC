"""Independently check every sampled row against its source counts and gene order."""

import argparse
import csv
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def verify(source_path, output_path, genes, sample_cells, target_sum):
    """Reconstruct the sampled rows from raw counts and return a file-level summary."""
    result = ad.read_h5ad(output_path)
    source = ad.read_h5ad(source_path, backed="r")
    try:
        rows = np.linspace(
            0, source.n_obs - 1, min(sample_cells, source.n_obs), dtype=int
        )
        assert result.var_names.equals(genes), "gene order differs"
        assert result.obs_names.equals(source.obs_names[rows]), "sampled rows differ"
        pd.testing.assert_frame_equal(
            result.obs,
            source.obs.iloc[rows],
            check_dtype=False,
            check_categorical=False,
        )
        column = result.uns["preprocess"]["gene_column"]
        names = source.var_names if column == "var_names" else source.var[column]
        mapping = genes.get_indexer(names)
        matched = mapping >= 0
        np.testing.assert_array_equal(
            result.var["source_columns"],
            np.bincount(mapping[matched], minlength=len(genes)),
        )
        x = result.X.tocsr()
        for i, row in enumerate(rows):
            original = source.X[row : row + 1]
            values = (original.toarray() if sp.issparse(original) else original).ravel()
            # Accumulate into reference positions independently of the sparse
            # projection in preprocess.py. This also detects an incorrect
            # merge of duplicate gene symbols.
            counts = np.bincount(
                mapping[matched], weights=values[matched], minlength=len(genes)
            )
            expected = (
                np.log1p(counts * (target_sum / counts.sum()))
                if counts.sum()
                else counts
            )
            actual = x[i].toarray().ravel()
            np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-6)
            # Invert log1p before checking the library size. The row sum of
            # the logged matrix itself has no fixed target.
            np.testing.assert_allclose(
                np.expm1(actual.astype(np.float64)).sum(),
                target_sum if counts.sum() else 0,
                rtol=3e-6,
            )
        # The expected width belongs to SE-600M. These checks detect missing
        # or invalid vectors; they do not measure biological prediction quality.
        embedding = result.obsm["X_state"]
        assert embedding.shape == (len(rows), 2058), "unexpected SE-600M dimensions"
        assert (
            np.isfinite(embedding).all()
            and (np.linalg.norm(embedding, axis=1) > 0).all()
        )
        return [
            source_path.name,
            source.n_obs,
            len(rows),
            np.unique(mapping[matched]).size,
            len(genes),
            embedding.shape[1],
            target_sum,
        ]
    finally:
        source.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gene-names", type=Path, required=True)
    parser.add_argument("--sample-cells", type=int, required=True)
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    genes = pd.Index(
        args.gene_names.read_text(encoding="utf-8-sig").splitlines()
    ).str.strip()
    sources = sorted(args.input_dir.glob("*.h5ad"))
    if not sources:
        parser.error("no H5AD inputs")
    reports = []
    for path in sources:
        reports.append(
            verify(
                path,
                args.output_dir / path.name,
                genes,
                args.sample_cells,
                args.target_sum,
            )
        )
        print("Verified", path.name, flush=True)
    with args.report.open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            [
                "file",
                "source_rows",
                "sampled_rows",
                "matched_genes",
                "reference_genes",
                "embedding_width",
                "target_sum",
            ]
        )
        writer.writerows(reports)


if __name__ == "__main__":
    main()
