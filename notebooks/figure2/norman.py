"""Convert the four filtered GSE133344 GEO files to a raw-count H5AD."""

import argparse
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from reproduce.utils.expression import CONTROL


def convert(folder):
    output = folder / "norman_counts.h5ad"
    if output.is_file():
        return output

    def source(suffix):
        return folder / ("GSE133344_filtered_" + suffix)

    barcodes = pd.read_csv(source("barcodes.tsv.gz"), header=None)[0]
    symbols = pd.read_csv(source("genes.tsv.gz"), sep="\t", header=None)[1]
    obs = pd.read_csv(source("cell_identities.csv.gz"), index_col="cell_barcode")
    obs = obs[obs.good_coverage & obs.number_of_cells.eq(1)]
    # Keep concordant guide assignments and canonicalize reciprocal pairs.
    guides = obs.guide_identity.str.split("__", expand=True)
    obs = obs[guides[0] == guides[1]].copy()

    def condition(pair):
        genes = sorted({g for g in pair.split("_") if not g.startswith("NegCtrl")})
        return "+".join(genes) if genes else CONTROL

    obs["target_gene"] = pd.Categorical(guides.loc[obs.index, 0].map(condition))
    idx = pd.Index(barcodes).get_indexer(obs.index)
    assert (idx >= 0).all() and obs.index.is_unique
    with gzip.open(source("matrix.mtx.gz"), "rb") as stream, threadpool_limits(4):
        counts = mmread(stream)
    assert counts.shape == (len(symbols), len(barcodes))
    matrix = counts.T.tocsr().astype(np.float32)[idx]
    del counts
    var = pd.DataFrame(
        {"gene_name": symbols.to_numpy()},
        index=pd.Index(
            pd.read_csv(source("genes.tsv.gz"), sep="\t", header=None)[0].to_numpy()
        ),
    )
    a = ad.AnnData(matrix, obs=obs[["target_gene", "gemgroup"]].copy(), var=var)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / output.name
        a.write_h5ad(path)
        try:
            output.hardlink_to(path)
        except FileExistsError:
            # Another converter already published its complete H5AD.
            if not output.is_file():
                raise
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(convert(parser.parse_args().folder))
