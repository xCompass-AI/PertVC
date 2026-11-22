"""Predict the cell-weighted mean of training perturbations in each context."""

import numpy as np
import pandas as pd

from ..utils.benchmark import Benchmark, parser, run_directory


def main():
    args = parser(__doc__).parse_args()
    benchmark = Benchmark(args.cohort, args.source)
    train = benchmark.fit[benchmark.train]
    means = {
        context: np.asarray(train.X[rows].mean(axis=0)).ravel()
        for context, rows in train.obs.groupby(
            "cell_type", observed=True
        ).indices.items()
    }
    with run_directory(args) as stage:
        pd.DataFrame(means, index=benchmark.genes).to_csv(
            stage / "context_means.tsv", sep="\t"
        )
        benchmark.export(stage, lambda context, label, count, controls: means[context])
