"""Score generated validation cohorts and their reference-derived baselines."""

import json

import anndata as ad
import numpy as np
import pandas as pd

from ..generate import CONTROL, gene_panel, generate_expression
from .calculate_drf import METRIC_FILE, calculate_drf
from .calculate_metrics import CalculateScore
from .positive_negative_model import generate_mean_tech_duplicate
from .run_local_pipeline import run_metrics


def score_cohort(module, subset, features, output, baseline, *, mode, threads, seed):
    """Evaluate unique physical validation rows from one source and cell type."""
    source = ad.read_h5ad(subset.dataset.h5_path, backed="r")
    try:
        # Reading source indices avoids counting sampler padding as independent
        # biological replicates when computing differential expression or DRF.
        reference = source[np.unique(subset.indices)].to_memory()
    finally:
        source.file.close()
    reference.var_names = gene_panel(reference)
    labels = reference.obs["target_gene"]
    counts = labels.value_counts()
    targets = sorted(name for name, n in counts.items() if name != CONTROL and n)
    cell_types = reference.obs["cell_type"].unique()
    if len(cell_types) != 1 or counts.get(CONTROL, 0) < 2:
        raise ValueError(
            "Each validation cohort needs one cell type and at least two controls"
        )
    required = 4 if mode == "full" else 2
    if len(targets) < 2 or min(counts[t] for t in targets) < required:
        raise ValueError(
            f"{cell_types[0]} needs at least two held-out targets with {required} unique "
            f"cells per target for {mode} evaluation. Adjust the split or use --validation-metrics pds."
        )
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "source": str(subset.dataset.h5_path),
        "cell_type": str(cell_types[0]),
        "reference_cells": {str(k): int(v) for k, v in counts.items() if v},
    }
    (output / "cohort.json").write_text(json.dumps(metadata, indent=2) + "\n")
    observed = baseline / "adata_real.h5ad"
    if not observed.exists():
        baseline.mkdir(parents=True, exist_ok=True)
        # Save expression and labels only. STATE embeddings are model inputs.
        ad.AnnData(
            reference.X, obs=reference.obs[["target_gene"]], var=reference.var
        ).write_h5ad(observed)
    predicted = generate_expression(
        module, reference[labels == CONTROL].copy(), features, targets
    )
    prediction = output / "adata_pred.h5ad"
    predicted.write_h5ad(prediction)
    _, average = CalculateScore(
        output_dir=output,
        adata_pred_path=prediction,
        adata_real_path=observed,
        num_threads=threads,
    ).compute()
    scores = {
        f"metrics/{name}": value
        for name, value in average.drop(columns="perturbation").iloc[0].items()
    }
    if mode == "full":
        # DRF characterizes this held-out reference. Reuse both baselines for
        # subsequent checkpoints evaluated on the same cohort in this run.
        drf_file = baseline / "DRF.csv"
        if not drf_file.exists():
            generate_mean_tech_duplicate(
                observed, baseline, seed, normalization="log1p"
            )
            run_metrics(baseline, threads)
            calculate_drf(
                baseline / "tech_duplicate" / METRIC_FILE,
                baseline / "mean" / METRIC_FILE,
                drf_file,
            )
        drf = pd.read_csv(drf_file, index_col=0)["DRF"]
        scores.update({f"drf/{name}": value for name, value in drf.items()})
    return scores
