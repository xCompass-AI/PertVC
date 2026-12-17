"""Export matched Norman evaluation pairs by single-gene training coverage."""

import argparse
import json
from pathlib import Path

import anndata as ad

from .benchmark import components, run_directory
from .expression import CONTROL


def coverage_subsets(split):
    """Group held-out pairs by the number of constituent training singles."""
    singles = {t for t in split["train"] if len(components(t)) == 1}
    groups = {f"cmbs{n}": [] for n in range(3)}
    for target in split["test"]:
        parts = components(target)
        if len(parts) == 2:
            groups[f"cmbs{sum(g in singles for g in parts)}"].append(target)
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cohort", type=Path, required=True)
    cli.add_argument("--pred", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    split = json.loads((args.cohort / "targets.json").read_text())
    groups = coverage_subsets(split)
    if not any(groups.values()):
        cli.error("Test split contains no two-gene combinations")
    ref = ad.read_h5ad(args.cohort / "adata_real.h5ad")
    pred = ad.read_h5ad(args.pred)
    if not (
        pred.obs_names.equals(ref.obs_names)
        and pred.var_names.equals(ref.var_names)
        and pred.obs.target_gene.equals(ref.obs.target_gene)
        and set(ref.obs.target_gene) == {CONTROL, *split["test"]}
    ):
        raise ValueError("Reference axes or target labels disagree")
    with (
        run_directory(args) as stage,
        ad.settings.override(allow_write_nullable_strings=True),
    ):
        (stage / "targets.json").write_text(json.dumps(groups, indent=2) + "\n")
        for name, labels in groups.items():
            if labels:
                out = stage / name
                out.mkdir()
                rows = ref.obs.target_gene.isin([CONTROL, *labels])
                pred[rows].copy().write_h5ad(out / "adata_pred.h5ad")
                ref[rows].copy().write_h5ad(out / "adata_real.h5ad")


if __name__ == "__main__":
    main()
