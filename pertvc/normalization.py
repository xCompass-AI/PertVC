"""Optional UMI scaling of decoded log-expression under the new baseline."""

import csv

import torch
from torch import Tensor


def scale_expression(
    log_expression: Tensor, perturbations, scale_csv, *, output_space: str
) -> Tensor:
    """Scale each row to its perturbation's UMI total and return counts or log1p."""
    if log_expression.ndim != 2 or len(perturbations) != log_expression.size(0):
        raise ValueError(
            "provide a cell-by-gene matrix and one perturbation name per row"
        )
    if output_space not in ("counts", "log1p"):
        raise ValueError("output_space must be 'counts' or 'log1p'")
    with open(scale_csv, newline="") as stream:
        totals = {
            row["target_gene"]: int(float(row["median_umi_per_cell"]))
            for row in csv.DictReader(stream)
        }
    totals["non-targeting"] = 54611
    library = log_expression.new_tensor(
        [totals[name] for name in perturbations]
    ).unsqueeze(1)
    counts = torch.expm1(log_expression)
    sums = counts.sum(dim=1, keepdim=True)
    if not torch.isfinite(sums).all() or (sums <= 0).any():
        raise ValueError("each cell must have a positive finite library size")
    scaled = counts / sums * library
    return torch.log1p(scaled) if output_space == "log1p" else scaled
