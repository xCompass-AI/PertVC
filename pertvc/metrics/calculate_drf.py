import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_FILE = "average_merged_metrics.csv"
SMALL_GOOD_METRICS = {
    "mse",
    "mae",
    "mse_delta",
    "mae_delta",
    "custom_mse",
    "custom_wmse",
}
DROP_METRICS = {"pr_auc", "r2", "delta_r2", "adj_r2"}


def read_average_metrics(path):
    table = pd.read_csv(path)
    if len(table) != 1 or "perturbation" not in table.columns:
        raise ValueError(f"Expected one average row and a perturbation column: {path}")
    metrics = table.drop(columns="perturbation").apply(pd.to_numeric, errors="raise")
    if metrics.empty:
        raise ValueError(f"No metric columns: {path}")
    if np.isinf(metrics.to_numpy()).any():
        raise ValueError(f"Infinite metric values: {path}")
    return metrics.fillna(0).iloc[0]


def calculate_drf(positive_metrics, negative_metrics, output_path):
    """Calculate (positive - negative) / (ideal - negative) for each metric."""
    positive = read_average_metrics(positive_metrics)
    negative = read_average_metrics(negative_metrics)
    if set(positive.index) != set(negative.index):
        raise ValueError("Positive and negative tables must contain the same metrics")
    values = {}
    for metric in positive.index:
        if metric in DROP_METRICS:
            continue
        ideal = 0 if metric in SMALL_GOOD_METRICS else 1
        denominator = ideal - negative[metric]
        if abs(denominator) < 1e-5:
            denominator = np.copysign(1e-5, denominator if denominator != 0 else 1.0)
        values[metric] = (positive[metric] - negative[metric]) / denominator
    result = pd.DataFrame.from_dict(values, orient="index", columns=["DRF"])
    result = result.sort_values("DRF", ascending=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Calculate DRF from baseline average metrics."
    )
    parser.add_argument("--positive_metrics", type=Path, required=True)
    parser.add_argument("--negative_metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calculate_drf(args.positive_metrics, args.negative_metrics, args.output)
    print(result.to_string())
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
