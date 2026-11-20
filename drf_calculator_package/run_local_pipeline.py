import argparse
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from calculate_drf import METRIC_FILE, calculate_drf
from positive_negative_model import generate_mean_tech_duplicate


PROJECT_DIR = Path(__file__).resolve().parent
EXCLUDE_FILES = {"GSE133344_processed.h5"}
DATASET_NAME_MAP = {"competition_train": "h1"}


def run_metrics(dataset_dir, threads):
    child_env = os.environ.copy()
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "calculate_metrics.py"),
            "--root_dir", str(dataset_dir),
            "--output_root", str(dataset_dir),
            "--num_threads", str(threads),
        ],
        check=True,
        env=child_env,
    )


def main():
    parser = argparse.ArgumentParser(description="Build baselines, compute metrics and DRF; no plots.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalization", choices=("auto", "counts", "log1p"), default="auto")
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.data_dir}")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.skip_metrics and not args.skip_baselines:
        parser.error("--skip_metrics requires --skip_baselines to avoid mixing old metrics with new data")
    data_files = [
        path for path in sorted(args.data_dir.iterdir())
        if path.is_file() and path.suffix.lower() in {".h5", ".h5ad"}
        and path.name not in EXCLUDE_FILES
    ]
    if not data_files:
        parser.error("No supported .h5 or .h5ad inputs found")
    dataset_names = [DATASET_NAME_MAP.get(path.stem, path.stem) for path in data_files]
    if len(dataset_names) != len(set(dataset_names)):
        parser.error("Input filenames map to duplicate dataset names")

    summaries = []
    for data_path, dataset_name in zip(data_files, dataset_names):
        dataset_dir = args.output_root / dataset_name
        print(f"Processing {dataset_name}", flush=True)
        if not args.skip_baselines:
            generate_mean_tech_duplicate(
                data_path, dataset_dir, args.seed, args.normalization
            )
        else:
            for method in ("mean", "tech_duplicate"):
                filenames = (METRIC_FILE,) if args.skip_metrics else ("adata_pred.h5ad", "adata_real.h5ad")
                for filename in filenames:
                    required_path = dataset_dir / method / filename
                    if not required_path.is_file():
                        raise FileNotFoundError(required_path)
        if not args.skip_metrics:
            run_metrics(dataset_dir, args.threads)
        result = calculate_drf(
            dataset_dir / "tech_duplicate" / METRIC_FILE,
            dataset_dir / "mean" / METRIC_FILE,
            dataset_dir / "DRF.csv",
        )
        summary = result.rename_axis("metric").reset_index()
        summary.insert(0, "dataset", dataset_name)
        summaries.append(summary)
    pd.concat(summaries, ignore_index=True).to_csv(
        args.output_root / "DRF_summary.csv", index=False
    )
    print(f"Done. Outputs: {args.output_root}")


if __name__ == "__main__":
    main()
