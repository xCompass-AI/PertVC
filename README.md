# PertVC

Python utilities for evaluating single-cell perturbation predictions and calculating DRF from positive and negative baselines.

## Packages

| Package | Purpose | Documentation |
| --- | --- | --- |
| `drf_calculator_package` | Construct baselines, evaluate their metrics, and calculate DRF | [DRF calculation](./drf_calculator_package/README.md) |
| `metrics_calculator_package` | Evaluate existing predicted and reference expression datasets | [Metrics calculation](./metrics_calculator_package/README.md) |

Both packages contain Python scripts and can be used independently. No notebooks, input datasets, or generated results are included.

## Getting Started

Use Python 3.11 and activate your intended Python environment. For the full DRF workflow, start from the repository root:

```sh
cd drf_calculator_package
python -m pip install -r requirements-local.txt
```

Then follow the package README to provide input data and run the pipeline. To evaluate existing predictions without building baselines, use `metrics_calculator_package` instead.

Installing cell-eval requires Git and an internet connection. Example paths in the documentation are relative to the selected package directory. Dependencies are not version-pinned; use the original experiment environment when strict reproducibility is required.

## Baseline Overview

- **Positive baseline:** equally sized, nonoverlapping subsets of experimental cells from the same perturbation, treated as technical duplicates.
- **Negative baseline:** a shared global expression mean calculated only from prediction subsets, without using held-out reference cells.
- **DRF:** `(positive_score - negative_score) / (ideal_score - negative_score)`, using the metric-specific ideal values documented in the DRF package.

See the package documentation for preprocessing requirements, implementation details, and limitations.
