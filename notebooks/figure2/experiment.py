"""Train and score the exact method roster shown in Figure 2c–e."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from cell_eval import MetricsEvaluator, metrics_registry
from scipy import sparse

from pertvc.metrics.calculate_metrics import grouped_means
from reproduce.utils.combinations import coverage_subsets
from reproduce.utils.expression import CONTROL, write_predictions

from . import COHORT, COLUMNS, METRICS


def command(module, args, log):
    env = os.environ | {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "POLARS_MAX_THREADS": "2",
        "WANDB_MODE": "disabled",
        "PYTHONHASHSEED": "42",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", module, *map(str, args)]
    with log.open("w") as file:
        print(json.dumps(argv), file=file, flush=True)
        proc = subprocess.run(
            argv, env=env, stdout=file, stderr=subprocess.STDOUT, check=False
        )
    if proc.returncode:
        raise RuntimeError(f"{module} failed. See {log}\n{log.read_text()[-3000:]}")


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def align_pertvc(generated, ref, path):
    # Prediction and measurement are independent cells. Only controls have barcodes
    # in common. Within a treated label the subsequent metrics use populations.
    result = np.empty(ref.shape, np.float32)
    for label, rows in ref.obs.groupby("target_gene", observed=True).indices.items():
        group = generated[generated.obs.target_gene == label]
        if len(group) != len(rows):
            raise ValueError(f"Different cell counts for {label}")
        if label == CONTROL:
            order = pd.Index(group.obs.source_control).get_indexer(ref.obs_names[rows])
            assert (order >= 0).all()
            group = group[order]
        result[rows] = dense(group.X)
    write_predictions(result, ref, path)


def fit(scenario, method, inputs, out, assets):
    cohort = inputs / COHORT[scenario]
    out = out.resolve()
    common = ["--cohort", cohort, "--output", out]
    sources = []
    if scenario == "H1 multi":
        for name in ["Jurkat", "K562-GWPS", "K562", "RPE1"]:
            sources += ["--source", inputs / f"{name}.h5ad"]
    steps = 100
    features = inputs / "features.pt"
    log = out.with_suffix(".log")
    if method == "PertVC":
        out.mkdir(parents=True)
        command(
            "pertvc.train",
            [
                "--split",
                cohort / "split.toml",
                "--pert-features",
                features,
                "--output",
                out / "model",
                "--preset",
                "hhx-final",
                "--backbone",
                "unet",
                "--hidden-dim",
                96,
                "--decoder-width",
                128,
                "--cells",
                8,
                "--batch-size",
                4,
                "--workers",
                0,
                "--max-steps",
                steps,
                "--val-every",
                steps,
                "--seed",
                42,
            ],
            log,
        )
        ref = ad.read_h5ad(cohort / "adata_real.h5ad")
        targets = json.loads((cohort / "targets.json").read_text())["test"]
        command(
            "pertvc.generate",
            [
                "--input",
                cohort / "adata_real.h5ad",
                "--checkpoint",
                out / "model/final.ckpt",
                "--targets",
                *targets,
                "--pert-features",
                features,
                "--output",
                out / "generated.h5ad",
                "--device",
                "cuda",
            ],
            out / "generate.log",
        )
        align_pertvc(ad.read_h5ad(out / "generated.h5ad"), ref, out / "adata_pred.h5ad")
    elif method == "STATE":
        # split.toml includes all four source datasets in the multi-context run.
        command(
            "reproduce.state",
            common
            + [
                "--pert-features",
                features,
                "--steps",
                steps,
                "--cells",
                8,
                "--batch-size",
                4,
                "--workers",
                0,
            ],
            log,
        )
    elif method == "Linear" and scenario == "H1 single":
        command("reproduce.linear", common, log)
    elif method in {"Linear", "PerturbMean"}:
        module = (
            "reproduce.linear.additive"
            if method == "Linear"
            else "reproduce.perturbmean"
        )
        command(module, common + sources, log)
    elif method == "ContextMean":
        command("reproduce.contextmean", common + sources, log)
    else:
        module, options = {
            "GEARS": (
                "gears.figure2",
                ["--gene2go", assets / "gene2go_all.pkl", "--batch-size", 16],
            ),
            "scGPT": (
                "scgpt",
                [
                    "--model-dir",
                    assets / "scGPT-human",
                    "--max-seq-len",
                    128,
                    "--batch-size",
                    8,
                ],
            ),
            "scFoundation": (
                "scfoundation",
                [
                    "--foundation-repo",
                    assets / "scFoundation",
                    "--checkpoint",
                    assets / "models.ckpt",
                    "--gene2go",
                    assets / "gene2go_all.pkl",
                    "--batch-size",
                    4,
                ],
            ),
            "STAMP": (
                "stamp",
                [
                    "--stamp-repo",
                    assets / "STAMP",
                    "--model-dir",
                    assets / "scGPT-human",
                    "--batch-size",
                    16,
                ],
            ),
        }[method]
        command(
            f"reproduce.{module}",
            common
            + sources
            + options
            + ["--panel-size", 512, "--epochs", 2, "--device", "cuda"],
            log,
        )


def check_pair(pred, real):
    assert pred.obs_names.equals(real.obs_names) and pred.var_names.equals(
        real.var_names
    )
    assert np.array_equal(
        pred.obs.target_gene.to_numpy(), real.obs.target_gene.to_numpy()
    )
    x = dense(pred.X)
    assert np.isfinite(x).all() and (x >= 0).all()
    mask = real.obs.target_gene.eq(CONTROL).to_numpy()
    np.testing.assert_array_equal(x[mask], dense(real.X[mask]))


def score(pred, real, folder):
    """Five official cell-eval metrics and the per-gene mean in the equation on manuscript line 637."""
    folder.mkdir(parents=True, exist_ok=True)
    check_pair(pred, real)
    evaluator = MetricsEvaluator(
        adata_pred=pred,
        adata_real=real,
        control_pert=CONTROL,
        pert_col="target_gene",
        num_threads=2,
        outdir=str(folder),
    )
    table, _ = evaluator.compute(
        skip_metrics=sorted(set(metrics_registry.list_metrics()) - COLUMNS.keys()),
        break_on_error=True,
        write_csv=False,
    )
    per = (
        table.to_pandas()
        .set_index("perturbation")
        .reindex(sorted(set(real.obs.target_gene) - {CONTROL}))
    )
    # DE scores against observed controls; the paper divides by G after min–max
    # scaling |score| and squaring. The general repository scorer uses a different denominator.
    a = real.copy()
    a.obs["target_gene"] = a.obs.target_gene.astype(
        "category"
    ).cat.remove_unused_categories()
    sc.tl.rank_genes_groups(
        a, groupby="target_gene", reference=CONTROL, method="t-test", use_raw=False
    )
    stats = a.uns["rank_genes_groups"]
    real_keys, real_means = grouped_means(real, "target_gene")
    pred_keys, pred_means = grouped_means(pred, "target_gene")
    assert np.array_equal(real_keys, pred_keys)
    for i, t in enumerate(real_keys):
        if t == CONTROL:
            continue
        scores = (
            pd.Series(np.abs(stats["scores"][t]), index=stats["names"][t])
            .loc[a.var_names]
            .to_numpy()
        )
        w = ((scores - scores.min()) / (np.ptp(scores) + 1e-8)) ** 2
        per.loc[t, "wMSE"] = np.mean(w * (real_means[i] - pred_means[i]) ** 2)
    per = per.rename(columns=COLUMNS).reindex(columns=METRICS)
    per.to_csv(folder / "per_target.csv")
    return per.mean()


def evaluate(scenario, method, inputs, out, *, prediction_path=None):
    cohort = inputs / COHORT[scenario]
    real = ad.read_h5ad(cohort / "adata_real.h5ad")
    pred = ad.read_h5ad(prediction_path or out / "adata_pred.h5ad")
    check_pair(pred, real)
    groups = {scenario: sorted(set(real.obs.target_gene) - {CONTROL})}
    if scenario == "Norman":
        split = json.loads((cohort / "targets.json").read_text())
        groups = coverage_subsets(split)
        assert all(len(targets) >= 2 for targets in groups.values())
        assert set().union(*groups.values()) == set(split["test"])
        (out / "subsets.json").write_text(json.dumps(groups, indent=2))
    rows = []
    for name, labels in groups.items():
        keep = real.obs.target_gene.isin([CONTROL, *labels]).to_numpy()
        values = score(pred[keep].copy(), real[keep].copy(), out / "metrics" / name)
        rows.append({"scenario": name, "method": method, **values.to_dict()})
    return rows


def run_method(scenario, method, inputs, run, assets):
    """Resume a completed method or fit it and publish its scores after validation."""
    folder = run / COHORT[scenario] / method
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "completed.json"
    if record.is_file():
        previous = json.loads(record.read_text())
        if (
            Path(previous["inputs"]) != inputs
            or not (Path(previous["output"]) / "adata_pred.h5ad").is_file()
        ):
            raise ValueError(
                f"Saved result does not match the requested inputs: {record}"
            )
        return previous["rows"]

    attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
    out = attempt / "fit"
    started = time.monotonic()
    fit(scenario, method, inputs, out, assets)
    frame = pd.DataFrame(evaluate(scenario, method, inputs, out))
    rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
    staged = attempt / "completed.json"
    staged.write_text(
        json.dumps(
            {
                "inputs": str(inputs),
                "output": str(out),
                "rows": rows,
                "seconds": round(time.monotonic() - started, 1),
            },
            indent=2,
            allow_nan=False,
        )
    )
    staged.replace(record)
    return rows
