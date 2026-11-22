"""Train, validation and query partitions shared by the Fig. 2 adapters."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .expression import CONTROL, write_predictions


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--cohort", required=True, type=Path)
    cli.add_argument(
        "--source",
        action="append",
        default=[],
        type=Path,
        help="Additional prepared source-cell H5AD for multi-context training (repeatable)",
    )
    cli.add_argument("--output", required=True, type=Path)
    return cli


def components(label):
    parts = tuple(str(label).split("+"))
    if not all(parts) or len(parts) != len(set(parts)) or CONTROL in parts:
        raise ValueError(f"Invalid single-gene or combination label: {label!r}")
    return parts


def expression(a, rows, cols=slice(None)):
    x = a.X[rows][:, cols]
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


@contextmanager
def run_directory(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        yield stage
        (stage / "settings.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n"
        )
        stage.rename(out)


class Benchmark:
    def __init__(self, cohort, sources=()):
        split = json.loads((cohort / "targets.json").read_text())
        names = split["train"] + split["val"] + split["test"]
        if (
            CONTROL in names
            or len(names) != len(set(names))
            or not all(split[k] for k in ("train", "val", "test"))
        ):
            raise ValueError(
                "Expected nonempty disjoint train, validation and test targets"
            )
        # Opposite orderings of the same pair must not cross split boundaries.
        canonical = [tuple(sorted(components(t))) for t in names]
        if len(set(canonical)) != len(canonical):
            raise ValueError("Use one consistent label order for each perturbation")
        self.ref = ad.read_h5ad(cohort / "adata_real.h5ad")
        self.genes = self.ref.var_names
        self.tests = split["test"]
        self.target_contexts = set(self.ref.obs.cell_type)
        if not self.genes.is_unique or set(self.ref.obs.target_gene) != {
            CONTROL,
            *self.tests,
        }:
            raise ValueError("Reference targets or gene names disagree with the cohort")
        chunks = []
        for i, path in enumerate([cohort / "cohort.h5ad", *sources]):
            a = ad.read_h5ad(path, backed="r")
            try:
                genes = pd.Index(a.var.get("gene_name", a.var_names))
                order = genes.get_indexer(self.genes)
                if (order < 0).any():
                    raise ValueError(f"Missing reference genes in {path}")
                obs = a.obs[["cell_type", "target_gene"]].copy()
                if obs.isna().any().any():
                    raise ValueError(f"Incomplete labels in {path}")
                if i and set(obs.cell_type) & self.target_contexts:
                    raise ValueError(
                        "Additional sources must exclude the evaluation cell type"
                    )
                obs["partition"] = "train"
                if i == 0:
                    if (
                        set(obs.target_gene) != {CONTROL, *names}
                        or set(obs.cell_type) != self.target_contexts
                    ):
                        raise ValueError(
                            "Prepared cohort does not match the holdout or target lists"
                        )
                    obs.loc[obs.target_gene.isin(split["val"]), "partition"] = "val"
                    obs.loc[obs.target_gene.isin(self.tests), "partition"] = "test"
                obs.loc[obs.target_gene == CONTROL, "partition"] = "control"
                rows = np.flatnonzero(obs.partition != "test")
                data = sparse.csr_matrix(a.X[rows], dtype=np.float32)[:, order]
                if not np.isfinite(data.data).all() or (data.data < 0).any():
                    raise ValueError(
                        "Expected nonnegative finite log-normalized expression"
                    )
                obs = obs.iloc[rows].copy()
                obs["dataset"] = i
                chunks.append(ad.AnnData(data, obs=obs, var=self.ref.var.copy()))
            finally:
                a.file.close()
        self.fit = ad.concat(chunks, index_unique=":", merge="same")
        self.labels = self.fit.obs.target_gene.to_numpy()
        self.train = np.flatnonzero(self.fit.obs.partition == "train")
        self.val = np.flatnonzero(self.fit.obs.partition == "val")
        self.groups = self.fit.obs.groupby(
            ["dataset", "cell_type"], observed=True
        ).indices
        self.ctrl_pool = {}
        self.group_id = np.empty(self.fit.n_obs, dtype=int)
        for group_id, rows in enumerate(self.groups.values()):
            self.group_id[rows] = group_id
            controls = rows[self.labels[rows] == CONTROL]
            if not len(controls):
                raise ValueError(
                    "Each source dataset and cell type needs matched controls"
                )
            self.ctrl_pool[group_id] = controls
        self.target_genes = sorted(
            {
                g
                for t in set(self.labels) | set(self.tests)
                if t != CONTROL
                for g in components(t)
            }
        )
        self.observed_controls = (self.ref.obs.target_gene == CONTROL).to_numpy()

    def panel(self, vocabulary, limit=None, *, require_target_tokens=False):
        """Rank modeled genes by training variance, optionally reserving target tokens."""
        valid = self.genes.isin(vocabulary)
        targets = self.genes.isin(self.target_genes if require_target_tokens else [])
        missing = set(self.target_genes) - set(self.genes[valid])
        if require_target_tokens and missing:
            raise ValueError(
                f"Targets missing from expression or model vocabulary: {sorted(missing)}"
            )
        if not valid.any() or (limit is not None and limit < 1):
            raise ValueError("The modeled panel must contain at least one gene")
        if limit is None or valid.sum() <= limit:
            return np.flatnonzero(valid)
        if limit < targets.sum():
            raise ValueError(
                "--panel-size must accommodate all perturbation target genes"
            )
        x = self.fit.X[self.train].astype(np.float64)
        var = np.asarray(x.power(2).mean(0) - np.square(x.mean(0))).ravel()
        options = np.flatnonzero(valid & ~targets)
        selected = options[
            np.argsort(-var[options], kind="stable")[: limit - targets.sum()]
        ]
        return np.sort(np.r_[np.flatnonzero(targets), selected])

    def paired_controls(self, rows, rng):
        return np.array([rng.choice(self.ctrl_pool[g]) for g in self.group_id[rows]])

    def export(self, stage, predict):
        result = np.empty(self.ref.shape, dtype=np.float32)
        result[self.observed_controls] = expression(self.ref, self.observed_controls)
        for (context, label), rows in self.ref.obs.groupby(
            ["cell_type", "target_gene"], observed=True
        ).indices.items():
            if label == CONTROL:
                continue
            controls = np.flatnonzero(
                self.observed_controls & (self.ref.obs.cell_type == context)
            )
            if not len(controls):
                raise ValueError(f"No reference controls for {context}")
            result[rows] = predict(context, label, len(rows), controls)
        write_predictions(result, self.ref, stage / "adata_pred.h5ad")
