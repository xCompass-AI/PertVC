"""Build the matched, bounded Figure 2 cohorts from real single-cell screens."""

import gc
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import PCA

from data_preprocess.normalize_log1p import normalize_log1p
from data_preprocess.state_embeddings import StateEncoder
from pertvc.gene_embeddings import load_rows
from reproduce.utils.expression import CONTROL

from .norman import convert

SOURCES = ("Jurkat", "K562-GWPS", "K562", "RPE1")
PANEL = 512
TEST_CELLS = 40


def draw(rng, options, n):
    return sorted(rng.choice(sorted(options), n, replace=False).tolist())


def sample(path, context, target_col, batch_col, reference, choose, exclude=()):
    """Read only sampled expression rows, sum duplicate symbols, then normalize."""
    src = ad.read_h5ad(path, backed="r")
    try:
        obs = src.obs
        available = ~obs.index.isin(exclude)
        labels = obs[target_col].astype(str).to_numpy()
        counts = pd.Series(labels[available]).value_counts().to_dict()
        requested, rng = choose(counts)
        selection = np.sort(
            np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(available & (labels == t)), count, replace=False
                    )
                    for t, count in requested.items()
                ]
            )
        )
        symbols = src.var.get("gene_name", src.var_names)
        dest = reference.get_indexer(symbols)
        keep = np.flatnonzero(dest >= 0)
        projection = sparse.csr_matrix(
            (np.ones(len(keep), dtype=np.float32), (keep, dest[keep])),
            shape=(src.n_vars, len(reference)),
        )
        # Dense sources on gpue can span tens of GB. Never materialize all rows.
        x = sparse.csr_matrix(src.X[selection], dtype=np.float32) @ projection
        if not (
            np.isfinite(x.data).all()
            and (x.data >= 0).all()
            and np.equal(x.data, np.floor(x.data)).all()
        ):
            raise ValueError(f"Expected raw counts in {path}")
        frame = pd.DataFrame(
            index=pd.Index(obs.index[selection].tolist(), dtype=object)
        )
        frame["target_gene"] = pd.Categorical(labels[selection])
        frame["cell_type"] = pd.Categorical([context] * len(frame))
        frame["batch_var"] = pd.Categorical(obs[batch_col].iloc[selection].astype(str))
        var = pd.DataFrame(
            {"gene_name": reference.to_numpy(dtype=object)}, index=reference
        )
        return normalize_log1p(ad.AnnData(x.tocsr(), obs=frame, var=var))
    finally:
        src.file.close()


def h1_samples(raw, ref, vocabulary, rng):
    samples, split, seen = [], {}, set()
    for partition, filename, n_targets, n_cells, n_ctrl in [
        ("train", "Training", 16, 16, 48),
        ("val", "Validation", 3, 16, 0),
        ("test", "Test", 8, TEST_CELLS, TEST_CELLS),
    ]:

        def choose(
            counts,
            n_cells=n_cells,
            n_targets=n_targets,
            n_ctrl=n_ctrl,
            partition=partition,
        ):
            eligible = [k for k in vocabulary if counts.get(k, 0) >= n_cells]
            labels = draw(rng, eligible, n_targets)
            split[partition] = labels
            requests = dict.fromkeys(labels, n_cells)
            if n_ctrl:
                requests[CONTROL] = n_ctrl
            return requests, rng

        a = sample(
            raw / f"adata_{filename}.h5ad",
            "ARC_H1",
            "target_gene",
            "batch",
            ref,
            choose,
            seen,
        )
        seen.update(a.obs_names)
        a.obs["partition"] = partition
        samples.append(a)
    assert all(
        set(split[t]).isdisjoint(split[u])
        for t, u in [("train", "test"), ("val", "test"), ("train", "val")]
    )
    return ad.concat(samples, merge="same"), split


def norman_samples(raw, ref, vocabulary, rng):
    split = {}

    def choose(counts):
        singles = sorted(g for g in vocabulary if counts.get(g, 0) >= 16)
        pairs = sorted(
            t
            for t, n in counts.items()
            if n >= TEST_CELLS
            and len(t.split("+")) == 2
            and set(t.split("+")) <= vocabulary
        )
        # Fix single-gene training coverage before drawing any held-out pairs.
        singles = set(draw(rng, singles, 32))
        tests = []
        for n_seen in (0, 1, 2):
            candidates = [
                t for t in pairs if len(set(t.split("+")) & singles) == n_seen
            ]
            tests.extend(draw(rng, candidates, 4))
        remaining = set(pairs) - set(tests)
        val = draw(rng, remaining, 3)
        train = sorted(singles | set(draw(rng, remaining - set(val), 6)))
        split.update(train=train, val=val, test=sorted(tests))
        return (
            dict.fromkeys(train + val, 16)
            | dict.fromkeys(tests, TEST_CELLS)
            | {CONTROL: 48 + TEST_CELLS}
        ), rng

    a = sample(
        convert(raw / "norman"), "Norman", "target_gene", "gemgroup", ref, choose
    )
    part = {t: k for k, names in split.items() for t in names}
    a.obs["partition"] = [part.get(t, "train") for t in a.obs.target_gene]
    controls = np.flatnonzero(a.obs.target_gene == CONTROL)
    a.obs.iloc[
        rng.choice(controls, TEST_CELLS, replace=False),
        a.obs.columns.get_loc("partition"),
    ] = "test"
    return a, split


def write_model_data(a, path):
    # cell-load reads ordinary HDF5 string datasets for barcodes and gene names.
    a.obs_names = pd.Index(a.obs_names.to_numpy(dtype=object), dtype=object, name=None)
    a.var_names = pd.Index(a.var_names.to_numpy(dtype=object), dtype=object, name=None)
    a.var["gene_name"] = a.var_names.to_numpy(dtype=object)
    a.write_h5ad(path)


def store_cohort(root, name, a, split, extra):
    """Select the sample panel using training variance and reserve target tokens."""
    folder = root / name
    folder.mkdir()
    symbols = {
        g
        for t in list(a.obs.target_gene) + list(extra)
        if t != CONTROL
        for g in t.split("+")
    }
    training = a.obs.partition.eq("train")
    x = a.X[training.to_numpy()].astype(np.float64)
    variance = np.asarray(x.power(2).mean(0) - np.square(x.mean(0))).ravel()
    reserve = a.var_names.isin(symbols)
    eligible = np.flatnonzero(~reserve)
    add = eligible[
        np.argsort(-variance[eligible], kind="stable")[: PANEL - reserve.sum()]
    ]
    panel = np.sort(np.r_[np.flatnonzero(reserve), add])
    a = a[:, panel].copy()
    test = a.obs.partition.eq("test")
    test_ctrl = test & a.obs.target_gene.eq(CONTROL)
    assert set(a.obs_names[test_ctrl]).isdisjoint(a.obs_names[~test])
    write_model_data(a[~test_ctrl].copy(), folder / "cohort.h5ad")
    write_model_data(a[test].copy(), folder / "adata_real.h5ad")
    (folder / "targets.json").write_text(json.dumps(split, indent=2) + "\n")
    return panel


def make_split(folder, cell_type, split, sources):
    paths = [str((folder / "cohort.h5ad").resolve()), *map(str, sources)]
    inputs = paths[0] if len(paths) == 1 else "{" + ",".join(paths) + "}"
    return (
        f'[datasets]\nfull = {json.dumps(inputs)}\n[training]\nfull = "train"\n'
        f'[fewshot."full.{cell_type}"]\nval = {json.dumps(split["val"])}\n'
        f"test = {json.dumps(split['test'])}\n"
    )


def prepare(root, raw, replogle, embeddings, assets, seed=42):
    """Publish a complete set of cohorts and splits together."""
    destination = Path(root).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new inputs directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "inputs"
        staging.mkdir()
        manifest = _prepare(
            staging, destination, raw, replogle, embeddings, assets, seed
        )
        staging.rename(destination)
    return manifest


def _prepare(root, destination, raw, replogle, embeddings, assets, seed):
    rng = np.random.default_rng(seed)
    ref = pd.Index((raw / "gene_names.csv").read_text().splitlines(), dtype=object)
    assert ref.is_unique and len(ref) == 18080
    with (assets / "gene2go_all.pkl").open("rb") as f:
        go = {g for g, terms in pickle.load(f).items() if len(terms)}
    vocab = set(json.loads((assets / "scGPT-human/vocab.json").read_text()))
    # Use the measured vocabulary shared by the models. PCA is fit solely on
    # external prior vectors for background genes, without expression responses.
    prior_paths = [
        embeddings / f
        for f in (
            "NCBI_UniProt.pt",
            "depmap_crispr_gene_effect.safetensors",
            "ESM2_pert_features.pt",
        )
    ]
    eligible = set(ref) & go & vocab
    banks = []
    for path in prior_paths:
        rows = load_rows(path, sorted(eligible))
        bank = {
            g: r.clone() for g, r in rows.items() if torch.isfinite(r).all() and r.any()
        }
        eligible.intersection_update(bank)
        banks.append(bank)
        del rows
    h1, h1_split = h1_samples(raw, ref, eligible, rng)
    norman, norm_split = norman_samples(raw, ref, eligible, rng)
    lines = {}
    h1_targets = set().union(*h1_split.values())
    for context, path in zip(
        SOURCES,
        [
            raw / "GSE264667_jurkat_raw_singlecell_01.h5ad",
            replogle / "K562_gwps_raw_singlecell_01.h5ad",
            replogle / "K562_essential_raw_singlecell_01.h5ad",
            replogle / "rpe1_raw_singlecell_01.h5ad",
        ],
        strict=True,
    ):

        def choose(counts):
            possible = {t for t in eligible if counts.get(t, 0) >= 12}
            matched = possible & h1_targets
            picked = draw(rng, matched, min(6, len(matched)))
            if len(picked) < 6:
                picked += draw(rng, possible - matched, 6 - len(picked))
            return dict.fromkeys(picked, 12) | {CONTROL: 24}, rng

        lines[context] = sample(path, context, "gene", "gem_group", ref, choose)
    source_labels = {
        t for a in lines.values() for t in a.obs.target_gene if t != CONTROL
    }
    labels = h1_targets.union(*norm_split.values(), source_labels)
    genes = sorted({g for t in labels for g in t.split("+")})
    background = draw(rng, eligible - set(genes), 1024)

    def matrix(names):
        return np.stack([torch.cat([bank[g] for bank in banks]).numpy() for g in names])

    pca = PCA(n_components=256, svd_solver="randomized", random_state=seed).fit(
        matrix(background)
    )
    projected = dict(
        zip(genes, torch.from_numpy(pca.transform(matrix(genes))), strict=True)
    )
    features = {
        t: torch.stack([projected[g] for g in t.split("+")]).mean(0) for t in labels
    }
    features[CONTROL] = torch.zeros(256)
    torch.save(features, root / "features.pt")
    banks.clear()
    del bank
    gc.collect()
    torch.manual_seed(seed)
    model_dir = assets / "SE-600M"
    encoder = StateEncoder(model_dir, model_dir / "se600m_epoch16.ckpt", batch_size=8)
    for a in [h1, norman, *lines.values()]:
        a.obsm["X_state"] = np.vstack(
            [encoder.encode(a[i : i + 128].copy()) for i in range(0, len(a), 128)]
        )
    del encoder
    gc.collect()
    torch.cuda.empty_cache()

    panel = store_cohort(root, "H1", h1, h1_split, source_labels)
    store_cohort(root, "Norman", norman, norm_split, [])
    for name, a in lines.items():
        write_model_data(a[:, panel].copy(), root / f"{name}.h5ad")
    for key, typ, split in [
        ("H1", "ARC_H1", h1_split),
        ("Norman", "Norman", norm_split),
    ]:
        folder = root / key
        (folder / "split.toml").write_text(
            make_split(destination / key, typ, split, [])
        )
    multi = root / "H1_multi"
    multi.mkdir()
    for file in ["cohort.h5ad", "adata_real.h5ad", "targets.json"]:
        (multi / file).hardlink_to(root / "H1" / file)
    sources = [destination / f"{name}.h5ad" for name in SOURCES]
    (multi / "split.toml").write_text(
        make_split(destination / multi.name, "ARC_H1", h1_split, sources)
    )
    manifest = {
        "seed": seed,
        "panel": PANEL,
        "features": [p.name for p in prior_paths],
        "pca_background": background,
        "h1": h1_split,
        "norman": norm_split,
        "cells": {
            name: len(a) for name, a in {"H1": h1, "Norman": norman, **lines}.items()
        },
        "source_targets": {
            k: sorted(set(a.obs.target_gene) - {CONTROL}) for k, a in lines.items()
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
