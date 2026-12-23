"""Model-specific fit and inference workers for the pooled H1 test set."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import distributed as dist

from notebooks.figure2.figure2c import BATCH, read
from reproduce.utils.benchmark import Benchmark, expression
from reproduce.utils.expression import CONTROL, write_predictions


def fitting_data(path, split):
    """Read training rows in bounded blocks. Never materialize held-out expression."""
    src = ad.read_h5ad(path, backed="r")
    try:
        obs = src.obs[["cell_type", "target_gene"]].copy()
        if (
            set(obs.target_gene) != {CONTROL, *split["train"]}
            or obs.cell_type.nunique() != 1
        ):
            raise ValueError("H1 input and target assignments differ")
        pieces = [
            sparse.csr_matrix(src.X[i : i + 4096], dtype=np.float32)
            for i in range(0, len(obs), 4096)
        ]
        obs["dataset"] = 0
        obs["partition"] = np.where(obs.target_gene.eq(CONTROL), "control", "train")
        fit = ad.AnnData(
            sparse.vstack(pieces, format="csr"), obs=obs, var=src.var.copy()
        )
    finally:
        src.file.close()
    train = np.flatnonzero(obs.partition == "train")
    ctrl = np.flatnonzero(obs.partition == "control")
    if not len(ctrl):
        raise ValueError("H1 training controls are missing")
    return SimpleNamespace(
        fit=fit,
        train=train,
        labels=obs.target_gene.to_numpy(),
        ctrl_pool={0: ctrl},
        groups={0: np.arange(len(obs))},
        group_id=np.zeros(len(obs), dtype=int),
        genes=fit.var_names,
        target_genes=sorted(split["train"] + split["test"]),
    )


def fit_linear(cohort, split, stage):
    from importlib.resources import files

    from reproduce.linear.run import training_profiles

    with TemporaryDirectory(dir=stage) as tmp:
        work = Path(tmp)
        source = ad.read_h5ad(cohort / "train.h5ad", backed="r")
        try:
            profiles, variance = training_profiles(source, [CONTROL, *split["train"]])
        finally:
            source.file.close()
        genes = profiles.index
        hvg = genes[np.sort(np.argsort(-variance, kind="stable")[:5000])]
        inputs = genes[genes.isin(hvg.union(split["train"]).union(split["test"]))]
        profiles.loc[inputs].to_csv(work / "profiles.tsv", sep="\t", index_label="gene")
        profiles[[CONTROL]].to_csv(stage / "control.tsv", sep="\t", index_label="gene")
        (work / "hvg.txt").write_text("\n".join(hvg) + "\n")
        (work / "targets.txt").write_text("\n".join(split["test"]) + "\n")
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                files("reproduce.linear") / "fit.R",
            ],
            cwd=work,
            check=True,
        )
        (work / "model.rds").rename(stage / "model.rds")


def linear_predictor(weights, genes, targets):
    # Reconstruct the response using only the persisted ridge fit and control mean.
    code = """
    args <- commandArgs(trailingOnly=TRUE)
    fit <- readRDS(args[1])
    targets <- readLines(args[2])
    pred <- fit$pca$x %*% fit$weights %*% t(fit$target_scores[targets,,drop=FALSE]) + fit$intercept
    write.table(pred, args[3], quote=FALSE, sep="\\t", col.names=NA)
    """
    with TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "predict.R").write_text(code)
        (work / "targets.txt").write_text("\n".join(targets) + "\n")
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                work / "predict.R",
                weights / "model.rds",
                work / "targets.txt",
                work / "pred.tsv",
            ],
            check=True,
        )
        table = pd.read_csv(
            work / "pred.tsv", index_col=0, sep="\t", keep_default_na=False
        )
    baseline = pd.read_csv(
        weights / "control.tsv", index_col=0, sep="\t", keep_default_na=False
    )
    means = baseline.loc[genes, CONTROL].to_numpy(dtype="float32")
    panel = gene_indices(genes, table.index)

    def predict(target, n):
        out = means.copy()
        out[panel] = table[target].to_numpy()
        return out

    return predict


def gene_indices(genes, panel):
    indices = genes.get_indexer(panel)
    if (indices < 0).any() or len(set(indices)) != len(indices):
        raise ValueError("Checkpoint gene panel disagrees with the H1 reference")
    return indices


def stamp(args, data, weights=None):
    from reproduce.stamp.run import level_data, losses
    from reproduce.utils.scgpt_weights import load_weights
    from reproduce.utils.upstream import load_module

    torch.manual_seed(888)
    vocab, pretrained = load_weights(args.assets / "scGPT-human")
    embedding = pretrained["encoder.embedding.weight"].float()
    del pretrained
    panel = (
        Benchmark.panel(data, vocab, 5000)
        if weights is None
        else gene_indices(data.genes, (weights / "genes.txt").read_text().splitlines())
    )
    genes = data.genes[panel]

    def embed(target):
        return embedding[vocab[target]]

    upstream = load_module("stamp_modules", args.assets / "STAMP/stamp/Modules.py")
    model = upstream.TaskCombineLayer_multi_task(
        embedding.shape[1],
        len(panel),
        gene_embedding_notebook=embedding[[vocab[g] for g in genes]].to(args.device),
    ).to(args.device)
    if weights is not None:
        model.load_state_dict(load(weights / "model.pt"))
        model.first_level_layer.load_state_dict(load(weights / "deg.pt"))
        model.eval()

        def predict(target, n):
            x = embed(target)[None].to(args.device)
            mask = model.first_level_layer(x) >= 0.5
            direction, _, hidden = model.second_level_layer(mask, x)
            ratios, _ = model.third_level_layer(hidden, mask)
            lr = ratios.flatten().log().abs()
            signed = torch.where(direction.flatten() >= 0.5, lr, -lr)
            scale = torch.where(mask.flatten(), signed.exp(), 1.0).cpu().numpy()
            base = data.mean.copy()
            base[panel] = np.log1p(np.expm1(base[panel]) * scale)
            return base

        return predict
    levels = level_data(data, panel, "train", embed, 0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    for ix in torch.randperm(len(levels[0])).split(64):
        a, b, c = losses(model, *(value[ix].to(args.device) for value in levels))
        loss = 0.1 * a + 0.5 * b + 0.4 * c
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite STAMP loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), args.stage / "model.pt")
    torch.save(model.first_level_layer.state_dict(), args.stage / "deg.pt")
    (args.stage / "genes.txt").write_text("\n".join(genes) + "\n")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def correlation(data, panel):
    """Use blocked FP64 products for the training-only GEARS graph."""
    n = data.fit.n_obs
    g = len(panel)
    gram = np.zeros((g, g), dtype="float64")
    total = np.zeros(g, dtype="float64")
    for i in range(0, n, 4096):
        block = data.fit.X[i : i + 4096][:, panel].toarray().astype("float64")
        total += block.sum(axis=0)
        gram += block.T @ block
    mean = total / n
    std = np.sqrt(np.maximum(gram.diagonal() / n - mean**2, 0))
    edges, weights = [], []
    for dest in range(g):
        denom = std[dest] * std
        cov = gram[dest] / n - mean[dest] * mean
        scores = np.abs(np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0))
        top = np.argsort(-scores, kind="stable")[:21]
        for src in top[scores[top] > 0.4]:
            edges.append((src, dest))
            weights.append(scores[src])
    return torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T, torch.tensor(
        weights, dtype=torch.float32
    )


def cell_model(args, name, data, checkpoint=None):
    """Build the same gene axis for fitting and inference, restoring saved graph buffers."""
    panel = (
        gene_indices(data.genes, checkpoint["genes"])
        if checkpoint is not None
        else None
    )
    if name == "scGPT":
        from reproduce.scgpt.run import PerturbationGenerator
        from reproduce.utils.scgpt_weights import load_weights

        path = args.assets / "scGPT-human"
        vocab, initial = load_weights(path)
        if panel is None:
            panel = Benchmark.panel(data, vocab, require_target_tokens=True)
        model = PerturbationGenerator(
            read(path / "args.json"), vocab, initial, data.genes[panel], 1536
        )
    else:
        cfg = SimpleNamespace(
            device=args.device,
            gene2go=args.assets / "gene2go_all.pkl",
            foundation_repo=args.assets / "scFoundation",
            checkpoint=args.assets / "models.ckpt",
        )
        if name == "GEARS":
            from reproduce.gears.figure2 import GraphResponse

            if panel is None:
                panel = Benchmark.panel(data, data.genes, 5000)
        elif name == "scFoundation":
            from reproduce.scfoundation.run import FoundationGEARS

            torch.backends.mha.set_fastpath_enabled(False)
            index = cfg.foundation_repo / "model/OS_scRNA_gene_index.19264.tsv"
            vocab = pd.Index(
                pd.read_csv(index, sep="\t").sort_values("index").gene_name
            )
            if panel is None:
                panel = Benchmark.panel(data, vocab)
        else:
            raise ValueError(name)
        if checkpoint is None:
            if dist.is_initialized():
                # Compute the full training graph only on rank zero.
                path = args.stage / "graph.pt"
                if dist.get_rank() == 0:
                    torch.save(correlation(data, panel), path)
                dist.barrier()
                graph = load(path)
                dist.barrier()
                if dist.get_rank() == 0:
                    path.unlink()
            else:
                graph = correlation(data, panel)
        else:
            state = checkpoint["model"]
            graph = (
                state["edges"],
                state["weights" if name == "GEARS" else "edge_weights"],
            )
        model = (
            GraphResponse(data, panel, cfg, graph=graph)
            if name == "GEARS"
            else FoundationGEARS(cfg, data, panel, vocab, graph=graph)
        )
    if checkpoint is not None:
        missing, extra = model.load_state_dict(checkpoint["model"], strict=False)
        if extra or any(
            not (
                name == "scFoundation"
                and k.startswith("head.singlecell_model.backbone.")
            )
            for k in missing
        ):
            raise ValueError(f"Incomplete {name} checkpoint")
    return model.to(args.device), panel


def training_pairs(train, controls, name):
    rng = np.random.default_rng(42)
    rows = rng.permutation(train)
    if name == "scFoundation":
        rows = rows[:4000]
        if len(rows) != 4000:
            raise ValueError(
                "scFoundation needs 4,000 training cells for 1,000 DDP steps"
            )
    pairs = np.asarray([rng.choice(controls) for _ in rows])
    return rows, pairs, rng


def train_cells(args, name, data):
    from reproduce.utils.gears import GEARSObjective

    distributed = name == "scFoundation"
    rank = dist.get_rank() if distributed else 0
    size = 2 if distributed else 1
    torch.manual_seed(42)
    model, panel = cell_model(args, name, data)
    objective = None if name == "scGPT" else GEARSObjective(data, panel, args.device)
    net = (
        torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank], find_unused_parameters=True
        )
        if distributed
        else model
    )
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4 if name == "scGPT" else 1e-3)
    rows, controls, rng = training_pairs(data.train, data.ctrl_pool[0], name)
    batch = BATCH[name]
    step = 0
    for start in range(0, len(rows), batch * size):
        pos = start + rank * batch
        ix = rows[pos : pos + batch]
        x = expression(data.fit, controls[pos : pos + batch])
        tags = [[model.target_index[g]] for g in data.labels[ix]]
        y = torch.as_tensor(expression(data.fit, ix, panel), device=args.device)
        optimizer.zero_grad()
        pred, cols = net(
            torch.as_tensor(x[:, panel], device=args.device), tags, x.sum(axis=1)
        )
        loss = (
            (pred - y[:, cols]).square().mean()
            if objective is None
            else objective(pred, y[:, cols], ix)
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {name}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if rank == 0 and (step == 1 or step % 100 == 0):
            print(name, step, float(loss), flush=True)
    if rank == 0:
        state = {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith("head.singlecell_model.backbone.")
        }
        checkpoint = {
            "model": state,
            "genes": data.genes[panel].tolist(),
            "global_step": step,
            "rng": rng.bit_generator.state,
            "world_size": size,
            "local_batch": batch,
            "global_batch": batch * size,
            "training_rows": len(rows),
        }
        if distributed:
            if step != 1000:
                raise RuntimeError("Invalid synchronized step count")
        else:
            checkpoint["epoch"] = 1
        torch.save(checkpoint, args.stage / "model.pt")


def train(args, name, split):
    cohort = args.data / "H1"
    if name == "Linear":
        return fit_linear(cohort, split, args.stage)
    if name == "scFoundation":
        from datetime import timedelta

        if (
            args.device != "cuda"
            or torch.cuda.device_count() < 2
            or int(os.environ.get("WORLD_SIZE", "0")) != 2
        ):
            raise RuntimeError("Select two GPUs for the scFoundation training worker")
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        args.device = f"cuda:{rank}"
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        data = fitting_data(cohort / "train.h5ad", split)
        if name == "ContextMean":
            mean = np.asarray(data.fit.X[data.train].mean(0)).ravel()
            pd.DataFrame(
                {data.fit.obs.cell_type.iloc[0]: mean}, index=data.genes
            ).to_csv(args.stage / "context_means.tsv", sep="\t")
        elif name == "STAMP":
            stamp(args, data)
        else:
            train_cells(args, name, data)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def query_data(cohort, split):
    """Load only control expression, with the reference axes for output alignment."""
    ref = ad.read_h5ad(cohort / "test.h5ad", backed="r")
    try:
        obs, var = ref.obs.copy(), ref.var.copy()
        if (
            set(obs.target_gene) != {CONTROL, *split["test"]}
            or obs.cell_type.nunique() != 1
        ):
            raise ValueError("Unexpected H1 reference targets")
        rows = np.flatnonzero(obs.target_gene == CONTROL)
        x = sparse.vstack(
            [
                sparse.csr_matrix(ref.X[ix[0] : ix[-1] + 1][ix - ix[0]])
                for ix in np.array_split(rows, max(1, len(rows) // 256))
            ],
            format="csr",
        )
        controls = ad.AnnData(
            x,
            obs=obs.iloc[rows].copy(),
            var=var.copy(),
            obsm={"X_state": ref.obsm["X_state"][rows]},
        )
    finally:
        ref.file.close()
    return SimpleNamespace(
        ref=ad.AnnData(obs=obs, var=var),
        ctrl=controls,
        rows=rows,
        mean=np.asarray(x.mean(0)).ravel(),
        genes=var.index,
        target_genes=sorted(split["train"] + split["test"]),
    )


def pertvc_predictor(args, data, weights):
    from pertvc.generate import generate_expression
    from pertvc.train import TrainingModule

    model = (
        TrainingModule.load_from_checkpoint(
            weights / "model/final.ckpt", map_location="cpu"
        )
        .eval()
        .to(args.device)
    )
    features = load(args.data / "features.pt")
    rng = np.random.default_rng(42)

    def predict(target, n):
        ix = rng.choice(len(data.rows), n, replace=n > len(data.rows))
        controls = data.ctrl[ix].copy()
        controls.X = controls.X.toarray()
        generated = generate_expression(model, controls, features, [target])
        return expression(generated, np.arange(n, 2 * n))

    return predict


def cell_predictor(args, name, data, weights):
    ck = load(weights / "model.pt")
    if name == "scFoundation" and (
        ck["global_step"],
        ck["world_size"],
        ck["training_rows"],
    ) != (1000, 2, 4000):
        raise ValueError("Expected a two-GPU scFoundation checkpoint at step 1,000")
    model, panel = cell_model(args, name, data, ck)
    model.eval()
    rng = np.random.default_rng()
    if "rng" in ck:
        rng.bit_generator.state = ck["rng"]
    else:
        # The initial published checkpoints predate the RNG field.
        cohort = ad.read_h5ad(args.data / "H1/train.h5ad", backed="r")
        try:
            labels = cohort.obs.target_gene
            train = np.flatnonzero(labels != CONTROL)
            ctrl = np.flatnonzero(labels == CONTROL)
        finally:
            cohort.file.close()
        _, _, rng = training_pairs(train, ctrl, name)

    def predict(target, n):
        draw = rng.choice(len(data.rows), size=n)
        out = np.tile(data.mean, (n, 1))
        for i in range(0, n, BATCH[name]):
            x = expression(data.ctrl, draw[i : i + BATCH[name]])
            tags = [[model.target_index[target]] for _ in x]
            pred, _ = model(
                torch.as_tensor(x[:, panel], device=args.device), tags, x.sum(axis=1)
            )
            out[i : i + len(x), panel] = pred.cpu().numpy()
        return out

    return predict


@torch.no_grad()
def predict(args, name, split):
    weights = args.out / "weights" / name
    cohort = args.data / "H1"
    if name == "STATE":
        from reproduce.state.run import predict_state

        return predict_state(
            cohort,
            weights / "model",
            args.data / "features.pt",
            args.stage,
            42,
            reference_file="test.h5ad",
        )
    data = query_data(cohort, split)
    if name == "ContextMean":
        means = pd.read_csv(
            weights / "context_means.tsv", sep="\t", index_col=0, keep_default_na=False
        )
        center = means.loc[data.genes, data.ctrl.obs.cell_type.iloc[0]].to_numpy(
            dtype="float32"
        )

        def predictor(target, n):
            return center
    elif name == "Linear":
        predictor = linear_predictor(weights, data.genes, split["test"])
    elif name == "PertVC":
        predictor = pertvc_predictor(args, data, weights)
    elif name == "STAMP":
        predictor = stamp(args, data, weights)
    else:
        predictor = cell_predictor(args, name, data, weights)
    out = np.empty(data.ref.shape, dtype=np.float32)
    out[data.rows] = data.ctrl.X.toarray()
    for (_, target), rows in data.ref.obs.groupby(
        ["cell_type", "target_gene"], observed=True
    ).indices.items():
        if target != CONTROL:
            out[rows] = predictor(target, len(rows))
            print(name, target, len(rows), flush=True)
    write_predictions(out, data.ref, args.stage / "adata_pred.h5ad")


def score(args, name, split):
    from notebooks.figure2.experiment import score as evaluate

    def clean(path):
        a = ad.read_h5ad(path)
        obs = a.obs[["target_gene"]].copy()
        obs["target_gene"] = obs.target_gene.astype(
            "category"
        ).cat.remove_unused_categories()
        if set(obs.target_gene) != {CONTROL, *split["test"]}:
            raise ValueError("Mismatched H1 test labels")
        x = a.X.toarray() if sparse.issparse(a.X) else a.X
        return ad.AnnData(x, obs=obs, var=a.var.copy())

    real = clean(args.data / "H1/test.h5ad")
    pred = clean(args.out / "predictions" / name / "adata_pred.h5ad")
    scores = evaluate(pred, real, args.stage)
    scores.to_frame().T.to_csv(args.stage / "scores.tsv", sep="\t", index=False)
    print(name, scores, flush=True)
