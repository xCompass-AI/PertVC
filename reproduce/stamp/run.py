"""Train scGPT + STAMP and reconstruct held-out expression from its three heads."""

from pathlib import Path

import numpy as np
import torch
from scipy.stats import false_discovery_control, ttest_ind_from_stats
from torch.nn import functional as F

from ..utils.benchmark import Benchmark, components, parser, run_directory
from ..utils.scgpt_weights import load_weights
from ..utils.upstream import load_module


def moments(x):
    n = x.shape[0]
    if n < 2:
        raise ValueError(
            "STAMP differential expression needs at least two cells per fitting condition"
        )
    x = x.astype(np.float64)
    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(x.power(2).mean(axis=0)).ravel() - mean**2, 0)
    return mean, np.sqrt(variance * n / (n - 1)), n


def level_data(data, panel, partition, embed, fdr):
    labels, deg, up, fold = [], [], [], []
    for rows in data.groups.values():
        obs = data.fit.obs.iloc[rows]
        ctrl = rows[obs.partition == "control"]
        treated = rows[obs.partition == partition]
        if not len(treated):
            continue
        center, std, n = moments(data.fit.X[ctrl][:, panel])
        for label in np.unique(data.labels[treated]):
            idx = treated[data.labels[treated] == label]
            mean, pert_std, m = moments(data.fit.X[idx][:, panel])
            p = ttest_ind_from_stats(
                mean, pert_std, m, center, std, n, equal_var=False
            ).pvalue
            adjusted = false_discovery_control(np.nan_to_num(p, nan=1))
            # STAMP adds 0.1 to log-expression before Scanpy computes fold changes.
            fc = (np.expm1(mean + 0.1) + 1e-9) / (np.expm1(center + 0.1) + 1e-9)
            labels.append(embed(label))
            deg.append(adjusted <= fdr)
            up.append(fc >= 1)
            fold.append(fc)
    return (
        torch.stack(labels),
        *(torch.tensor(np.stack(a), dtype=torch.float32) for a in (deg, up, fold)),
    )


def losses(model, embeddings, deg, up, fold):
    if deg.any():
        first, second, third, *_ = model(embeddings, deg, up, fold)
        return first, second, third
    # The reference masked losses divide by the number of DEGs.
    first = F.binary_cross_entropy(model.first_level_layer(embeddings), deg)
    return first, first.new_zeros(()), first.new_zeros(())


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Pretrained scGPT whole-human directory",
    )
    cli.add_argument(
        "--stamp-repo", type=Path, required=True, help="Upstream bm2-lab/STAMP checkout"
    )
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--panel-size", type=int, default=5000)
    cli.add_argument("--fdr", type=float, default=0.01)
    cli.add_argument("--seed", type=int, default=888)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    if min(args.epochs, args.batch_size, args.panel_size) < 1 or not 0 < args.fdr <= 1:
        cli.error("Check epochs, batch size, panel size and FDR")
    torch.manual_seed(args.seed)
    data = Benchmark(args.cohort, args.source)
    vocab, weights = load_weights(args.model_dir)
    panel = data.panel(vocab, args.panel_size)
    genes = data.genes[panel]
    missing = set(data.target_genes) - vocab.keys()
    if missing:
        raise ValueError(f"Missing scGPT embeddings for targets: {sorted(missing)}")
    embeddings = weights["encoder.embedding.weight"]
    emb = embeddings[[vocab[g] for g in genes]].float()
    del weights

    def embed(label):
        return embeddings[[vocab[g] for g in components(label)]].float().mean(0)

    train = level_data(data, panel, "train", embed, args.fdr)
    val = level_data(data, panel, "val", embed, args.fdr)
    modules = load_module("stamp_modules", args.stamp_repo / "stamp/Modules.py")
    model = modules.TaskCombineLayer_multi_task(
        emb.shape[1], len(panel), gene_embedding_notebook=emb.to(args.device)
    ).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with run_directory(args) as stage:
        best1 = best3 = np.inf
        for _ in range(args.epochs):
            model.train()
            for idx in torch.randperm(len(train[0])).split(args.batch_size):
                first, second, third = losses(
                    model, *(a[idx].to(args.device) for a in train)
                )
                objective = 0.1 * first + 0.5 * second + 0.4 * third
                if not torch.isfinite(objective):
                    raise ValueError("Nonfinite STAMP loss")
                opt.zero_grad()
                objective.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                sums = np.zeros(3)
                for idx in torch.arange(len(val[0])).split(args.batch_size):
                    batch = losses(model, *(a[idx].to(args.device) for a in val))
                    sums += np.array([x.item() for x in batch]) * len(idx)
                if not np.isfinite(sums).all():
                    raise ValueError("Nonfinite STAMP validation loss")
                if sums[0] < best1:
                    best1 = sums[0]
                    torch.save(model.first_level_layer.state_dict(), stage / "deg.pt")
                if sums[2] < best3 or not val[1].any():
                    best3 = sums[2]
                    torch.save(model.state_dict(), stage / "model.pt")
        model.load_state_dict(torch.load(stage / "model.pt", weights_only=True))
        model.first_level_layer.load_state_dict(
            torch.load(stage / "deg.pt", weights_only=True)
        )
        (stage / "genes.txt").write_text("\n".join(genes) + "\n")
        with torch.no_grad():

            def predict(context, label, count, controls):
                target = embed(label)[None].to(args.device)
                mask = model.first_level_layer(target) >= 0.5
                direction, _, hidden = model.second_level_layer(mask, target)
                ratios, _ = model.third_level_layer(hidden, mask)
                log_ratio = ratios.flatten().log().abs()
                signed = torch.where(direction.flatten() >= 0.5, log_ratio, -log_ratio)
                scale = torch.where(mask.flatten(), signed.exp(), 1.0).cpu().numpy()
                base = np.asarray(data.ref.X[controls].mean(axis=0)).ravel()
                base[panel] = np.log1p(np.expm1(base[panel]) * scale)
                return base

            data.export(stage, predict)
