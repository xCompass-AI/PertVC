"""Fit the scFoundation GEARS head using frozen, cell-specific decoder features."""

import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from torch import nn

from ..utils.benchmark import Benchmark, parser, run_directory
from ..utils.cell_training import fit_cells, training_options
from ..utils.upstream import load_module


def coexpression_graph(x):
    """GEARS absolute Pearson neighbors, computed in blocks on the training rows."""
    x = x.astype(np.float64).tocsc()
    n, genes = x.shape
    mean = np.asarray(x.mean(0)).ravel()
    std = np.sqrt(np.maximum(np.asarray(x.power(2).mean(0)).ravel() - mean**2, 0))
    edges, weights = [], []
    for start in range(0, genes, 128):
        rows = np.arange(start, min(start + 128, genes))
        cov = (x[:, rows].T @ x).toarray() / n - mean[rows, None] * mean
        denom = std[rows, None] * std
        corr = np.abs(np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0))
        for dest, scores in zip(rows, corr):
            neighbors = np.argsort(-scores, kind="stable")[:21]
            for src in neighbors[scores[neighbors] > 0.4]:
                edges.append((src, dest))
                weights.append(scores[src])
    return torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T, torch.tensor(
        weights, dtype=torch.float32
    )


def ontology_graph(annotations, targets):
    with annotations.open("rb") as file:
        mapping = pickle.load(file)
    terms = [set(mapping.get(t, ())) for t in targets]
    term_ids = {t: i for i, t in enumerate(sorted(set().union(*terms)))}
    if not all(terms):
        raise ValueError(
            f"Missing GO annotation for {[g for g, t in zip(targets, terms) if not t]}"
        )
    counts = np.array([len(t) for t in terms])
    matrix = csr_matrix(
        (
            np.ones(counts.sum(), dtype=np.int32),
            [term_ids[t] for group in terms for t in group],
            np.r_[0, counts.cumsum()],
        ),
        shape=(len(terms), len(term_ids)),
    )
    edges, weights = [], []
    for start in range(0, len(terms), 128):
        rows = np.arange(start, min(start + 128, len(terms)))
        shared = (matrix[rows] @ matrix.T).toarray()
        similarities = shared / (counts[rows, None] + counts - shared)
        for i, scores in zip(rows, similarities):
            nearest = np.argsort(-scores, kind="stable")[:21]
            for j in nearest[scores[nearest] > 0.1]:
                edges.append((j, i))
                weights.append(scores[j])
    return torch.tensor(edges).T, torch.tensor(weights, dtype=torch.float32)


class GEARSObjective:
    """Equal weight per perturbation, with the GEARS quartic and direction terms."""

    def __init__(self, data, panel, device):
        self.keys = np.empty(data.fit.n_obs, dtype=int)
        self.controls = {}
        self.expressed = {}
        train = data.fit.obs.iloc[data.train]
        groups = train.groupby(
            ["dataset", "cell_type", "target_gene"], observed=True
        ).indices
        for key, indices in enumerate(groups.values()):
            rows = data.train[indices]
            self.keys[rows] = key
            group = data.group_id[rows[0]]
            if group not in self.controls:
                ctrl = data.fit.X[data.ctrl_pool[group]][:, panel]
                self.controls[group] = torch.as_tensor(
                    np.asarray(ctrl.mean(0)).ravel(), device=device
                )
            mask = np.asarray(data.fit.X[rows][:, panel].sum(0)).ravel() > 0
            if not mask.any():
                raise ValueError(
                    f"No expressed panel genes for training condition {data.labels[rows[0]]}"
                )
            self.expressed[key] = (group, mask)

    def __call__(self, predicted, observed, rows):
        keys = self.keys[rows]
        terms = []
        for key in np.unique(keys):
            group, mask = self.expressed[key]
            cols = torch.as_tensor(mask, device=predicted.device)
            idx = torch.as_tensor(np.flatnonzero(keys == key), device=predicted.device)
            pred = predicted[idx][:, cols]
            truth = observed[idx][:, cols]
            ctrl = self.controls[group][cols]
            direction = torch.sign(truth - ctrl) - torch.sign(pred - ctrl)
            terms.append((pred - truth).pow(4).mean() + 0.1 * direction.square().mean())
        return torch.stack(terms).mean()


class DecoderFeatures(nn.Module):
    def __init__(self, release, checkpoint, positions, vocabulary_size, hidden):
        super().__init__()
        # The released loader uses absolute imports from its model directory.
        sys.path.insert(0, str(release.resolve()))
        try:
            loader = load_module("scfoundation_loader", release / "load.py")
        finally:
            sys.path.pop(0)
        packed = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        converted = loader.convertconfig(packed["gene"])
        self.config = converted["config"]
        self.backbone = loader.select_model(self.config)
        self.backbone.load_state_dict(converted["model_state_dict"], strict=True)
        self.backbone.to_final = None
        self.backbone.requires_grad_(False)
        self.prepare = loader.getEncoerDecoderData
        self.register_buffer("positions", torch.as_tensor(positions))
        self.vocabulary_size = vocabulary_size
        self.projection = nn.Linear(self.config["decoder"]["hidden_dim"], hidden)

    def forward(self, inputs):
        with torch.no_grad():
            self.backbone.eval()
            aligned = inputs.new_zeros((len(inputs), self.vocabulary_size + 2))
            aligned[:, self.positions] = inputs[:, :-1]
            aligned[:, -2] = 4  # Upstream single-cell t4 resolution.
            aligned[:, -1] = inputs[:, -1].clamp_min(1).log10()
            x, ids, pad, labels, decoder, decoder_pad, _, _, decoder_ids = self.prepare(
                aligned, aligned, self.config
            )
            features = self.backbone(
                x=x,
                padding_label=pad,
                encoder_position_gene_ids=ids,
                encoder_labels=labels,
                decoder_data=decoder,
                mask_gene_name=False,
                mask_labels=None,
                decoder_position_gene_ids=decoder_ids,
                decoder_data_padding_labels=decoder_pad,
            )[:, self.positions]
        return self.projection(features)


class FoundationGEARS(nn.Module):
    def __init__(self, args, data, panel, vocabulary):
        super().__init__()
        genes = data.genes[panel]
        targets = data.target_genes
        self.target_index = {gene: i for i, gene in enumerate(targets)}
        fit_rows = np.flatnonzero(data.fit.obs.partition.isin(["train", "control"]))
        edges, weights = coexpression_graph(data.fit.X[fit_rows][:, panel])
        self.register_buffer("edges", edges)
        self.register_buffer("edge_weights", weights)
        go, go_weights = ontology_graph(args.gene2go, targets)
        hidden = 64
        upstream = load_module(
            "scfoundation_gears", args.foundation_repo / "GEARS/gears/model.py"
        )
        self.head = upstream.GEARS_Model(
            {
                "num_genes": len(genes),
                "num_perts": len(targets),
                "hidden_size": hidden,
                "uncertainty": False,
                "num_go_gnn_layers": 1,
                "decoder_hidden_size": 16,
                "num_gene_gnn_layers": 1,
                "no_perturb": False,
                "cell_fitness_pred": False,
                "G_coexpress": edges,
                "G_coexpress_weight": weights,
                "G_go": go,
                "G_go_weight": go_weights,
                "device": args.device,
                "model_type": "API",
                "mode": "v2",
            }
        )
        self.head.singlecell_model = DecoderFeatures(
            args.foundation_repo / "model",
            args.checkpoint,
            vocabulary.get_indexer(genes),
            len(vocabulary),
            hidden,
        )
        self.head.pretrained = True

    def forward(self, values, targets, totals):
        n = len(values)
        # Upstream cross-gene BatchNorm needs two rows while training.
        if self.training and n == 1:
            values = values.repeat(2, 1)
            totals = np.repeat(totals, 2)
            targets = targets * 2
        b, g = values.shape
        # The release flattens batch x gene before SGConv. Offset the edges
        # so every control cell gets its own copy of the co-expression graph.
        offset = torch.arange(b, device=values.device) * g
        self.head.G_coexpress = (
            self.edges[:, None, :] + offset[None, :, None]
        ).reshape(2, -1)
        self.head.G_coexpress_weight = self.edge_weights.repeat(b)
        x = torch.cat([values, values.new_tensor(totals)[:, None]], dim=1)
        graph = SimpleNamespace(
            x=x,
            pert_idx=targets,
            batch=torch.arange(b, device=x.device),
        )
        return self.head(graph)[:n], slice(None)


def main():
    cli = parser(__doc__)
    cli.add_argument("--foundation-repo", required=True, type=Path)
    cli.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Released models.ckpt (gene branch)",
    )
    cli.add_argument(
        "--gene2go", required=True, type=Path, help="Reference GEARS gene2go_all.pkl"
    )
    training_options(cli, epochs=20, batch_size=2, lr=1e-3)
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    data = Benchmark(args.cohort, args.source)
    vocab_path = args.foundation_repo / "model/OS_scRNA_gene_index.19264.tsv"
    vocab = pd.Index(pd.read_csv(vocab_path, sep="\t").sort_values("index").gene_name)
    panel = data.panel(vocab, args.panel_size)
    with run_directory(args) as stage:
        model = FoundationGEARS(args, data, panel, vocab)
        fit_cells(
            model, data, panel, args, stage, GEARSObjective(data, panel, args.device)
        )
