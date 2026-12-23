"""Fit upstream GEARS with context-matched control sampling and combination targets."""

from pathlib import Path
from types import SimpleNamespace

import torch
from gears.model import GEARS_Model
from torch import nn

from ..utils.benchmark import Benchmark, parser, run_directory
from ..utils.cell_training import fit_cells, training_options
from ..utils.gears import GEARSObjective, coexpression_graph, ontology_graph


class GraphResponse(nn.Module):
    def __init__(self, data, panel, args, *, graph=None):
        super().__init__()
        self.target_index = {g: i for i, g in enumerate(data.target_genes)}
        if graph is None:
            fit = data.fit.obs.partition.isin(["train", "control"]).to_numpy()
            edges, weights = coexpression_graph(data.fit.X[fit][:, panel])
        else:
            edges, weights = graph
        self.register_buffer("edges", edges)
        self.register_buffer("weights", weights)
        go, go_weights = ontology_graph(args.gene2go, data.target_genes)
        self.model = GEARS_Model(
            {
                "num_genes": len(panel),
                "num_perts": len(self.target_index),
                "hidden_size": 64,
                "uncertainty": False,
                "num_go_gnn_layers": 1,
                "decoder_hidden_size": 16,
                "num_gene_gnn_layers": 1,
                "no_perturb": False,
                "G_coexpress": edges,
                "G_coexpress_weight": weights,
                "G_go": go,
                "G_go_weight": go_weights,
                "device": args.device,
            }
        )

    def forward(self, x, targets, totals):
        count = len(x)
        if self.training and count == 1:
            x = x.repeat(2, 1)
            targets = targets * 2
        b, g = x.shape
        batch = torch.arange(b, device=x.device)
        self.model.G_coexpress = (
            self.edges[:, None, :] + (batch * g)[None, :, None]
        ).reshape(2, -1)
        self.model.G_coexpress_weight = self.weights.repeat(b)
        graph = SimpleNamespace(
            x=x.reshape(-1, 1), pert_idx=targets, batch=batch.repeat_interleave(g)
        )
        return self.model(graph)[:count], slice(None)


def main():
    cli = parser(__doc__)
    training_options(cli, epochs=20, batch_size=32, lr=0.001)
    cli.add_argument("--gene2go", type=Path, required=True)
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    data = Benchmark(args.cohort, args.source)
    panel = data.panel(data.genes, args.panel_size or 5000)
    with run_directory(args) as stage:
        fit_cells(
            GraphResponse(data, panel, args),
            data,
            panel,
            args,
            stage,
            GEARSObjective(data, panel, args.device),
        )


if __name__ == "__main__":
    main()
