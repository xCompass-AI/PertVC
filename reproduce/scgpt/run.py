"""Fine-tune the pretrained scGPT encoder for perturbation-conditioned expression."""

import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

from ..utils.benchmark import Benchmark, parser, run_directory
from ..utils.cell_training import fit_cells, training_options
from ..utils.scgpt_weights import load_weights


def expression_head(width):
    return nn.Sequential(
        nn.Linear(width, width),
        nn.LeakyReLU(),
        nn.Linear(width, width),
        nn.LeakyReLU(),
        nn.Linear(width, 1),
    )


class PerturbationGenerator(nn.Module):
    """Native PyTorch scGPT continuous encoder and perturbation tutorial affine readout."""

    def __init__(self, cfg, vocab, weights, genes, max_length):
        super().__init__()
        width = cfg["embsize"]
        self.encoder = nn.Sequential(
            OrderedDict(
                [
                    (
                        "embedding",
                        nn.Embedding(len(vocab), width, padding_idx=vocab["<pad>"]),
                    ),
                    ("enc_norm", nn.LayerNorm(width)),
                ]
            )
        )
        self.value_encoder = nn.Sequential(
            OrderedDict(
                [
                    ("linear1", nn.Linear(1, width)),
                    ("activation", nn.ReLU()),
                    ("linear2", nn.Linear(width, width)),
                    ("norm", nn.LayerNorm(width)),
                    ("dropout", nn.Dropout(cfg["dropout"])),
                ]
            )
        )
        layer = nn.TransformerEncoderLayer(
            width, cfg["nheads"], cfg["d_hid"], cfg["dropout"], batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, cfg["nlayers"])
        # Whole-human checkpoints use FlashAttention's packed Wqkv parameter.
        encoder = {
            k.replace(".self_attn.Wqkv.", ".self_attn.in_proj_"): v
            for k, v in weights.items()
            if k.startswith(("encoder.", "value_encoder.", "transformer_encoder."))
        }
        self.load_state_dict(encoder, strict=True)
        self.pert_encoder = nn.Embedding(3, width, padding_idx=2)
        self.coeff = expression_head(width)
        self.bias = expression_head(width)
        self.register_buffer("tokens", torch.tensor([vocab[g] for g in genes]))
        self.target_index = {g: i for i, g in enumerate(genes)}
        self.max_length = max_length

    def encode(self, values, flags, cols):
        x = self.encoder(self.tokens[cols]) + self.value_encoder(
            values[:, cols, None].clamp(max=512)
        )
        z = self.transformer_encoder(x + self.pert_encoder(flags[:, cols]))
        return self.coeff(z).squeeze(-1) * values[:, cols] + self.bias(z).squeeze(-1)

    def forward(self, values, targets, totals):
        flags = torch.zeros_like(values, dtype=torch.long)
        for row, indices in enumerate(targets):
            flags[row, indices] = 1
        anchors = torch.where(flags.any(dim=0))[0]
        others = torch.where(~flags.any(dim=0))[0]
        room = self.max_length - len(anchors)
        if room < 1 and len(others):
            raise ValueError(
                "Increase --max-seq-len or reduce --batch-size to retain target tokens"
            )
        if self.training:
            sample = others[
                torch.randperm(len(others), device=values.device)[: max(0, room)]
            ]
            cols = torch.cat((anchors, sample))
            return self.encode(values, flags, cols), cols
        output = torch.empty_like(values)
        output[:, anchors] = 0
        blocks = others.split(max(1, room))
        for block in blocks:
            cols = torch.cat((anchors, block))
            pred = self.encode(values, flags, cols)
            output[:, block] = pred[:, len(anchors) :]
            output[:, anchors] += pred[:, : len(anchors)] / len(blocks)
        return output, slice(None)


def main():
    cli = parser(__doc__)
    cli.add_argument("--model-dir", required=True, type=Path)
    cli.add_argument("--max-seq-len", type=int, default=1536)
    training_options(cli, epochs=15, batch_size=32, lr=1e-4)
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    data = Benchmark(args.cohort, args.source)
    vocab, weights = load_weights(args.model_dir)
    panel = data.panel(vocab, args.panel_size, require_target_tokens=True)
    config = json.loads((args.model_dir / "args.json").read_text())
    model = PerturbationGenerator(
        config, vocab, weights, data.genes[panel], args.max_seq_len
    )
    del weights
    with run_directory(args) as stage:
        fit_cells(model, data, panel, args, stage)
