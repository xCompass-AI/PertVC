"""Perturbation models for the archived baseline and final training recipes."""

import itertools

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ResBlock1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm2 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        h = self.conv1(F.gelu(h))
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        return x + self.conv2(F.gelu(h))


class Attn1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, 4, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x.transpose(1, 2))
        attended, _ = self.attn(h, h, h)
        return x + attended.transpose(1, 2)


class UNetSD(nn.Module):
    """Cells form the channel axis. Convolutions operate over projected features."""

    def __init__(self, cells: int):
        super().__init__()
        channels = [cells, 128, 256]
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for source, target in itertools.pairwise(channels):
            self.enc_blocks.append(nn.Sequential(ResBlock1D(source), Attn1D(source)))
            self.downs.append(nn.Conv1d(source, target, 4, 2, 1))
        self.mid = nn.Sequential(ResBlock1D(256), Attn1D(256))
        self.upconvs = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for source, target in zip(reversed(channels), reversed(channels[:-1])):
            self.upconvs.append(nn.ConvTranspose1d(source, target, 4, 2, 1))
            self.fuse.append(nn.Conv1d(2 * target, target, 1))
            self.dec_blocks.append(nn.Sequential(ResBlock1D(target), Attn1D(target)))
        self.out = nn.Conv1d(cells, cells, 1)

    def forward(self, x: Tensor) -> Tensor:
        skips = []
        for block, down in zip(self.enc_blocks, self.downs):
            x = block(x)
            skips.append(x)
            x = down(x)
        x = self.mid(x)
        for up, fuse, block, skip in zip(
            self.upconvs, self.fuse, self.dec_blocks, reversed(skips)
        ):
            x = up(x)
            x = F.pad(x, (0, skip.size(-1) - x.size(-1)))
            x = block(fuse(torch.cat((skip, x), dim=1)))
        return self.out(x)


class ResidualMLPBlock(nn.Module):
    def __init__(self, source: int, target: int):
        super().__init__()
        self.norm = nn.LayerNorm(source)
        self.main_path = nn.Sequential(
            nn.Linear(source, target), nn.GELU(), nn.Dropout(0.1)
        )
        self.shortcut = nn.Identity() if source == target else nn.Linear(source, target)

    def forward(self, x: Tensor) -> Tensor:
        return self.shortcut(x) + self.main_path(self.norm(x))


class PertVC(nn.Module):
    """Predict a treated embedding and condition-specific expression channels."""

    def __init__(
        self,
        embedding_dim: int,
        pert_dim: int,
        genes: int,
        cells: int = 128,
        hidden_dim: int = 696,
        decoder_width: int = 2058,
        preset: str = "hhx-final",
        backbone: str = "unet",
    ):
        super().__init__()
        if cells <= 0 or cells % 4 or hidden_dim < 4:
            raise ValueError(
                "cells must be a positive multiple of four and hidden_dim at least four"
            )
        self.cells = cells
        self.genes = genes
        self.pert_encoder = nn.Linear(pert_dim, hidden_dim)
        self.basal_encoder = nn.Linear(embedding_dim, hidden_dim)
        if backbone == "unet":
            self.unet = UNetSD(cells)
        elif backbone == "llama":
            from .llama import CellLlama

            if embedding_dim < 8:
                raise ValueError(
                    "Llama's residual bottleneck requires at least eight embedding features"
                )
            self.llama = CellLlama(hidden_dim, cells)
            self.final_down_then_up = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 8),
                nn.GELU(),
                nn.Linear(embedding_dim // 8, embedding_dim),
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.backbone = backbone
        self.project_out = nn.Linear(hidden_dim, embedding_dim)
        if preset == "hhx-final":
            self.channels = 8
            widths = [embedding_dim] + [decoder_width] * 5
            self.gene_decoder = nn.Sequential(
                *(ResidualMLPBlock(a, b) for a, b in itertools.pairwise(widths)),
                nn.Linear(decoder_width, self.channels * genes),
            )
        elif preset == "new-baseline":
            self.channels = 4
            layers = []
            source = embedding_dim
            for width in (1024, 1024, 512):
                layers.extend(
                    (
                        nn.Linear(source, width),
                        nn.LayerNorm(width),
                        nn.GELU(),
                        nn.Dropout(0.1),
                    )
                )
                source = width
            self.gene_decoder = nn.Sequential(
                *layers, nn.Linear(source, self.channels * genes)
            )
        else:
            raise ValueError(f"Unknown training preset: {preset}")

    def forward(self, control: Tensor, perturbation: Tensor) -> tuple[Tensor, Tensor]:
        """Inputs have axes (group, cell, feature). Decoder axes add (channel, gene)."""
        features = self.basal_encoder(control) + self.pert_encoder(perturbation)
        if self.backbone == "unet":
            latent = self.project_out(self.unet(features))
        else:
            latent = self.final_down_then_up(
                self.project_out(self.llama(features)) + control
            )
        decoded = self.gene_decoder(latent).unflatten(-1, (self.channels, self.genes))
        return latent, decoded

    @staticmethod
    def expression(decoded: Tensor, control_expression: Tensor) -> Tensor:
        """Recover treated gene expression from decoder channels and matched controls."""
        sign_logits = decoded[:, :, 1:]
        direction = (sign_logits.argmax(dim=2) - sign_logits.size(2) // 2).clamp(-1, 1)
        magnitude = F.relu(decoded[:, :, 0])
        return F.relu(control_expression + direction * magnitude)
