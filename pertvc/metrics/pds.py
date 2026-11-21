"""Pseudobulk discrimination score over a complete validation epoch."""

from collections import defaultdict

import torch


class ValidationPDS:
    def __init__(self, gene_names):
        self.gene_names = tuple(gene_names)
        self.groups = {}

    def update(self, predicted, observed, perturbations, cell_types):
        groups = defaultdict(list)
        for i, (cell_type, perturbation) in enumerate(
            zip(cell_types, perturbations, strict=True)
        ):
            if perturbation != "non-targeting":
                groups[cell_type, perturbation].append(i)
        for key, indices in groups.items():
            pred = predicted[indices].sum(0).detach().cpu()
            real = observed[indices].sum(0).detach().cpu()
            if key in self.groups:
                prev_pred, prev_real, count = self.groups[key]
                self.groups[key] = (
                    prev_pred + pred,
                    prev_real + real,
                    count + len(indices),
                )
            else:
                self.groups[key] = (pred, real, len(indices))

    def compute(self):
        by_type = defaultdict(dict)
        for (cell_type, perturbation), (pred, real, count) in self.groups.items():
            by_type[cell_type][perturbation] = (pred / count, real / count)
        scores = {}
        for cell_type, groups in by_type.items():
            names = sorted(groups)
            real = torch.stack([groups[name][1] for name in names])
            ranks = []
            for i, name in enumerate(names):
                # The shared control mean cancels in the pairwise L1 distance.
                keep = torch.tensor([gene != name for gene in self.gene_names])
                distances = (real[:, keep] - groups[name][0][keep]).abs().sum(dim=1)
                rank = (distances.argsort() == i).nonzero().item()
                ranks.append(1 - rank / len(names))
            scores[cell_type] = sum(ranks) / len(ranks)
        return scores
