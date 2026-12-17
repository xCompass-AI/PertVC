"""Graph construction and loss used by GEARS and the scFoundation GEARS head."""

import pickle

import numpy as np
import torch
from scipy.sparse import csr_matrix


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
