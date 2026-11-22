"""Train the reference GEARS model and predict held-out single-gene responses."""

import argparse
import json
import os
import random
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from gears import GEARS, PertData
from gears.utils import create_cell_graph_dataset_for_prediction
from scipy.sparse import csr_matrix
from torch_geometric.loader import DataLoader

from ..utils.expression import CONTROL, write_predictions


class _GearsCSR(csr_matrix):
    """Accept the pandas row mask passed by GEARS 0.1.2 to SciPy."""

    def __getitem__(self, key):
        if isinstance(key, pd.Series):
            key = key.to_numpy()
        return super().__getitem__(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gene2go", type=Path, help="Existing upstream gene2go_all.pkl"
    )
    parser.add_argument(
        "--panel-graph", action="store_true", help="Build GO graph on measured genes"
    )
    args = parser.parse_args()
    cohort, out = args.cohort.resolve(), args.output.resolve()
    gene2go = args.gene2go.resolve(strict=True) if args.gene2go else None
    if args.epochs < 1 or args.batch_size < 2:
        parser.error(
            "GEARS requires positive epochs and a training batch size of at least two"
        )
    split = json.loads((cohort / "targets.json").read_text())
    names = split["train"] + split["val"] + split["test"]
    if any("+" in t or t == "ctrl" for t in names):
        parser.error("This adapter expects single-gene symbols")
    a = ad.read_h5ad(cohort / "cohort.h5ad")
    fit = a[a.obs.target_gene.isin(split["train"] + split["val"] + [CONTROL])].copy()
    fit.obs["condition"] = [
        "ctrl" if t == CONTROL else t + "+ctrl" for t in fit.obs.target_gene
    ]
    if fit.obs.condition.value_counts().min() < 2:
        parser.error(
            "GEARS differential expression needs at least two cells per fit condition"
        )
    if sum(fit.obs.target_gene.isin(split["train"] + [CONTROL])) < args.batch_size:
        parser.error("Training split is smaller than one GEARS minibatch")
    out.mkdir(parents=True, exist_ok=False)
    # GEARS stores graph caches under ./data. Isolate each split and seed.
    os.chdir(out)
    cache = out / "data"
    cache.mkdir()
    if gene2go:
        (cache / "gene2go_all.pkl").symlink_to(gene2go)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = PertData(str(cache), default_pert_graph=not args.panel_graph)
    data.new_data_process("cohort", fit)
    missing = set(names) - set(data.pert_names)
    if missing:
        raise ValueError(f"Targets missing from the GEARS GO graph: {sorted(missing)}")
    data.split = "no_test"
    data.seed = args.seed
    data.set2conditions = {
        "train": ["ctrl"] + [t + "+ctrl" for t in split["train"]],
        "val": [t + "+ctrl" for t in split["val"]],
    }
    data.get_dataloader(batch_size=args.batch_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data.adata.X = _GearsCSR(data.adata.X)
    model = GEARS(data, device=device, weight_bias_track=False)
    model.model_initialize()
    model.train(epochs=args.epochs)
    model.save_model(str(out / "model"))
    model.best_model.eval()
    reference = ad.read_h5ad(cohort / "adata_real.h5ad")
    controls = reference[reference.obs.target_gene == CONTROL]
    # Preserve observed controls. Overwrite each treated row with a prediction
    # from a sampled control, using only its requested target and group size.
    result = np.empty(reference.shape, dtype=np.float32)
    result[reference.obs.target_gene == CONTROL] = controls.X.toarray()
    with torch.inference_mode():
        for target in split["test"]:
            mask = reference.obs.target_gene == target
            graphs = create_cell_graph_dataset_for_prediction(
                [target], controls, model.pert_list, "cpu", num_samples=int(mask.sum())
            )
            batches = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)
            result[mask] = torch.cat(
                [model.best_model(b.to(device)).cpu() for b in batches]
            ).numpy()
    write_predictions(result, reference, out / "adata_pred.h5ad")
    (out / "settings.json").write_text(
        json.dumps(
            vars(args) | {"cohort": cohort, "output": out, "gene2go": gene2go},
            indent=2,
            default=str,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
