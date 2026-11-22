"""Fit expression models on matched controls and select by held-out validation MSE."""

import numpy as np
import torch

from .benchmark import components, expression


def training_options(cli, epochs, batch_size, lr):
    cli.add_argument("--epochs", type=int, default=epochs)
    cli.add_argument("--batch-size", type=int, default=batch_size)
    cli.add_argument("--lr", type=float, default=lr)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument(
        "--panel-size", type=int, help="Limit modeled genes for small runs"
    )


def fit_cells(model, data, panel, args, stage, objective=None):
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    genes = data.genes[panel]
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    val_controls = data.paired_controls(data.val, rng)

    def forward(source, controls, labels):
        x = expression(source, controls)
        inputs = torch.as_tensor(x[:, panel], device=args.device)
        targets = [
            [model.target_index[g] for g in components(label)] for label in labels
        ]
        return model(inputs, targets, x.sum(axis=1))

    best = np.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(data.train)
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            control = data.paired_controls(rows, rng)
            pred, cols = forward(data.fit, control, data.labels[rows])
            y = torch.as_tensor(expression(data.fit, rows, panel), device=args.device)
            if objective is None:
                loss = (pred - y[:, cols]).square().mean()
            else:
                loss = objective(pred, y[:, cols], rows)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        squared = 0.0
        with torch.no_grad():
            for start in range(0, len(data.val), args.batch_size):
                rows = data.val[start : start + args.batch_size]
                pred, _ = forward(
                    data.fit, val_controls[start : start + len(rows)], data.labels[rows]
                )
                y = torch.as_tensor(
                    expression(data.fit, rows, panel), device=args.device
                )
                squared += (pred - y).square().sum().item()
        mse = squared / (len(data.val) * len(panel))
        if not np.isfinite(mse):
            raise ValueError("Nonfinite validation MSE")
        if mse < best:
            best = mse
            # Frozen scFoundation weights are already supplied by --checkpoint.
            state = {
                k: v
                for k, v in model.state_dict().items()
                if not k.startswith("head.singlecell_model.backbone.")
            }
            torch.save(
                {
                    "model": state,
                    "genes": genes.tolist(),
                    "epoch": epoch,
                    "val_mse": mse,
                },
                stage / "model.pt",
            )
    best_state = torch.load(
        stage / "model.pt", map_location=args.device, weights_only=True
    )
    missing, unexpected = model.load_state_dict(best_state["model"], strict=False)
    if unexpected or any(
        not k.startswith("head.singlecell_model.backbone.") for k in missing
    ):
        raise ValueError("Incomplete fitted checkpoint")
    model.eval()
    with torch.no_grad():

        def predict(context, target, count, controls):
            draws = rng.choice(controls, size=count)
            result = np.tile(
                np.asarray(data.ref.X[controls].mean(0)).ravel(), (count, 1)
            )
            for start in range(0, count, args.batch_size):
                batch = draws[start : start + args.batch_size]
                pred, _ = forward(data.ref, batch, [target] * len(batch))
                result[start : start + len(batch), panel] = pred.cpu().numpy()
            return result

        data.export(stage, predict)
