"""Train, reload and evaluate the eight Figure 2c methods on the H1 holdout."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from notebooks.figure2 import ROSTER

DATASET = "tevng/PertVCDataset"
METHODS = ROSTER["H1 single"]
FILES = {
    "ContextMean": ["context_means.tsv"],
    "Linear": ["model.rds", "control.tsv"],
    "GEARS": ["model.pt"],
    "STAMP": ["model.pt", "deg.pt", "genes.txt"],
    "STATE": [
        "model/checkpoints/final.ckpt",
        "model/config.yaml",
        "model/var_dims.pkl",
        "model/batch_onehot_map.pkl",
        "model/pert_onehot_map.pt",
        "model/cell_type_onehot_map.pkl",
    ],
    "scGPT": ["model.pt"],
    "scFoundation": ["model.pt"],
    "PertVC": ["model/final.ckpt"],
}
BATCH = {"GEARS": 32, "scGPT": 32, "scFoundation": 2}
MODULE = "notebooks.figure2.figure2c"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_split(path):
    split = read(path)
    train, test = set(split["train"]), set(split["test"])
    if (
        split["val"]
        or len(train) != 150
        or len(test) != 150
        or train & test
        or len(split["train"] + split["test"]) != 300
        or "non-targeting" in train | test
    ):
        raise ValueError(
            "Expected 150 disjoint train and 150 test genes without validation"
        )
    return split


def download(args):
    from huggingface_hub import snapshot_download

    paths = [
        "features.pt",
        "H1/summary.json",
        "H1/targets.json",
        "H1/train.h5ad",
        "H1/test.h5ad",
    ]
    src = Path(
        snapshot_download(
            repo_id=args.dataset,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=[*paths, "SHA256SUMS"],
            max_workers=2,
        )
    )
    expected = {
        name: sha
        for sha, name in (
            line.split() for line in (src / "SHA256SUMS").read_text().splitlines()
        )
    }
    if not set(paths).issubset(expected):
        raise ValueError("Incomplete H1 dataset manifest")
    expected = {name: expected[name] for name in paths}
    if args.data.exists():
        raise FileExistsError(
            f"Choose a new --data directory or use the existing data: {args.data}"
        )
    args.data.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.data.parent) as tmp:
        dest = Path(tmp) / "data"
        (dest / "H1").mkdir(parents=True)
        for name in paths:
            if digest(src / name) != expected[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            shutil.copyfile(src / name, dest / name)
        split = validate_split(dest / "H1/targets.json")
        train_file = args.data / "H1/train.h5ad"
        (dest / "H1/split.toml").write_text(
            "[datasets]\nfull = "
            + json.dumps(str(train_file))
            + '\n[training]\nfull = "train"\n'
            '[fewshot."full.ARC_H1"]\nval = []\ntest = '
            + json.dumps(split["test"])
            + "\n"
        )
        write(
            dest / "dataset.json",
            {"dataset": args.dataset, "revision": src.name, "sha256": expected},
        )
        dest.rename(args.data)
    print("Downloaded H1 to", args.data, flush=True)


def record(folder, name, split):
    files = {p: digest(folder / p) for p in FILES[name]}
    write(folder / "manifest.json", {"method": name, "split": split, "sha256": files})


def verify(folder, name, split):
    manifest = read(folder / "manifest.json")
    if manifest["method"] != name or manifest["split"] != split:
        raise ValueError(f"Incorrect checkpoint or split for {name}")
    for file in FILES[name]:
        if digest(folder / file) != manifest["sha256"][file]:
            raise ValueError(f"Changed checkpoint file: {folder / file}")


def command(args, action, method, folder):
    worker = [
        "-m",
        MODULE,
        action,
        "--methods",
        method,
        "--data",
        str(args.data),
        "--assets",
        str(args.assets),
        "--out",
        str(args.out),
        "--stage",
        str(folder),
        "--device",
        args.device,
        "--workers",
        str(args.workers),
    ]
    if action == "_train" and method == "scFoundation":
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            *worker,
        ]
    return [sys.executable, *worker]


def fit(args, method, stage):
    cohort = args.data / "H1"
    if method == "PertVC":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pertvc.train",
                "--split",
                cohort / "split.toml",
                "--pert-features",
                args.data / "features.pt",
                "--output",
                stage / "model",
                "--preset",
                "hhx-final",
                "--backbone",
                "unet",
                "--cells",
                "128",
                "--batch-size",
                "16",
                "--workers",
                str(args.workers),
                "--max-steps",
                "40000",
                "--seed",
                "42",
            ],
            check=True,
        )
    elif method == "STATE":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "reproduce.state",
                "--cohort",
                cohort,
                "--pert-features",
                args.data / "features.pt",
                "--output",
                stage,
                "--cells",
                "512",
                "--workers",
                str(args.workers),
                "--batch-size",
                "16",
                "--seed",
                "42",
                "--one-epoch",
                "--train-only",
            ],
            check=True,
        )
    else:
        stage.mkdir()
        subprocess.run(command(args, "_train", method, stage), check=True)


def run_stage(args, action, method, split):
    weights = args.out / "weights" / method
    dest = {
        "train": weights,
        "predict": args.out / "predictions" / method,
        "score": args.out / "metrics" / method,
    }[action]
    print(action, method, dest, flush=True)
    if action == "predict":
        verify(weights, method, split)
    if dest.exists():
        if action == "train":
            verify(weights, method, split)
            print("Keeping the complete fitted model.", flush=True)
            return
        raise FileExistsError(
            f"Use a fresh output directory or move the previous result: {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / method
        if action == "train":
            if method == "PertVC" and args.pertvc_checkpoint:
                (stage / "model").mkdir(parents=True)
                shutil.copyfile(args.pertvc_checkpoint, stage / "model/final.ckpt")
            else:
                fit(args, method, stage)
            record(stage, method, split)
        else:
            stage.mkdir()
            subprocess.run(command(args, "_" + action, method, stage), check=True)
            required = "adata_pred.h5ad" if action == "predict" else "per_target.csv"
            if not (stage / required).is_file():
                raise FileNotFoundError(stage / required)
        stage.rename(dest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=[
            "download",
            "train",
            "predict",
            "score",
            "all",
            "_train",
            "_predict",
            "_score",
        ],
        metavar="{download,train,predict,score,all}",
    )
    cli.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    cli.add_argument("--data", type=Path, default=Path("local_inputs/figure2c"))
    cli.add_argument(
        "--assets",
        type=Path,
        default=Path(os.getenv("PERTVC_FIG2_ASSETS", "local_inputs/figure2_assets")),
    )
    cli.add_argument("--out", type=Path, default=Path("local_outputs/figure2c_run"))
    cli.add_argument("--dataset", default=DATASET)
    cli.add_argument("--revision", default="main")
    cli.add_argument(
        "--pertvc-checkpoint",
        type=Path,
        help="Reuse a trusted H1 final checkpoint instead of training PertVC.",
    )
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--stage", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args(argv)
    for field in ("data", "out", "assets"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.action == "download":
        return download(args)
    split = validate_split(args.data / "H1/targets.json")
    if args.action.startswith("_"):
        if len(args.methods) != 1 or args.stage is None:
            cli.error("Internal workers require one method and an output stage.")
        from notebooks.figure2 import h1_models

        return getattr(h1_models, args.action[1:])(args, args.methods[0], split)
    if args.workers < 0 or len(set(args.methods)) != len(args.methods):
        cli.error("Specify distinct methods and a nonnegative worker count.")
    os.environ.setdefault("PYTHONHASHSEED", "42")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), os.environ["PYTHONPATH"]]
    )
    for action in (
        ["train", "predict", "score"] if args.action == "all" else [args.action]
    ):
        for method in args.methods:
            run_stage(args, action, method, split)


if __name__ == "__main__":
    main()
