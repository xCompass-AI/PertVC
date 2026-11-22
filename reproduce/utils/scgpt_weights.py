"""Read the gene vocabulary and tensors in a released scGPT model directory."""

import json

import torch


def load_weights(directory):
    vocab = json.loads((directory / "vocab.json").read_text())
    weights = torch.load(
        directory / "best_model.pt", map_location="cpu", weights_only=True
    )
    embedding = weights["encoder.embedding.weight"]
    if sorted(vocab.values()) != list(range(len(vocab))) or embedding.shape[0] != len(
        vocab
    ):
        raise ValueError("scGPT checkpoint and vocabulary have different gene axes")
    return vocab, weights
