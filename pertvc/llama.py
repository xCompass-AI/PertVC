"""Compatibility import for CellLlama."""

from .models.llama import CellLlama, NoRotaryEmbedding

__all__ = ["CellLlama", "NoRotaryEmbedding"]
