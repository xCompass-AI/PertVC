"""Cell-token Llama used before the VCCompass U-Net substitution."""

from torch import Tensor, nn
from transformers import LlamaConfig, LlamaModel


class NoRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: Tensor, position_ids: Tensor):
        shape = (*x.shape[:2], self.head_dim)
        return x.new_ones(shape), x.new_zeros(shape)


class CellLlama(LlamaModel):
    def __init__(self, hidden_dim: int, cells: int):
        if hidden_dim % 24:
            raise ValueError(
                "Llama hidden_dim must be a multiple of 24 (12 heads of even width)"
            )
        config = LlamaConfig(
            hidden_size=hidden_dim,
            intermediate_size=4 * hidden_dim,
            num_hidden_layers=8,
            num_attention_heads=12,
            num_key_value_heads=12,
            head_dim=hidden_dim // 12,
            max_position_embeddings=cells,
            use_cache=False,
            vocab_size=1,
        )
        super().__init__(config)
        self.rotary_emb = NoRotaryEmbedding(config.head_dim)
        self.embed_tokens.requires_grad_(False)

    def _update_causal_mask(self, *args, **kwargs):
        # Each cell can attend to every cell in the perturbation group.
        return None

    def forward(self, features: Tensor) -> Tensor:
        return (
            super().forward(inputs_embeds=features, is_causal=False).last_hidden_state
        )
