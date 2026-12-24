"""Configuration for the ARSLM from-scratch model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ARSLMConfig:
    vocab_size: int = 32000
    hidden_size: int = 512
    max_position_embeddings: int = 2048
    num_layers: int = 6
    num_attention_heads: int = 8
    # "ars_cell" is the vision default. lstm/gru/rnn remain baselines.
    recurrent_type: str = "ars_cell"
    bidirectional: bool = False
    ars_residual_scale: float = 0.1
    # Scalar gate matches the pitch. Vector gate remains an opt-in.
    vector_gate: bool = False
    attention_dropout: float = 0.1
    use_adaptive_attention: bool = True
    local_attention_window: Optional[int] = None
    intermediate_size: int = 2048
    hidden_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        allowed = {"ars_cell", "lstm", "gru", "rnn"}
        if self.recurrent_type.lower() not in allowed:
            raise ValueError(f"recurrent_type must be one of {sorted(allowed)}")
        if self.bidirectional and self.recurrent_type.lower() == "ars_cell":
            raise ValueError("bidirectional is not supported with ars_cell")
