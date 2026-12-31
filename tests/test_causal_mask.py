"""Self-attention must not depend on future tokens."""

import torch

from arslm import ARSLM, ARSLMConfig
from arslm.core.attention import AdaptiveAttention, LocalAttention, MultiHeadAttention


def _future_delta(module, x):
    module.eval()
    with torch.no_grad():
        a = module(x)
        y = x.clone()
        y[0, -1] = y[0, -1] + 4
        b = module(y)
    if isinstance(a, tuple):
        a, b = a[0], b[0]
    return (a[0, :-1] - b[0, :-1]).abs().max().item()


def test_attention_modules_are_causal():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32)
    assert _future_delta(MultiHeadAttention(32, 4, dropout=0.0), x) == 0.0
    assert _future_delta(AdaptiveAttention(32, 4, dropout=0.0), x) == 0.0
    assert _future_delta(LocalAttention(32, 4, window_size=3, dropout=0.0), x) == 0.0


def test_arslm_logits_are_causal():
    torch.manual_seed(0)
    model = ARSLM(
        ARSLMConfig(
            vocab_size=40,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=16,
            recurrent_type="ars_cell",
            use_adaptive_attention=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            vector_gate=False,
        )
    ).eval()
    ids = torch.randint(1, 40, (1, 8))
    with torch.no_grad():
        a = model(ids)["logits"]
        ids2 = ids.clone()
        ids2[0, -1] = 3
        b = model(ids2)["logits"]
    assert (a[0, :-1] - b[0, :-1]).abs().max().item() == 0.0
