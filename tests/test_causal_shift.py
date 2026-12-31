"""Loss must be next-token, not next-next-token."""

import torch
import torch.nn.functional as F

from arslm import ARSLM, ARSLMConfig


def test_loss_is_single_shift():
    torch.manual_seed(0)
    vocab = 40
    model = ARSLM(
        ARSLMConfig(
            vocab_size=vocab,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=16,
            recurrent_type="ars_cell",
            use_adaptive_attention=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
    )
    tokens = torch.randint(1, vocab, (2, 8))
    out = model(tokens, labels=tokens)
    manual = F.cross_entropy(
        out["logits"][:, :-1].reshape(-1, vocab),
        tokens[:, 1:].reshape(-1),
    )
    assert torch.allclose(out["loss"], manual)
