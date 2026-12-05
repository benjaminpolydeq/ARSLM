"""Migration tests: ARSCell is the default recurrent backend of ARSLM."""

from __future__ import annotations

import torch

from arslm import ARSCell, ARSLM, ARSLMConfig, ARSNativeLM, ARSNativeConfig
from arslm.core.ars_cell import ARSCellSequence


def test_default_recurrent_type_is_ars_cell():
    assert ARSLMConfig().recurrent_type == "ars_cell"


def test_arslm_default_uses_ars_cell_sequence():
    cfg = ARSLMConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = ARSLM(cfg)
    assert isinstance(model.layers[0].recurrent, ARSCellSequence)


def test_arslm_ars_cell_forward_loss_generate():
    cfg = ARSLMConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        recurrent_type="ars_cell",
        use_adaptive_attention=False,
    )
    model = ARSLM(cfg)
    x = torch.randint(0, 64, (2, 10))
    out = model(x, labels=x.clone())
    assert out["logits"].shape == (2, 10, 64)
    assert out["loss"] is not None
    out["loss"].backward()

    model.eval()
    gen = model.generate(x[:1, :3], max_new_tokens=4)
    assert gen.shape[1] == 7


def test_legacy_lstm_still_works():
    cfg = ARSLMConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        recurrent_type="lstm",
        use_adaptive_attention=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = ARSLM(cfg)
    x = torch.randint(0, 64, (2, 8))
    out = model(x)
    assert out["logits"].shape == (2, 8, 64)


def test_package_exports():
    assert ARSCell is not None
    assert ARSNativeLM is not None
    assert ARSNativeConfig is not None
