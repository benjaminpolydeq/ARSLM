import torch
from arslm import ARSLM, ARSLMConfig
from arslm.core.ars_cell import ARSCellSequence

def tiny(**kw):
    base = dict(vocab_size=64, hidden_size=32, num_layers=1, num_attention_heads=4,
                intermediate_size=64, max_position_embeddings=32,
                hidden_dropout=0.0, attention_dropout=0.0, use_adaptive_attention=False)
    base.update(kw)
    return ARSLMConfig(**base)

def test_default_is_ars():
    assert ARSLMConfig().recurrent_type == "ars_cell"
    m = ARSLM(tiny())
    assert isinstance(m.layers[0].recurrent, ARSCellSequence)

def test_forward_loss_generate():
    m = ARSLM(tiny())
    x = torch.randint(0, 64, (2, 8))
    out = m(x, labels=x.clone())
    assert out["logits"].shape == (2, 8, 64)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    m.eval()
    g = m.generate(x[:1, :3], max_new_tokens=3, top_k=5, eos_token_id=-1)
    assert g.shape[1] == 6

def test_lstm_baseline_still_runs():
    m = ARSLM(tiny(recurrent_type="lstm"))
    x = torch.randint(0, 64, (2, 6))
    assert m(x)["logits"].shape == (2, 6, 64)
