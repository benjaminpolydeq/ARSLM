"""Tests for ARSCell ported from the Colab lab notebook."""

from __future__ import annotations

import pytest
import torch

from arslm.ars_native import ARSNativeConfig, ARSNativeLM
from arslm.core.ars_cell import ARSCell, ARSCellStack


class TestARSCell:
    def test_step_shapes(self):
        cell = ARSCell(input_size=32, hidden_size=64, dropout=0.0)
        b = 3
        h0 = torch.zeros(b, 64)
        h1 = torch.zeros(b, 64)
        x = torch.randn(b, 32)
        h_t, gate = cell(h0, h1, x)
        assert h_t.shape == (b, 64)
        assert gate.shape == (b,)
        assert torch.all((gate >= 0) & (gate <= 1))

    def test_state_changes(self):
        cell = ARSCell(input_size=16, hidden_size=32, dropout=0.0)
        h0 = torch.zeros(2, 32)
        h1 = torch.zeros(2, 32)
        x = torch.randn(2, 16)
        h_t, _ = cell(h0, h1, x)
        assert not torch.allclose(h_t, h1)


class TestARSCellStack:
    def test_multi_layer_step(self):
        stack = ARSCellStack(input_size=32, hidden_size=64, num_layers=2, dropout=0.0)
        b = 2
        h2, h1 = stack.init_states(b, torch.device("cpu"), torch.float32)
        x = torch.randn(b, 32)
        h_top, h2, h1, gate = stack.step(x, h2, h1)
        assert h_top.shape == (b, 64)
        assert len(h1) == 2


class TestARSNativeLM:
    def test_forward_and_loss(self):
        cfg = ARSNativeConfig(vocab_size=50, emb_dim=32, hidden_size=64, num_layers=2, dropout=0.0)
        model = ARSNativeLM(cfg)
        x = torch.randint(0, 50, (2, 12))
        out = model(x, labels=x.clone())
        assert out["logits"].shape == (2, 12, 50)
        assert out["loss"] is not None
        out["loss"].backward()

    def test_generate(self):
        cfg = ARSNativeConfig(
            vocab_size=50, emb_dim=32, hidden_size=64, num_layers=1,
            dropout=0.0, eos_token_id=-1,
        )
        model = ARSNativeLM(cfg)
        model.eval()
        prompt = torch.randint(0, 50, (1, 4))
        gen = model.generate(prompt, max_new_tokens=5, temperature=1.0, top_k=10)
        assert gen.shape[1] == 9

    def test_train_step(self):
        cfg = ARSNativeConfig(vocab_size=40, emb_dim=24, hidden_size=48, num_layers=1, dropout=0.0)
        model = ARSNativeLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        x = torch.randint(0, 40, (4, 16))
        opt.zero_grad()
        loss = model(x, labels=x)["loss"]
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
