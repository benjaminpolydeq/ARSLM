"""
Unit / light integration tests aligned with the from-scratch ARSLM API.
"""

from __future__ import annotations

import pytest
import torch

from arslm import ARSLM, ARSLMConfig
from arslm.core.attention import MultiHeadAttention
from arslm.core.recurrent import AdaptiveLSTM


@pytest.fixture
def small_config() -> ARSLMConfig:
    return ARSLMConfig(
        vocab_size=200,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )


class TestARSLMConfig:
    def test_defaults(self):
        c = ARSLMConfig()
        assert c.vocab_size == 32000
        assert c.hidden_size == 512
        assert c.num_layers == 6

    def test_custom(self):
        c = ARSLMConfig(vocab_size=1000, hidden_size=128, num_layers=2, num_attention_heads=4)
        assert c.vocab_size == 1000
        assert c.hidden_size == 128

    def test_heads_validation(self):
        with pytest.raises(ValueError):
            ARSLMConfig(hidden_size=100, num_attention_heads=8)


class TestARSLMUnit:
    def test_init(self, small_config):
        model = ARSLM(small_config)
        assert model.config.vocab_size == 200

    def test_forward(self, small_config):
        model = ARSLM(small_config)
        x = torch.randint(0, 200, (2, 16))
        out = model(x)
        assert out["logits"].shape == (2, 16, 200)

    def test_loss(self, small_config):
        model = ARSLM(small_config)
        x = torch.randint(0, 200, (2, 16))
        out = model(x, labels=x.clone())
        assert out["loss"] is not None
        assert out["loss"].requires_grad

    def test_generate(self, small_config):
        model = ARSLM(small_config)
        model.eval()
        prompt = torch.randint(0, 200, (1, 4))
        gen = model.generate(prompt, max_new_tokens=5, eos_token_id=-1)
        assert gen.shape == (1, 9)

    def test_num_params(self, small_config):
        model = ARSLM(small_config)
        assert model.get_num_params() > 0


class TestMultiHeadAttention:
    def test_forward(self):
        attn = MultiHeadAttention(64, 4, dropout=0.0)
        x = torch.randn(2, 10, 64)
        y = attn(x)
        assert y.shape == x.shape


class TestAdaptiveLSTM:
    def test_forward(self):
        lstm = AdaptiveLSTM(64, 64, num_layers=1, dropout=0.0)
        x = torch.randn(2, 10, 64)
        out, (h, c) = lstm(x)
        assert out.shape[0] == 2 and out.shape[1] == 10
