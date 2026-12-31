"""
Integration tests for the ARSLM from-scratch model pipeline.

Covers: config → model build → forward → loss → backward → generate
across several architecture variants.
"""

from __future__ import annotations

import pytest
import torch

from arslm import ARSLM, ARSLMConfig
from arslm.core.attention import AdaptiveAttention, MultiHeadAttention
from arslm.core.recurrent import AdaptiveGRU, AdaptiveLSTM, AdaptiveRNN


def _small_config(**overrides) -> ARSLMConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_adaptive_attention=True,
        recurrent_type="lstm",
        bidirectional=False,
    )
    base.update(overrides)
    return ARSLMConfig(**base)


@pytest.fixture
def config() -> ARSLMConfig:
    return _small_config()


@pytest.fixture
def model(config: ARSLMConfig) -> ARSLM:
    m = ARSLM(config)
    m.eval()
    return m


class TestConfigIntegration:
    def test_default_and_custom(self):
        c = ARSLMConfig()
        assert c.vocab_size > 0
        assert c.hidden_size % c.num_attention_heads == 0

        custom = _small_config(vocab_size=256, num_layers=1)
        assert custom.vocab_size == 256
        assert custom.num_layers == 1

    def test_invalid_heads_raises(self):
        with pytest.raises(ValueError):
            ARSLMConfig(hidden_size=100, num_attention_heads=8)


class TestCoreBlocksIntegration:
    def test_multihead_attention_shape(self):
        attn = MultiHeadAttention(hidden_size=64, num_heads=4, dropout=0.0)
        x = torch.randn(2, 12, 64)
        y = attn(x)
        assert y.shape == x.shape

    def test_adaptive_attention_shape(self):
        attn = AdaptiveAttention(hidden_size=64, num_heads=4, dropout=0.0)
        x = torch.randn(2, 12, 64)
        y = attn(x)
        assert y.shape == x.shape

    @pytest.mark.parametrize("cls", [AdaptiveLSTM, AdaptiveGRU, AdaptiveRNN])
    def test_recurrent_shapes(self, cls):
        layer = cls(input_size=64, hidden_size=64, num_layers=1, dropout=0.0)
        x = torch.randn(2, 12, 64)
        out, state = layer(x)
        assert out.shape[0] == 2 and out.shape[1] == 12
        assert out.shape[-1] in (64, 128)  # uni or bi


class TestModelForwardIntegration:
    def test_forward_logits_shape(self, model: ARSLM, config: ARSLMConfig):
        x = torch.randint(0, config.vocab_size, (2, 16))
        out = model(x)
        assert "logits" in out
        assert out["logits"].shape == (2, 16, config.vocab_size)
        assert out["loss"] is None

    def test_forward_with_attention_mask(self, model: ARSLM, config: ARSLMConfig):
        x = torch.randint(0, config.vocab_size, (2, 16))
        mask = torch.ones(2, 16)
        mask[:, 10:] = 0
        out = model(x, attention_mask=mask)
        assert out["logits"].shape == (2, 16, config.vocab_size)

    def test_loss_and_backward(self, config: ARSLMConfig):
        model = ARSLM(config)
        model.train()
        x = torch.randint(0, config.vocab_size, (2, 16))
        labels = x.clone()
        out = model(x, labels=labels)
        loss = out["loss"]
        assert loss is not None
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert any(g is not None for g in grads)

    @pytest.mark.parametrize("batch,seq", [(1, 8), (4, 32)])
    def test_various_batch_seq(self, model: ARSLM, config: ARSLMConfig, batch, seq):
        x = torch.randint(0, config.vocab_size, (batch, seq))
        out = model(x)
        assert out["logits"].shape == (batch, seq, config.vocab_size)


class TestGenerationIntegration:
    def test_generate_extends_sequence(self, model: ARSLM, config: ARSLMConfig):
        prompt = torch.randint(0, config.vocab_size, (1, 4))
        generated = model.generate(
            prompt, max_new_tokens=6, temperature=1.0, top_k=20, eos_token_id=-1
        )
        assert generated.shape[0] == 1
        assert generated.shape[1] == 4 + 6

    def test_generate_respects_max_new_tokens(self, model: ARSLM, config: ARSLMConfig):
        prompt = torch.randint(0, config.vocab_size, (2, 3))
        generated = model.generate(prompt, max_new_tokens=5, temperature=0.8, eos_token_id=-1)
        assert generated.shape == (2, 3 + 5)


class TestArchitectureVariants:
    @pytest.mark.parametrize("recurrent_type", ["lstm", "gru", "rnn"])
    def test_recurrent_types(self, recurrent_type):
        config = _small_config(recurrent_type=recurrent_type, use_adaptive_attention=False)
        model = ARSLM(config)
        x = torch.randint(0, config.vocab_size, (2, 10))
        out = model(x)
        assert out["logits"].shape == (2, 10, config.vocab_size)

    def test_multihead_vs_adaptive(self):
        for use_adaptive in (True, False):
            config = _small_config(use_adaptive_attention=use_adaptive)
            model = ARSLM(config)
            x = torch.randint(0, config.vocab_size, (1, 12))
            out = model(x)
            assert out["logits"].shape[-1] == config.vocab_size

    def test_local_attention_window(self):
        config = _small_config(
            use_adaptive_attention=False,
            local_attention_window=8,
        )
        model = ARSLM(config)
        x = torch.randint(0, config.vocab_size, (1, 16))
        out = model(x)
        assert out["logits"].shape == (1, 16, config.vocab_size)


class TestTrainingStepIntegration:
    """One optimizer step — proves the full train path is wired."""

    def test_single_optimizer_step(self):
        config = _small_config()
        model = ARSLM(config)
        model.train()
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3)

        x = torch.randint(0, config.vocab_size, (4, 20))
        labels = x.clone()

        optim.zero_grad()
        loss_before = model(x, labels=labels)["loss"]
        loss_before.backward()
        optim.step()

        with torch.no_grad():
            loss_after = model(x, labels=labels)["loss"]

        assert torch.isfinite(loss_before)
        assert torch.isfinite(loss_after)
        # Not strictly required that loss decreases in one step, but both must be valid
        assert loss_before.item() > 0

    def test_param_count_positive(self):
        model = ARSLM(_small_config())
        n = model.get_num_params(non_embedding=True)
        assert n > 0
