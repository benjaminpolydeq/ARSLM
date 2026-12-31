"""Regression tests for the sliding window in ARSLM.generate."""

import pytest
import torch

from arslm import ARSLM, ARSLMConfig


@pytest.mark.parametrize("recurrent_type", ["ars_cell", "lstm"])
@pytest.mark.parametrize("prompt_length", [2, 4, 7])
def test_generation_slides_context_without_truncating_output(
    monkeypatch, recurrent_type, prompt_length
):
    config = ARSLMConfig(
        vocab_size=16,
        hidden_size=16,
        max_position_embeddings=4,
        num_layers=1,
        num_attention_heads=4,
        intermediate_size=32,
        recurrent_type=recurrent_type,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = ARSLM(config).eval()
    prompt = torch.arange(1, prompt_length + 1).unsqueeze(0).repeat(2, 1)
    original_forward = model.forward
    contexts = []

    def record_context(input_ids, *args, **kwargs):
        contexts.append(input_ids.clone())
        return original_forward(input_ids, *args, **kwargs)

    monkeypatch.setattr(model, "forward", record_context)

    output = model.generate(prompt, max_new_tokens=5, eos_token_id=-1)

    assert output.shape == (2, prompt_length + 5)
    assert torch.equal(output[:, :prompt_length], prompt)
    assert len(contexts) == 5
    # Verify both the window length and that it contains the newest tokens.
    for step, context in enumerate(contexts):
        end = prompt_length + step
        start = max(0, end - config.max_position_embeddings)
        assert torch.equal(context, output[:, start:end])


def test_generation_still_stops_at_eos(monkeypatch):
    config = ARSLMConfig(
        vocab_size=8,
        hidden_size=8,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=4,
        num_layers=1,
    )
    model = ARSLM(config).eval()

    def eos_forward(input_ids):
        logits = torch.full((*input_ids.shape, config.vocab_size), float("-inf"))
        logits[..., config.eos_token_id] = 0.0
        return {"logits": logits}

    monkeypatch.setattr(model, "forward", eos_forward)
    prompt = torch.tensor([[1, 3, 4, 5, 6]])
    output = model.generate(prompt, max_new_tokens=5, top_k=1)
    assert torch.equal(output, torch.tensor([[1, 3, 4, 5, 6, config.eos_token_id]]))


def test_zero_new_tokens_keeps_overlong_prompt():
    model = ARSLM(
        ARSLMConfig(
            vocab_size=8,
            hidden_size=8,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=4,
            num_layers=1,
        )
    ).eval()
    prompt = torch.tensor([[1, 3, 4, 5, 6]])
    assert torch.equal(model.generate(prompt, max_new_tokens=0), prompt)
