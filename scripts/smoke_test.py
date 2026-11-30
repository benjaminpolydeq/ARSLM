#!/usr/bin/env python3
"""Phase 1 smoke test: import + forward pass + generate."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
        from arslm import ARSLM, ARSLMConfig
    except Exception as e:
        print(f"[FAIL] Import error: {e}")
        return 1

    print("[OK] Import ARSLM, ARSLMConfig")

    config = ARSLMConfig(
        vocab_size=200,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        use_adaptive_attention=True,
        recurrent_type="lstm",
    )
    model = ARSLM(config)
    model.eval()

    n_params = model.get_num_params()
    print(f"[OK] Model created — {n_params:,} parameters (non-embedding)")

    x = torch.randint(0, config.vocab_size, (2, 16))
    with torch.no_grad():
        out = model(x)

    logits = out["logits"]
    assert logits.shape == (2, 16, config.vocab_size), logits.shape
    print(f"[OK] Forward pass — logits shape {tuple(logits.shape)}")

    prompt = torch.randint(0, config.vocab_size, (1, 4))
    with torch.no_grad():
        generated = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_k=20)
    assert generated.shape[1] > prompt.shape[1]
    print(f"[OK] Generate — output length {generated.shape[1]}")

    # loss path
    labels = x.clone()
    out_loss = model(x, labels=labels)
    assert out_loss["loss"] is not None
    print(f"[OK] Loss path — loss={out_loss['loss'].item():.4f}")

    print("\nPhase 1 smoke test: ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
