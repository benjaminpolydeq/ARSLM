#!/usr/bin/env python3
"""Verified mini char-LM step: ARSLM (ARS default) vs LSTM baseline."""
import math
import torch
from arslm import ARSLM, ARSLMConfig

TEXT = ("the cat sat on the mat. the dog ran to the cat. " * 40)
chars = sorted(set(TEXT))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in TEXT])
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
V = len(chars)

def batch(src, B=16, T=32):
    ix = torch.randint(0, len(src) - T - 1, (B,))
    x = torch.stack([src[i:i+T] for i in ix])
    y = torch.stack([src[i+1:i+1+T] for i in ix])
    return x, y

def fit(kind, steps=80):
    torch.manual_seed(0)
    cfg = ARSLMConfig(
        vocab_size=V, hidden_size=64, num_layers=1, num_attention_heads=4,
        intermediate_size=128, max_position_embeddings=64,
        recurrent_type=kind, use_adaptive_attention=False,
        hidden_dropout=0.0, attention_dropout=0.0, tie_word_embeddings=True,
    )
    model = ARSLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        x, y = batch(train)
        opt.zero_grad()
        loss = model(x, labels=y)["loss"]
        loss.backward()
        opt.step()
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(10):
            x, y = batch(val, B=8)
            losses.append(model(x, labels=y)["loss"].item())
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean), sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    for kind in ("ars_cell", "lstm"):
        loss, ppl, nparams = fit(kind)
        print(f"{kind}: val_loss={loss:.3f} val_ppl={ppl:.2f} params={nparams}")
