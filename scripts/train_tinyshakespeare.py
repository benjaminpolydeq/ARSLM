#!/usr/bin/env python3
"""Iso-budget char LM on TinyShakespeare: ARSCell vs LSTM.

Expects the Karpathy TinyShakespeare file (public-domain Shakespeare):
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

Usage:
  python scripts/train_tinyshakespeare.py --data /path/to/input.txt --steps 120
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from arslm import ARSLM, ARSLMConfig


def load_split(path: str):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def batch(src, B, T):
    ix = torch.randint(0, len(src) - T - 1, (B,))
    x = torch.stack([src[i : i + T] for i in ix])
    y = torch.stack([src[i + 1 : i + T + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_ppl(model, val, vocab, T, B, iters):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = batch(val, B, T)
        losses.append(model(x, labels=y)["loss"].item())
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def fit(kind, train, val, vocab, steps, d, T, B, lr):
    torch.manual_seed(0)
    cfg = ARSLMConfig(
        vocab_size=vocab,
        hidden_size=d,
        num_layers=1,
        num_attention_heads=4,
        intermediate_size=d * 2,
        max_position_embeddings=T,
        recurrent_type=kind,
        use_adaptive_attention=False,
        hidden_dropout=0.1,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    model = ARSLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best = float("inf")
    t0 = time.perf_counter()
    for step in range(steps):
        model.train()
        x, y = batch(train, B, T)
        opt.zero_grad()
        loss = model(x, labels=y)["loss"]
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == steps - 1:
            _, ppl = eval_ppl(model, val, vocab, T, B, 20)
            best = min(best, ppl)
            print(f"{kind:8s} step={step:4d} train={loss.item():.3f} val_ppl={ppl:.2f} best={best:.2f}")
    _, final = eval_ppl(model, val, vocab, T, B, 30)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"RESULT {kind} params={nparams} final_ppl={final:.2f} best_ppl={best:.2f} sec={time.perf_counter()-t0:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    train, val, vocab = load_split(args.data)
    print(f"train={len(train)} val={len(val)} vocab={vocab}")
    for kind in ("lstm", "ars_cell"):
        fit(kind, train, val, vocab, args.steps, args.dim, args.seq, args.batch, args.lr)


if __name__ == "__main__":
    main()
