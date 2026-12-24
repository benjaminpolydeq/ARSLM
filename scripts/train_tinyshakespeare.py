#!/usr/bin/env python3
"""Iso-budget char LM. One causal shift only, inside ARSLM.forward.

`labels` must be the same token ids as `input_ids`. The model applies the
standard next-token shift: CE(logits[:, :-1], labels[:, 1:]). Passing an
already shifted target trains t+2 and is wrong.

Defaults: steps=2000, batch=32, seq=128, layers=2, lr=1e-3, warmup=100.
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from arslm import ARSLM, ARSLMConfig


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float = 0.1) -> float:
    if total <= 1:
        return base
    warmup = min(max(warmup, 0), max(total - 1, 0))
    if step < warmup:
        return base * float(step + 1) / float(max(warmup, 1))
    progress = (step - warmup) / float(max(total - warmup, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (min_ratio + (1.0 - min_ratio) * cosine)


def load_split(path: str):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def batch(src, B, T):
    ix = torch.randint(0, len(src) - T - 1, (B,))
    return torch.stack([src[i : i + T] for i in ix])


@torch.no_grad()
def eval_ppl(model, val, T, iters):
    model.eval()
    losses = []
    for _ in range(iters):
        x = batch(val, 8, T)
        losses.append(model(x, labels=x)["loss"].item())
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def fit(kind, train, val, vocab, steps, d, layers, T, B, lr, warmup):
    torch.manual_seed(0)
    cfg = ARSLMConfig(
        vocab_size=vocab,
        hidden_size=d,
        num_layers=layers,
        num_attention_heads=4,
        intermediate_size=d * 2,
        max_position_embeddings=max(T, 64),
        recurrent_type=kind,
        use_adaptive_attention=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    model = ARSLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best = float("inf")
    t0 = time.perf_counter()
    log_every = max(steps // 5, 1)
    for step in range(steps):
        cur = lr_at(step, steps, lr, warmup)
        for group in opt.param_groups:
            group["lr"] = cur
        model.train()
        x = batch(train, B, T)
        opt.zero_grad()
        loss = model(x, labels=x)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            _, ppl = eval_ppl(model, val, T, 10)
            best = min(best, ppl)
            print(
                f"{kind:8s} step={step:4d} lr={cur:.6f} train={loss.item():.3f} "
                f"val_ppl={ppl:.2f} best={best:.2f}",
                flush=True,
            )
    _, final = eval_ppl(model, val, T, 20)
    nparams = sum(p.numel() for p in model.parameters())
    print(
        f"RESULT {kind} params={nparams} final_ppl={final:.2f} best_ppl={best:.2f} "
        f"sec={time.perf_counter() - t0:.1f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    args = ap.parse_args()
    train, val, vocab = load_split(args.data)
    print(
        f"train={len(train)} val={len(val)} vocab={vocab} steps={args.steps} "
        f"B={args.batch} T={args.seq} layers={args.layers} lr={args.lr} warmup={args.warmup}"
    )
    for kind in ("lstm", "ars_cell"):
        fit(
            kind, train, val, vocab,
            args.steps, args.dim, args.layers, args.seq, args.batch, args.lr, args.warmup,
        )


if __name__ == "__main__":
    main()
