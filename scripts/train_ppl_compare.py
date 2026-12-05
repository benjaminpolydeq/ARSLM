#!/usr/bin/env python3
"""
Week 3–4 experiment: char-level LM PPL — ARSCellFused vs nn.LSTM.

Usage:
  python scripts/train_ppl_compare.py
  python scripts/train_ppl_compare.py --steps 400 --dim 128
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arslm.core.ars_cell import ARSCellSequence

# Public-domain Shakespeare (Coriolanus) snippet — repeated for length.
CORPUS = """
First Citizen: Before we proceed any further, hear me speak.
All: Speak, speak.
First Citizen: You are all resolved rather to die than to famish?
All: Resolved. resolved.
First Citizen: First, you know Caius Marcius is chief enemy to the people.
All: We know't, we know't.
First Citizen: Let us kill him, and we'll have corn at our own price.
All: No more talking on't; let it be done: away, away!
Second Citizen: One word, good citizens.
First Citizen: We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them. Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.
Second Citizen: Would you proceed especially against Caius Marcius?
All: Against him first: he's a very dog to the commonalty.
Second Citizen: Consider you what services he has done for his country?
First Citizen: Very well; and could be content to give him good
report fort, but that he pays himself with being proud.
Second Citizen: Nay, but speak not maliciously.
First Citizen: I say unto you, what he hath done famously, he did
it to that end: though soft-conscienced men can be
content to say it was for his country he did it to
please his mother and to be partly proud; which he
is, even till the altitude of his virtue.
""".strip()


class LSTMSeq(nn.Module):
    def __init__(self, d: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.lstm(x)
        return self.drop(y)


class ARSSeq(nn.Module):
    def __init__(self, d: int, dropout: float = 0.1, fused: bool = True) -> None:
        super().__init__()
        self.seq = ARSCellSequence(d, d, num_layers=1, dropout=dropout, fused=fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.seq(x)
        return y


class TinyLM(nn.Module):
    def __init__(self, vocab: int, d: int, backbone: nn.Module) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.backbone = backbone
        self.head = nn.Linear(d, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(self.emb(ids)))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build_data(repeat: int = 4):
    text = (CORPUS + "\n") * repeat
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train, val, vocab = build_data()
    print(f"train_chars={len(train)} val_chars={len(val)} vocab={vocab}")

    def get_batch(split: str):
        src = train if split == "train" else val
        ix = torch.randint(0, max(1, len(src) - args.seq - 1), (args.batch,))
        x = torch.stack([src[i : i + args.seq] for i in ix])
        y = torch.stack([src[i + 1 : i + args.seq + 1] for i in ix])
        return x, y

    @torch.no_grad()
    def eval_ppl(model: nn.Module, iters: int = 40) -> Tuple[float, float]:
        model.eval()
        losses = []
        for _ in range(iters):
            x, y = get_batch("val")
            loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
            losses.append(loss.item())
        mean = sum(losses) / len(losses)
        return mean, math.exp(mean)

    def run(name: str, model: nn.Module) -> Dict:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        best = float("inf")
        t0 = time.perf_counter()
        for step in range(args.steps):
            model.train()
            x, y = get_batch("train")
            opt.zero_grad()
            loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == args.steps - 1:
                _, ppl = eval_ppl(model)
                best = min(best, ppl)
                print(
                    f"{name:12s} step={step:4d} train={loss.item():.3f} "
                    f"val_ppl={ppl:.2f} best={best:.2f}"
                )
        val_loss, val_ppl = eval_ppl(model, iters=50)
        return {
            "name": name,
            "params": count_params(model),
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "best_val_ppl": best,
            "seconds": time.perf_counter() - t0,
        }

    results = []
    configs = [
        ("LSTM", TinyLM(vocab, args.dim, LSTMSeq(args.dim, 0.1))),
        ("ARS-Fused", TinyLM(vocab, args.dim, ARSSeq(args.dim, 0.1, fused=True))),
        ("ARS-Legacy", TinyLM(vocab, args.dim, ARSSeq(args.dim, 0.1, fused=False))),
    ]
    for name, model in configs:
        print(f"\n=== {name} params={count_params(model)} ===")
        results.append(run(name, model))

    print("\n===== SUMMARY =====")
    print(f"{'name':12s} {'params':>8} {'val_ppl':>10} {'best_ppl':>10} {'sec':>8}")
    for r in results:
        print(
            f"{r['name']:12s} {r['params']:8d} {r['val_ppl']:10.2f} "
            f"{r['best_val_ppl']:10.2f} {r['seconds']:8.1f}"
        )


if __name__ == "__main__":
    main()
