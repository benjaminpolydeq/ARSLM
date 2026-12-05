#!/usr/bin/env python3
"""Throughput bench: ARSCell vs ARSCellFused vs nn.LSTM (tok/s)."""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from arslm.core.ars_cell import ARSCell, ARSCellFused, ARSCellSequence
from arslm.core.compile_utils import maybe_compile


def bench_fwd(model: nn.Module, x: torch.Tensor, warmup: int, runs: int) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            y = model(x)
            if isinstance(y, tuple):
                y = y[0]
            _ = y.sum()
        t0 = time.perf_counter()
        for _ in range(runs):
            y = model(x)
            if isinstance(y, tuple):
                y = y[0]
            _ = y.sum()
        return (time.perf_counter() - t0) / runs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    B, T, D = args.batch, args.seq, args.dim
    x = torch.randn(B, T, D)
    tokens = B * T

    print(f"torch {torch.__version__} | B={B} T={T} D={D} compile={args.compile}")
    print(f"{'name':22s} {'ms':>10} {'tok/s':>12} {'params':>10}")

    configs = [
        ("nn.LSTM", nn.LSTM(D, D, batch_first=True)),
        ("ARSCellSequence-legacy", ARSCellSequence(D, D, 1, dropout=0.0, fused=False)),
        ("ARSCellSequence-fused", ARSCellSequence(D, D, 1, dropout=0.0, fused=True)),
    ]

    for name, model in configs:
        if args.compile and not name.startswith("nn."):
            model = maybe_compile(model, mode="default")
            # trigger compile
            with torch.no_grad():
                _ = model(x)
        ms = bench_fwd(model, x, args.warmup, args.runs) * 1000
        tps = tokens / (ms / 1000.0)
        params = sum(p.numel() for p in model.parameters()) if hasattr(model, "parameters") else 0
        # compiled modules still expose parameters through _orig_mod sometimes
        try:
            params = sum(p.numel() for p in model.parameters())
        except Exception:
            params = -1
        print(f"{name:22s} {ms:10.2f} {tps:12.0f} {params:10d}")

    # single-step cell microbench
    print("\nSingle-step cell (µs/call):")
    for name, cell in [("ARSCell", ARSCell(D, D, 0.0)), ("ARSCellFused", ARSCellFused(D, D, 0.0))]:
        if args.compile:
            cell = maybe_compile(cell, mode="default", fullgraph=True)
            with torch.no_grad():
                cell(torch.zeros(B, D), torch.zeros(B, D), torch.randn(B, D))
        h2 = torch.zeros(B, D)
        h1 = torch.zeros(B, D)
        xx = torch.randn(B, D)
        cell.eval()
        with torch.no_grad():
            for _ in range(20):
                h1, _ = cell(h2, h1, xx)
                h2 = h1
            t0 = time.perf_counter()
            for _ in range(100):
                h1, _ = cell(h2, h1, xx)
                h2 = h1
            us = (time.perf_counter() - t0) / 100 * 1e6
        print(f"  {name:16s} {us:8.1f} µs")


if __name__ == "__main__":
    main()
