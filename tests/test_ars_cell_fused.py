"""Tests for fused ARSCell path (week 1-2 perf work)."""

from __future__ import annotations

import torch

from arslm.core.ars_cell import ARSCell, ARSCellFused, ARSCellSequence, ARSCellStack
from arslm.core.compile_utils import maybe_compile


def test_fused_shapes():
    cell = ARSCellFused(32, 64, dropout=0.0)
    h2 = torch.zeros(4, 64)
    h1 = torch.zeros(4, 64)
    x = torch.randn(4, 32)
    h, g = cell(h2, h1, x)
    assert h.shape == (4, 64)
    assert g.shape == (4,)
    assert torch.all((g >= 0) & (g <= 1))


def test_fused_backward():
    cell = ARSCellFused(16, 32, dropout=0.0)
    h2 = torch.zeros(2, 32)
    h1 = torch.zeros(2, 32)
    x = torch.randn(2, 16)
    h, _ = cell(h2, h1, x)
    h.sum().backward()
    assert cell.fused.weight.grad is not None


def test_sequence_fused_default():
    seq = ARSCellSequence(32, 32, num_layers=1, dropout=0.0, fused=True)
    x = torch.randn(2, 10, 32)
    y, state = seq(x)
    assert y.shape == (2, 10, 32)
    assert state is not None


def test_stack_legacy_still_works():
    stack = ARSCellStack(16, 24, num_layers=2, dropout=0.0, fused=False)
    assert isinstance(stack.cells[0], ARSCell)
    h2, h1 = stack.init_states(2, torch.device("cpu"), torch.float32)
    h, h2, h1, g = stack.step(torch.randn(2, 16), h2, h1)
    assert h.shape == (2, 24)


def test_maybe_compile_smoke():
    cell = ARSCellFused(16, 16, dropout=0.0)
    compiled = maybe_compile(cell, enabled=True, mode="default")
    # may be same object if compile unavailable; must still run
    h2 = torch.zeros(2, 16)
    h1 = torch.zeros(2, 16)
    x = torch.randn(2, 16)
    with torch.no_grad():
        h, g = compiled(h2, h1, x)
    assert h.shape == (2, 16)
