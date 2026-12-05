"""Tests for vector-gate ARSCellFused."""

from __future__ import annotations

import torch

from arslm.core.ars_cell import ARSCellFused, ARSCellSequence


def test_vector_gate_shapes():
    cell = ARSCellFused(32, 64, dropout=0.0, vector_gate=True)
    h2 = torch.zeros(4, 64)
    h1 = torch.zeros(4, 64)
    x = torch.randn(4, 32)
    h, g = cell(h2, h1, x)
    assert h.shape == (4, 64)
    assert g.shape == (4, 64)  # vector gate
    assert torch.all((g >= 0) & (g <= 1))


def test_scalar_gate_shapes():
    cell = ARSCellFused(32, 64, dropout=0.0, vector_gate=False)
    h, g = cell(torch.zeros(2, 64), torch.zeros(2, 64), torch.randn(2, 32))
    assert h.shape == (2, 64)
    assert g.shape == (2,)


def test_vector_gate_backward():
    cell = ARSCellFused(16, 32, dropout=0.0, vector_gate=True)
    h, _ = cell(torch.zeros(2, 32), torch.zeros(2, 32), torch.randn(2, 16))
    h.sum().backward()
    assert cell.fused.weight.grad is not None


def test_sequence_vector_gate_default():
    seq = ARSCellSequence(24, 24, num_layers=1, dropout=0.0, fused=True, vector_gate=True)
    y, _ = seq(torch.randn(2, 8, 24))
    assert y.shape == (2, 8, 24)


def test_silu_vs_none_runs():
    for act in ("silu", "relu", "tanh", "none"):
        cell = ARSCellFused(8, 8, dropout=0.0, candidate_activation=act)
        h, g = cell(torch.zeros(1, 8), torch.zeros(1, 8), torch.randn(1, 8))
        assert h.shape == (1, 8)
