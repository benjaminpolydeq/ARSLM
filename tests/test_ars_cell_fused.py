"""Tests for fused ARSCell. Default gate is scalar."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from arslm.core.ars_cell import ARSCell, ARSCellFused, ARSCellSequence, ARSCellStack
from arslm.core.compile_utils import maybe_compile


def test_default_gate_is_scalar():
    cell = ARSCellFused(32, 64, dropout=0.0)
    assert cell.vector_gate is False
    h, g = cell(torch.zeros(4, 64), torch.zeros(4, 64), torch.randn(4, 32))
    assert h.shape == (4, 64)
    assert g.shape == (4,)
    assert torch.all((g >= 0) & (g <= 1))


def test_vector_gate_opt_in():
    cell = ARSCellFused(32, 64, dropout=0.0, vector_gate=True)
    h, g = cell(torch.zeros(2, 64), torch.zeros(2, 64), torch.randn(2, 32))
    assert h.shape == (2, 64)
    assert g.shape == (2, 64)


def test_closed_scalar_gate_keeps_previous_state():
    hdim = 8
    cell = ARSCellFused(hdim, hdim, dropout=0.0, residual_scale=0.1, vector_gate=False)
    with torch.no_grad():
        cell.fused.weight.zero_()
        cell.fused.bias.zero_()
        cell.fused.bias[-1] = -40.0
    h_prev = torch.randn(2, hdim)
    h, g = cell(torch.randn(2, hdim), h_prev, torch.randn(2, hdim))
    assert torch.all(g < 1e-8)
    expected = F.layer_norm(h_prev, (hdim,))
    assert torch.allclose(h, expected, atol=1e-5)


def test_fused_backward():
    cell = ARSCellFused(16, 32, dropout=0.0)
    h, _ = cell(torch.zeros(2, 32), torch.zeros(2, 32), torch.randn(2, 16))
    h.sum().backward()
    assert cell.fused.weight.grad is not None


def test_sequence_fused_default():
    seq = ARSCellSequence(32, 32, num_layers=1, dropout=0.0, fused=True)
    assert seq.stack.cells[0].vector_gate is False
    y, state = seq(torch.randn(2, 10, 32))
    assert y.shape == (2, 10, 32)
    assert state is not None


def test_stack_legacy_still_works():
    stack = ARSCellStack(16, 24, num_layers=2, dropout=0.0, fused=False)
    assert isinstance(stack.cells[0], ARSCell)
    h2, h1 = stack.init_states(2, torch.device("cpu"), torch.float32)
    h, h2, h1, g = stack.step(torch.randn(2, 16), h2, h1)
    assert h.shape == (2, 24)
    assert g.shape == (2,)


def test_maybe_compile_smoke():
    cell = ARSCellFused(16, 16, dropout=0.0)
    compiled = maybe_compile(cell, enabled=False)
    with torch.no_grad():
        h, g = compiled(torch.zeros(2, 16), torch.zeros(2, 16), torch.randn(2, 16))
    assert h.shape == (2, 16)
    assert g.shape == (2,)
