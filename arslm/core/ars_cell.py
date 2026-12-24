"""ARSCell. Default gate is a scalar that mixes the previous state and the new candidate."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mix(h_prev1: torch.Tensor, new: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """g=0 keeps h_prev1, g=1 takes the new candidate. Scalar or vector gate."""
    if gate.ndim == 1:
        gate = gate.unsqueeze(-1)
    return (1.0 - gate) * h_prev1 + gate * new


class ARSCell(nn.Module):
    """Legacy MLP cell. Scalar gate."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1, residual_scale: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.residual_scale = residual_scale
        ctx = hidden_size * 2 + input_size
        self.candidate_mlp = nn.Sequential(
            nn.Linear(ctx, hidden_size * 2), nn.ReLU(), nn.Linear(hidden_size * 2, hidden_size)
        )
        self.gate_net = nn.Sequential(
            nn.Linear(ctx, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1), nn.Sigmoid()
        )
        self.res_proj = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, h_prev2, h_prev1, x):
        ctx = torch.cat([h_prev1, h_prev2, x], dim=-1)
        candidate = self.candidate_mlp(ctx)
        gate = self.gate_net(ctx).squeeze(-1)
        new = candidate + self.residual_scale * self.res_proj(x)
        h_t = _mix(h_prev1, new, gate)
        return self.norm(self.dropout(h_t)), gate


class ARSCellFused(nn.Module):
    """Fused cell. vector_gate=False is the default: one scalar per token."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
        vector_gate: bool = False,
        candidate_activation: str = "silu",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.residual_scale = residual_scale
        self.vector_gate = vector_gate
        self.candidate_activation = candidate_activation
        ctx = hidden_size * 2 + input_size
        out = hidden_size + (hidden_size if vector_gate else 1)
        self.fused = nn.Linear(ctx, out)
        self.res_proj = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def _act(self, raw):
        name = self.candidate_activation
        if name == "silu":
            return F.silu(raw)
        if name == "relu":
            return F.relu(raw)
        if name == "none":
            return raw
        raise ValueError(name)

    def forward(self, h_prev2, h_prev1, x):
        fused = self.fused(torch.cat([h_prev1, h_prev2, x], dim=-1))
        candidate = self._act(fused[:, : self.hidden_size])
        new = candidate + self.residual_scale * self.res_proj(x)
        if self.vector_gate:
            gate = torch.sigmoid(fused[:, self.hidden_size :])
        else:
            gate = torch.sigmoid(fused[:, self.hidden_size])
        h_t = _mix(h_prev1, new, gate)
        return self.norm(self.dropout(h_t)), gate


class ARSCellStack(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.1, residual_scale=0.1, fused=True, vector_gate=False):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        cells = []
        for i in range(num_layers):
            in_dim = input_size if i == 0 else hidden_size
            if fused:
                cells.append(ARSCellFused(in_dim, hidden_size, dropout, residual_scale, vector_gate))
            else:
                cells.append(ARSCell(in_dim, hidden_size, dropout, residual_scale))
        self.cells = nn.ModuleList(cells)

    def init_states(self, batch, device, dtype):
        zeros = [torch.zeros(batch, self.hidden_size, device=device, dtype=dtype) for _ in self.cells]
        return [z.clone() for z in zeros], [z.clone() for z in zeros]

    def step(self, x, h2, h1):
        h_in = x
        n2, n1 = [], []
        gate = None
        h_out = None
        for i, cell in enumerate(self.cells):
            h_out, gate = cell(h2[i], h1[i], h_in)
            n2.append(h1[i])
            n1.append(h_out)
            h_in = h_out
        return h_out, n2, n1, gate


class ARSCellSequence(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.1, bidirectional=False, residual_scale=0.1, fused=True, vector_gate=False):
        super().__init__()
        if bidirectional:
            raise ValueError("ARSCellSequence does not support bidirectional")
        self.stack = ARSCellStack(input_size, hidden_size, num_layers, dropout, residual_scale, fused, vector_gate)
        self.hidden_size = hidden_size

    def forward(self, input, hidden_state=None):
        b, t, _ = input.shape
        if hidden_state is None:
            h2, h1 = self.stack.init_states(b, input.device, input.dtype)
        else:
            h2, h1 = hidden_state
        outs = []
        for i in range(t):
            top, h2, h1, _ = self.stack.step(input[:, i, :], h2, h1)
            outs.append(top.unsqueeze(1))
        return torch.cat(outs, dim=1), (h2, h1)
