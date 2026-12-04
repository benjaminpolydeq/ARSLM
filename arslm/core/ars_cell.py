"""
ARSCell — Adaptive Recurrent State Cell

Ported and cleaned from the experimental Colab lab notebook
(https://colab.research.google.com/drive/1lyLo8h6TZ2lLXfWTQL6Ja2-3ZENAErBY).

This is the custom cell that was missing from the hybrid LSTM-based path
in arslm/model.py. It is intentionally self-contained and does not depend
on HuggingFace, LoRA, or RAG.

Update rule (as implemented):

    ctx = [h_{t-1}, h_{t-2}, x_t]
    candidate = MLP_c(ctx)
    gate      = σ(MLP_g(ctx))          # scalar in (0, 1) per batch item
    residual  = W_x x_t
    h_t       = h_{t-1} + gate * candidate + α * residual
    h_t       = LayerNorm(Dropout(h_t))

Note: the difference (h_{t-1} - h_{t-2}) is computed in the Colab original
but the gate/candidate networks consume the concatenated context, not the
difference vector alone. This port preserves that behaviour.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ARSCell(nn.Module):
    """Adaptive recurrent cell with two-step state (h_{t-2}, h_{t-1})."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.residual_scale = residual_scale

        ctx_dim = hidden_size * 2 + input_size

        self.candidate_mlp = nn.Sequential(
            nn.Linear(ctx_dim, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(ctx_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
        self.res_proj = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        h_prev2: torch.Tensor,
        h_prev1: torch.Tensor,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h_prev2: (batch, hidden_size) state at t-2
            h_prev1: (batch, hidden_size) state at t-1
            x:       (batch, input_size)  input at t

        Returns:
            h_t:  (batch, hidden_size)
            gate: (batch,) adaptive gate values
        """
        # diff is part of the original design note; kept for clarity / future use
        _diff = h_prev1 - h_prev2

        ctx = torch.cat([h_prev1, h_prev2, x], dim=-1)
        candidate = self.candidate_mlp(ctx)
        gate = self.gate_net(ctx).squeeze(-1)
        residual = self.res_proj(x)

        h_t = h_prev1 + gate.unsqueeze(-1) * candidate + self.residual_scale * residual
        h_t = self.norm(self.dropout(h_t))
        return h_t, gate


class ARSCellStack(nn.Module):
    """
    Stack of ARSCell layers run token-by-token.

    Layer 0 consumes input_size features; deeper layers consume hidden_size.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        cells = []
        for i in range(num_layers):
            in_dim = input_size if i == 0 else hidden_size
            cells.append(
                ARSCell(
                    input_size=in_dim,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    residual_scale=residual_scale,
                )
            )
        self.cells = nn.ModuleList(cells)

    def init_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[list, list]:
        zeros = [
            torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype)
            for _ in range(self.num_layers)
        ]
        # return copies for h_{t-2} and h_{t-1}
        return [z.clone() for z in zeros], [z.clone() for z in zeros]

    def step(
        self,
        x: torch.Tensor,
        h_prev2_list: list,
        h_prev1_list: list,
    ) -> Tuple[torch.Tensor, list, list, torch.Tensor]:
        """
        Process one time step.

        Returns:
            h_top: new top-layer hidden state (batch, hidden)
            new_h_prev2_list, new_h_prev1_list
            gate: gate from the last layer (batch,)
        """
        h_in = x
        new_prev2, new_prev1 = [], []
        gate = None
        h_out = None

        for layer, cell in enumerate(self.cells):
            h_out, gate = cell(h_prev2_list[layer], h_prev1_list[layer], h_in)
            new_prev2.append(h_prev1_list[layer])
            new_prev1.append(h_out)
            h_in = h_out  # next layer input

        assert h_out is not None and gate is not None
        return h_out, new_prev2, new_prev1, gate
