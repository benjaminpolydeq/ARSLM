"""
ARSCell — Adaptive Recurrent State Cell

- ARSCell: original multi-MLP cell (Colab lineage, reference)
- ARSCellFused: fused Linear cell; default uses **vector gate** (dim H)
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


class ARSCell(nn.Module):
    """Original adaptive cell (multi-MLP). Prefer ARSCellFused for speed."""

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
        ctx = torch.cat([h_prev1, h_prev2, x], dim=-1)
        candidate = self.candidate_mlp(ctx)
        gate = self.gate_net(ctx).squeeze(-1)
        residual = self.res_proj(x)
        h_t = h_prev1 + gate.unsqueeze(-1) * candidate + self.residual_scale * residual
        h_t = self.norm(self.dropout(h_t))
        return h_t, gate


class ARSCellFused(nn.Module):
    """
    Fused adaptive cell with **vector gate** (quality v2).

    ctx = [h_{t-1}, h_{t-2}, x_t]
    [candidate_raw || gate_logits] = Linear(ctx)   # shape (B, 2H)
    candidate = SiLU(candidate_raw)                 # non-linearity, still 1 matmul
    gate = σ(gate_logits)                           # (B, H) per-dim gate
    residual = W_x x_t
    h_t = LN(Dropout(h_{t-1} + gate ⊙ candidate + α * residual))

    Set ``vector_gate=False`` to recover scalar-gate fused behaviour.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
        vector_gate: bool = True,
        candidate_activation: str = "silu",
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.residual_scale = residual_scale
        self.vector_gate = vector_gate
        self.candidate_activation = candidate_activation

        ctx_dim = hidden_size * 2 + input_size
        out_dim = hidden_size + (hidden_size if vector_gate else 1)
        self.fused = nn.Linear(ctx_dim, out_dim)
        self.res_proj = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def _activate_candidate(self, raw: torch.Tensor) -> torch.Tensor:
        if self.candidate_activation == "silu":
            return F.silu(raw)
        if self.candidate_activation == "relu":
            return F.relu(raw)
        if self.candidate_activation == "tanh":
            return torch.tanh(raw)
        if self.candidate_activation in ("none", "identity", ""):
            return raw
        raise ValueError(f"Unknown candidate_activation={self.candidate_activation!r}")

    def forward(
        self,
        h_prev2: torch.Tensor,
        h_prev1: torch.Tensor,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.cat([h_prev1, h_prev2, x], dim=-1)
        fused = self.fused(ctx)
        candidate = self._activate_candidate(fused[:, : self.hidden_size])

        if self.vector_gate:
            gate = torch.sigmoid(fused[:, self.hidden_size :])  # (B, H)
            update = gate * candidate
        else:
            gate = torch.sigmoid(fused[:, self.hidden_size])  # (B,)
            update = gate.unsqueeze(-1) * candidate

        residual = self.res_proj(x)
        h_t = h_prev1 + update + self.residual_scale * residual
        h_t = self.norm(self.dropout(h_t))
        return h_t, gate


def _cell_cls(fused: bool) -> Type[nn.Module]:
    return ARSCellFused if fused else ARSCell


class ARSCellStack(nn.Module):
    """Stack of ARS cells run token-by-token."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
        fused: bool = True,
        vector_gate: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.fused = fused

        cells = []
        for i in range(num_layers):
            in_dim = input_size if i == 0 else hidden_size
            if fused:
                cells.append(
                    ARSCellFused(
                        input_size=in_dim,
                        hidden_size=hidden_size,
                        dropout=dropout,
                        residual_scale=residual_scale,
                        vector_gate=vector_gate,
                    )
                )
            else:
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
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        zeros = [
            torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype)
            for _ in range(self.num_layers)
        ]
        return [z.clone() for z in zeros], [z.clone() for z in zeros]

    def step(
        self,
        x: torch.Tensor,
        h_prev2_list: list,
        h_prev1_list: list,
    ) -> Tuple[torch.Tensor, list, list, torch.Tensor]:
        h_in = x
        new_prev2, new_prev1 = [], []
        gate = None
        h_out = None
        for layer, cell in enumerate(self.cells):
            h_out, gate = cell(h_prev2_list[layer], h_prev1_list[layer], h_in)
            new_prev2.append(h_prev1_list[layer])
            new_prev1.append(h_out)
            h_in = h_out
        assert h_out is not None and gate is not None
        return h_out, new_prev2, new_prev1, gate


class ARSCellSequence(nn.Module):
    """Sequence wrapper: output, state = module(input, state)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = False,
        residual_scale: float = 0.1,
        fused: bool = True,
        vector_gate: bool = True,
    ) -> None:
        super().__init__()
        if bidirectional:
            raise ValueError("ARSCellSequence does not support bidirectional=True")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.stack = ARSCellStack(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            residual_scale=residual_scale,
            fused=fused,
            vector_gate=vector_gate,
        )

    def forward(
        self,
        input: torch.Tensor,
        hidden_state: Optional[Tuple[list, list]] = None,
    ) -> Tuple[torch.Tensor, Tuple[list, list]]:
        batch, seq_len, _ = input.size()
        if hidden_state is None:
            h_prev2, h_prev1 = self.stack.init_states(
                batch, input.device, input.dtype
            )
        else:
            h_prev2, h_prev1 = hidden_state

        outputs = []
        for t in range(seq_len):
            h_top, h_prev2, h_prev1, _ = self.stack.step(
                input[:, t, :], h_prev2, h_prev1
            )
            outputs.append(h_top.unsqueeze(1))
        return torch.cat(outputs, dim=1), (h_prev2, h_prev1)
