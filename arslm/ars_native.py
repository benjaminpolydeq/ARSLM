"""
Native ARS language model (Colab lineage).

Uses ARSCell stacks instead of nn.LSTM. Kept separate from arslm.model.ARSLM
(hybrid LSTM + multi-head attention) so both designs can be compared.

Public class name: ARSNativeLM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from arslm.core.ars_cell import ARSCellStack


@dataclass
class ARSNativeConfig:
    vocab_size: int = 1000
    emb_dim: int = 64
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    residual_scale: float = 0.1
    pad_token_id: int = 0
    eos_token_id: int = 2


class ARSNativeLM(nn.Module):
    """
    Embed → ARSCell stack (token loop) → additive attention over history → LM head.
    """

    def __init__(self, config: ARSNativeConfig) -> None:
        super().__init__()
        self.config = config

        self.embed = nn.Embedding(
            config.vocab_size, config.emb_dim, padding_idx=config.pad_token_id
        )
        self.stack = ARSCellStack(
            input_size=config.emb_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            residual_scale=config.residual_scale,
        )
        # Additive attention over past top-layer states (causal by construction)
        self.attention = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, 1),
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            input_ids: (batch, seq)
            labels: optional (batch, seq) for LM loss
        """
        bsz, seq_len = input_ids.shape
        emb = self.embed(input_ids)  # (B, T, E)
        device, dtype = emb.device, emb.dtype

        h_prev2, h_prev1 = self.stack.init_states(bsz, device, dtype)
        history = []  # list of (B, 1, H)
        logits_steps = []

        for t in range(seq_len):
            h_top, h_prev2, h_prev1, _gate = self.stack.step(
                emb[:, t, :], h_prev2, h_prev1
            )
            history.append(h_top.unsqueeze(1))
            hist = torch.cat(history, dim=1)  # (B, t+1, H)

            scores = self.attention(hist)  # (B, t+1, 1)
            weights = F.softmax(scores, dim=1)
            context = torch.sum(weights * hist, dim=1)  # (B, H)
            attended = h_top + context
            logits_steps.append(self.lm_head(attended).unsqueeze(1))

        logits = torch.cat(logits_steps, dim=1)  # (B, T, V)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=self.config.pad_token_id,
            )

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
    ) -> torch.Tensor:
        generated = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(generated)
            next_logits = out["logits"][:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                k = min(max(top_k, 1), next_logits.size(-1))
                v, _ = torch.topk(next_logits, k)
                next_logits = next_logits.clone()
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
            if (next_token == self.config.eos_token_id).all():
                break
        return generated

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
