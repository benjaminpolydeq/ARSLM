"""ARSLM hybrid: ARSCell (default) or LSTM/GRU/RNN + attention + FFN."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from arslm.config import ARSLMConfig
from arslm.core.ars_cell import ARSCellSequence
from arslm.core.attention import AdaptiveAttention, LocalAttention, MultiHeadAttention
from arslm.core.recurrent import AdaptiveGRU, AdaptiveLSTM, AdaptiveRNN


class ARSLMBlock(nn.Module):
    def __init__(self, config: ARSLMConfig):
        super().__init__()
        self.config = config
        rtype = config.recurrent_type.lower()
        if rtype == "ars_cell":
            self.recurrent = ARSCellSequence(
                input_size=config.hidden_size,
                hidden_size=config.hidden_size,
                num_layers=1,
                dropout=config.hidden_dropout,
                residual_scale=config.ars_residual_scale,
                fused=True,
                vector_gate=config.vector_gate,
            )
        else:
            cls = {"lstm": AdaptiveLSTM, "gru": AdaptiveGRU, "rnn": AdaptiveRNN}[rtype]
            self.recurrent = cls(
                input_size=config.hidden_size,
                hidden_size=config.hidden_size,
                num_layers=1,
                dropout=config.hidden_dropout,
                bidirectional=config.bidirectional,
            )

        if config.use_adaptive_attention:
            self.attention = AdaptiveAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                dropout=config.attention_dropout,
            )
        elif config.local_attention_window is not None:
            self.attention = LocalAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                window_size=config.local_attention_window,
                dropout=config.attention_dropout,
            )
        else:
            self.attention = MultiHeadAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                dropout=config.attention_dropout,
            )

        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
            nn.Dropout(config.hidden_dropout),
        )
        eps = config.layer_norm_eps
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=eps)
        self.norm3 = nn.LayerNorm(config.hidden_size, eps=eps)

    def forward(self, hidden_states, attention_mask=None, recurrent_state=None):
        residual = hidden_states
        recurrent_out, new_state = self.recurrent(hidden_states, recurrent_state)
        if recurrent_out.size(-1) != residual.size(-1):
            if not hasattr(self, "_recurrent_proj"):
                self._recurrent_proj = nn.Linear(
                    recurrent_out.size(-1), residual.size(-1),
                    device=recurrent_out.device, dtype=recurrent_out.dtype,
                )
            recurrent_out = self._recurrent_proj(recurrent_out)
        hidden_states = self.norm1(residual + recurrent_out)
        residual = hidden_states
        attn_out = self.attention(hidden_states, attention_mask)
        hidden_states = self.norm2(residual + attn_out)
        residual = hidden_states
        hidden_states = self.norm3(residual + self.ffn(hidden_states))
        return hidden_states, new_state


class ARSLM(nn.Module):
    def __init__(self, config: ARSLMConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.embed_positions = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.embed_dropout = nn.Dropout(config.hidden_dropout)
        self.layers = nn.ModuleList([ARSLMBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids, attention_mask=None, labels=None):
        b, s = input_ids.shape
        pos = torch.arange(s, device=input_ids.device).unsqueeze(0).expand(b, -1)
        h = self.embed_dropout(self.embed_tokens(input_ids) + self.embed_positions(pos))
        states = [None] * len(self.layers)
        for i, layer in enumerate(self.layers):
            h, states[i] = layer(h, attention_mask, states[i])
        h = self.final_norm(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[..., :-1, :].contiguous().view(-1, logits.size(-1)),
                labels[..., 1:].contiguous().view(-1),
                ignore_index=self.config.pad_token_id,
            )
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=50, eos_token_id=None):
        """Append tokens using at most max_position_embeddings tokens of context.

        The returned sequence keeps the full prompt and all generated tokens.
        Once the context window fills, older tokens are dropped from each
        forward pass and learned positions restart at zero.
        """
        eos_token_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        generated = input_ids
        context_length = self.embed_positions.num_embeddings
        for _ in range(max_new_tokens):
            context = generated[:, -context_length:]
            logits = self.forward(context)["logits"][:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.clone()
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            generated = torch.cat([generated, nxt], dim=1)
            if (nxt == eos_token_id).all():
                break
        return generated

    def get_num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed_positions.weight.numel()
        return n
