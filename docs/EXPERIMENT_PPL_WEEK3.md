# Week 3–4 — Mini PPL experiment (ARSCellFused vs LSTM)

## Protocol

- **Task**: char-level language modeling
- **Data**: public-domain *Coriolanus* snippet (repeated ×4), 90/10 train/val
- **Model**: Embedding → recurrent backbone → Linear head
- **Backbones**: `nn.LSTM` · `ARSCellFused` · `ARSCell` (legacy)
- **Train**: AdamW, 400 steps, batch 32, seq 64, lr 2e-3, dropout 0.1
- **Metric**: validation cross-entropy → **perplexity** `exp(loss)`

```bash
pip install -e ".[dev]"
python scripts/train_ppl_compare.py --dim 128 --steps 400
```

## Lab results (CPU, measured 2026-12-05)

Corpus ~6.4k chars, vocab 48. Same seeds / steps.

| Model | Params | Best val PPL | Final val PPL | Notes |
|-------|--------|--------------|---------------|-------|
| **LSTM d=128** | 144 432 | **1.16** | **1.17** | Strongest |
| LSTM d=96 | 83 760 | 1.27 | 1.27 | Fewer params |
| **ARS-Fused d=160** | 118 929 | 1.48 | 1.49 | Closer param budget |
| ARS-Fused d=128 | 78 769 | 1.75 | 1.73 | Same d as LSTM-128 |

On a **tiny repeated** text both models approach memorization; **LSTM remains better** at equal width and still better when ARS is widened to reduce the param gap.

Earlier single-pass (non-repeated) run also favored LSTM (val PPL ~23 vs ~52 at d=128 after heavy overfitting).

## Interpretation (honest)

1. **ARSCellFused is trainable** and reaches low train loss.
2. At this scale it does **not** beat LSTM on val PPL.
3. Runtime remains higher for ARS (token loop).
4. This does **not** close the scientific case for ARS as a superior LM core — it is a **negative / inconclusive** quality signal at micro scale.

## What would change the conclusion

- Larger corpus (e.g. full TinyShakespeare, WikiText-2)
- Iso-FLOP / iso-wall-clock budgets, not only iso-dim
- Multiple seeds + error bars
- Downstream probes (not only char PPL)

## Next

- Scale data before claiming architectural advantage
- Or pivot ARSCell to auxiliary/hybrid role (local recurrence + attention) where its cost is justified by a measured gain
