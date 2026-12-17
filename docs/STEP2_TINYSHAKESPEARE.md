# Step 2 — TinyShakespeare, iso-budget

Protocol (CPU, torch 2.14, seed 0):

- Data: TinyShakespeare, 1,115,394 chars, vocab 65, 90/10 split
- Model: `ARSLM`, 1 layer, d=64, heads=4, FFN=128, dropout 0.1, no adaptive attention
- Train: AdamW lr 3e-3, weight decay 0.01, batch 16, seq 64, 120 steps
- Backbones: `recurrent_type=lstm` vs `ars_cell` (fused vector gate)

| Model | Params | Best val PPL | Final val PPL | Time |
| --- | --- | --- | --- | --- |
| LSTM | 83,584 | 21.68 | 21.84 | 2.3 s |
| ARSCell | 70,976 | 27.05 | 28.25 | 4.6 s |

Both learn (PPL falls from ~57). LSTM is still better and faster at this budget.
This is a short run (~123k tokens), not a final paper result. Longer training is the next measurement, not a reason to claim a win.
