# Causal TinyShakespeare, 2000 steps

Protocol. Character TinyShakespeare, 90/10 split. Token ids are shifted by +1 so pad id 0 is unused and is not a real character. Two layers, hidden 64, 4 heads, sequence 128, batch 32, AdamW 1e-3, weight decay 0.01, warmup 100 then cosine down to 10% of the base lr, dropout 0, seed 0. Self-attention is causal. ARS uses the scalar gate. `use_adaptive_attention=False`, so both models share the same causal multi-head attention and only the recurrent core changes. Final perplexity is `exp` of the mean loss over 20 validation batches of size 8.

| model | params | final PPL | best logged PPL | seconds |
|---|---:|---:|---:|---:|
| LSTM | 162944 | 6.42 | 6.57 | 169.4 |
| ARS scalar | 113410 | 6.28 | 5.93 | 368.2 |

The old perplexity near 1.0 was invalid: attention could see the token being predicted. Under this causal run the floor is gone. ARS is slightly ahead on this one seed and uses fewer parameters. It is also about 2.2 times slower, because the cell is still a Python loop. One seed is not a claim of superiority.
