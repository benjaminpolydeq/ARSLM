# 2000 steps, next-token loss, same recipe

Seed 0, TinyShakespeare 90/10, 2 layers, d=64, batch 32, seq 128, AdamW 1e-3, warmup 100, cosine to 1e-4, clip 1, dropout 0. Labels are the input ids. `ARSLM.forward` applies the single shift.

| Model | Params | Final val PPL | Time |
| --- | --- | --- | --- |
| LSTM | 162,880 | 1.02 | 132 s |
| ARSCell | 137,664 | 1.04 | 333 s |

Both start near 66 and fall through the floor after step 1200. This is not a quality win and not a literature-comparable PPL.

`MultiHeadAttention` has no causal mask when `attention_mask` is omitted. Position `t` can see token `t+1`, which is exactly the label. A probe at init already moves earlier logits when the last token changes. After training the model can copy the next character, so PPL goes to ~1.

The next measurement has to add a causal mask before any ARS vs LSTM claim.
