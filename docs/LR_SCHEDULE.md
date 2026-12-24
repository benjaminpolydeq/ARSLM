# Schedule: warmup + cosine decay

Used by `scripts/train_tinyshakespeare.py`.

| Point | Step (2000 total, warmup 100, peak 1e-3) | LR |
| --- | --- | --- |
| start | 0 | 1e-5 |
| end of warmup | 99 | 1e-3 |
| mid decay | 1050 | 5.5e-4 |
| last step | 1999 | 1e-4 (10% of peak) |

Linear warmup avoids a large Adam step on a cold recurrent state. Cosine then lowers the LR so the last steps refine instead of bouncing. Floor is 10% of the peak, not zero, so the last batches still move.

Defaults changed with the schedule: peak LR `1e-3` (was `3e-3` constant), dropout `0` for this comparison, grad clip `1.0`.
