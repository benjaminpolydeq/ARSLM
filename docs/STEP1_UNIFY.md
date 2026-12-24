# Step 1 — Unify ARSLM on ARSCell

Verified locally (CPU, torch 2.14):

- tests/test_unify_ars.py: default recurrent is ARSCellSequence; forward, loss, backward, generate; LSTM baseline still runs.
- scripts/train_char_step.py (80 steps, toy repeating sentence):
  - ars_cell: val_loss=1.032 val_ppl=2.81 params=67712
  - lstm: val_loss=0.242 val_ppl=1.27 params=80320

Quality is not yet better than LSTM. The architecture thesis is now the default path.
