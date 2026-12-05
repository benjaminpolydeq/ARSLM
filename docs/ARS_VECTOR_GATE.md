# ARSCellFused — vector gate (quality v2)

## Change

| Before (scalar) | After (vector) |
|-----------------|----------------|
| `gate ∈ (0,1)` per batch item | `gate ∈ (0,1)^H` per dim |
| `Linear(ctx → H+1)` | `Linear(ctx → 2H)` |
| candidate linear | candidate + **SiLU** (default) |

Update:

```text
candidate = SiLU(W_c · ctx)
gate      = σ(W_g · ctx)          # shared fused matmul
h_t       = LN(h_{t-1} + gate ⊙ candidate + α · W_x x)
```

## API

```python
from arslm.core import ARSCellFused, ARSCellSequence

cell = ARSCellFused(128, 128, vector_gate=True)   # default
seq = ARSCellSequence(128, 128, fused=True, vector_gate=True)

# legacy scalar fused
cell_s = ARSCellFused(128, 128, vector_gate=False)
```

## Verify

```bash
pytest tests/test_ars_vector_gate.py -v
python scripts/train_ppl_compare.py --dim 128 --steps 400
```
