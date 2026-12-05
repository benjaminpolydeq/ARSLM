# Perf week 1–2 — fused ARSCell + compile + benches

## Goals

1. Reduce kernel launches in the ARS step
2. Optional `torch.compile`
3. Reproducible tok/s micro-benchmark

## Changes

| Item | Detail |
|------|--------|
| `ARSCellFused` | 1× `Linear(ctx → H+1)` for candidate+gate |
| `ARSCell` | kept as legacy reference |
| `ARSCellStack` / `ARSCellSequence` | `fused=True` by default |
| `maybe_compile` | `arslm.core.compile_utils` |
| `scripts/bench_ars_cell.py` | LSTM vs legacy vs fused |

## Usage

```python
from arslm.core import ARSCellFused, ARSCellSequence, maybe_compile

seq = ARSCellSequence(128, 128, fused=True)
seq = maybe_compile(seq)  # optional
```

```bash
python scripts/bench_ars_cell.py --batch 8 --seq 128 --dim 128
python scripts/bench_ars_cell.py --compile
pytest tests/test_ars_cell_fused.py -v
```

## Expected

- Fused cell: fewer params + fewer launches than multi-MLP `ARSCell`
- `torch.compile` on the **cell step**: ~1.5–2× on CPU (measured in lab)
- Still slower than `nn.LSTM` until chunking/kernel work (week 3+)

## Next (week 3–4)

- Mini train + PPL vs LSTM iso-params
- Chunked sequence / scan experiments
