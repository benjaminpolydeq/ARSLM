# Migration: ARSCell as default ARSLM backend

## Summary

| Before | After |
|--------|--------|
| `ARSLM` used `AdaptiveLSTM` by default | `ARSLM` uses **`ARSCell`** by default |
| ARSCell only in `ARSNativeLM` | ARSCell in **main hybrid stack** + native LM |
| `from arslm import ARSLM` only | Also exports `ARSCell`, `ARSNativeLM`, … |

## Config

```python
from arslm import ARSLM, ARSLMConfig

# Default (new)
cfg = ARSLMConfig(recurrent_type="ars_cell")  # implicit default

# Legacy hybrid backends still available
cfg_lstm = ARSLMConfig(recurrent_type="lstm")
cfg_gru  = ARSLMConfig(recurrent_type="gru")
cfg_rnn  = ARSLMConfig(recurrent_type="rnn")
```

## API

```python
from arslm import (
    ARSLM,
    ARSLMConfig,
    ARSCell,
    ARSCellStack,
    ARSCellSequence,
    ARSNativeLM,
    ARSNativeConfig,
)
```

- **`ARSLM`**: hybrid (recurrent → attention → FFN), recurrent = ARSCell by default  
- **`ARSNativeLM`**: pure ARSCell stack + additive attention (Colab-style, no MHA)

## Breaking changes

1. Default `recurrent_type` changed from `"lstm"` to `"ars_cell"`.  
   To restore old behaviour: `ARSLMConfig(recurrent_type="lstm")`.
2. `bidirectional=True` is **rejected** with `ars_cell`.
3. Package version bumped toward **0.3.0**.

## Verify

```bash
pip install -e ".[dev]"
pytest tests/test_ars_migration.py tests/test_ars_cell.py -v
```
