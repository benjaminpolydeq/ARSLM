# ARSCell port (Colab → package)

## Source

Experimental Colab notebook **ARSLM** on Google Drive  
`https://colab.research.google.com/drive/1lyLo8h6TZ2lLXfWTQL6Ja2-3ZENAErBY`

## What was ported

| Module | Role |
|--------|------|
| `arslm/core/ars_cell.py` | `ARSCell`, `ARSCellStack` |
| `arslm/ars_native.py` | `ARSNativeConfig`, `ARSNativeLM` |
| `tests/test_ars_cell.py` | unit / light integration tests |

## What was deliberately NOT ported

- HuggingFace `transformers` / PEFT LoRA paths
- Streamlit / Gradio / RAG / FAISS
- Duplicated agent "Task/Subtask" cells
- Tokenizer object required in the model constructor (replaced by `vocab_size`)

## Coexistence with hybrid ARSLM

- `arslm.model.ARSLM` — hybrid **nn.LSTM + multi-head attention** (current main path)
- `arslm.ars_native.ARSNativeLM` — **custom ARSCell** lineage from Colab

Both can be imported and compared scientifically.

```python
from arslm import ARSLM, ARSLMConfig           # hybrid
from arslm.ars_native import ARSNativeLM, ARSNativeConfig  # native cell
```

## Math (implemented)

```
h_t = h_{t-1} + gate * MLP([h_{t-1}, h_{t-2}, x_t]) + α * W_x x_t
gate = σ(MLP_g([h_{t-1}, h_{t-2}, x_t]))
```

Then dropout + LayerNorm.

## Verify

```bash
pip install -e ".[dev]"
pytest tests/test_ars_cell.py -v
```
