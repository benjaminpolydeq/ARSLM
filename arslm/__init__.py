"""
ARSLM — Adaptive Recurrent State Language Model

Default path: hybrid blocks with ARSCell recurrent backend.
Legacy LSTM/GRU/RNN backends remain available via ARSLMConfig.recurrent_type.
"""

from arslm.config import ARSLMConfig
from arslm.model import ARSLM
from arslm.core.ars_cell import ARSCell, ARSCellSequence, ARSCellStack
from arslm.ars_native import ARSNativeConfig, ARSNativeLM

__version__ = "0.3.0"
__all__ = [
    "ARSLM",
    "ARSLMConfig",
    "ARSCell",
    "ARSCellStack",
    "ARSCellSequence",
    "ARSNativeLM",
    "ARSNativeConfig",
    "__version__",
]
