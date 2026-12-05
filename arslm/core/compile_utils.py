"""Optional torch.compile helpers for ARS modules."""

from __future__ import annotations

from typing import Any, Optional

import torch.nn as nn


def maybe_compile(
    module: nn.Module,
    *,
    enabled: bool = True,
    mode: str = "default",
    fullgraph: bool = False,
) -> nn.Module:
    """
    Wrap ``module`` with ``torch.compile`` when available and enabled.

    Returns the original module if compile is disabled or fails.
    """
    if not enabled:
        return module
    try:
        import torch

        return torch.compile(module, mode=mode, fullgraph=fullgraph)  # type: ignore[return-value]
    except Exception:
        return module


def compile_arscell_step(cell: nn.Module, **kwargs: Any) -> nn.Module:
    """Compile a single ARSCell / ARSCellFused step (best ROI)."""
    return maybe_compile(cell, fullgraph=True, **kwargs)
