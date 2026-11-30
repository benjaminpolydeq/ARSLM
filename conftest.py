"""Pytest configuration for ARSLM."""

from __future__ import annotations

import os
import sys

# Ensure project root is importable when running pytest from any cwd
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
