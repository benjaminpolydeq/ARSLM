"""
Legacy API integration test.

Skipped when the old FastAPI app is not available (from-scratch focus).
"""

import pytest


@pytest.mark.skip(reason="Legacy FastAPI health endpoint removed in from-scratch refactor")
def test_health_direct_call():
    pass
