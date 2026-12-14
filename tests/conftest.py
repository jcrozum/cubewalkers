"""Shared pytest configuration for cubewalkers tests."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: needs a CUDA device / CuPy GPU")
    config.addinivalue_line(
        "markers", "mock: substitutes mocks/fakes for CuPy GPU behavior"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip GPU-marked tests when no CUDA device is available."""
    try:
        import cupy as cp

        if cp.cuda.is_available():
            return
    except Exception:
        pass

    skip_gpu = pytest.mark.skip(reason="CUDA device required")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
