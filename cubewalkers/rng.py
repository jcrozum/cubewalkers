"""Random-number seeding utilities for cubewalkers."""

from __future__ import annotations

import random

import cupy as cp  # type: ignore


def seed(seed: int | None = None) -> None:
    """
    Seed the global RNGs used by cubewalkers.

    This calls :func:`cupy.random.seed` and :func:`random.seed`. Cubewalkers
    draws simulation randomness (initial conditions, asynchronous / set / PBN
    update masks) from CuPy's global RNG, and may use Python's ``random``
    module for automatic model names when ``model_name`` is omitted.

    Like classic NumPy ``numpy.random.seed``, this is a **global** seed: it is
    not isolated per :class:`~cubewalkers.model.Model`, and interleaved
    simulations share one stream. To reproduce a run, call ``seed`` again (and
    re-initialize walkers if needed) before repeating the same sequence of
    operations.

    Parameters
    ----------
    seed : int | None, optional
        Seed value. If ``None``, CuPy / Python re-seed from entropy according
        to their usual behavior.
    """
    random.seed(seed)
    cp.random.seed(seed)
