from unittest.mock import patch

import pytest

import cubewalkers as cw
from cubewalkers import rng

pytestmark = pytest.mark.mock


def test_seed_forwards_to_cupy_and_python_random():
    with (
        patch.object(rng.cp.random, "seed") as cp_seed,
        patch.object(rng.random, "seed") as py_seed,
    ):
        cw.seed(42)

    cp_seed.assert_called_once_with(42)
    py_seed.assert_called_once_with(42)


def test_seed_none_forwards_none():
    with (
        patch.object(rng.cp.random, "seed") as cp_seed,
        patch.object(rng.random, "seed") as py_seed,
    ):
        rng.seed(None)

    cp_seed.assert_called_once_with(None)
    py_seed.assert_called_once_with(None)


def test_model_seed_argument_seeds_before_init():
    with (
        patch.object(cw.Model, "initialize_walkers"),
        patch("cubewalkers.model.set_rng_seed") as set_seed,
    ):
        model = cw.Model(
            "A* = A\nB* = A or B",
            n_time_steps=1,
            n_walkers=1,
            model_name="seeded_model",
            seed=123,
        )

    set_seed.assert_called_once_with(123)
    assert model.name == "seeded_model"


def test_model_without_seed_does_not_call_set_rng_seed():
    with (
        patch.object(cw.Model, "initialize_walkers"),
        patch("cubewalkers.model.set_rng_seed") as set_seed,
    ):
        cw.Model(
            "A* = A",
            n_time_steps=1,
            n_walkers=1,
            model_name="unseeded_model",
        )

    set_seed.assert_not_called()
