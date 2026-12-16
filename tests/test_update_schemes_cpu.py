from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cubewalkers import update_schemes

pytestmark = pytest.mark.mock


class _Random:
    def random(self, size=None, dtype=None):
        arr = np.random.random(size)
        if dtype is not None:
            return arr.astype(dtype)
        return arr


def _cupy_like():
    return SimpleNamespace(
        float32=np.float32,
        int32=np.int32,
        ones=lambda shape, dtype=None: np.ones(shape, dtype=dtype or np.float32),
        zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype or np.float32),
        floor=np.floor,
        ceil=np.ceil,
        random=_Random(),
    )


def test_synchronous_masks_with_numpy_backend():
    with patch.object(update_schemes, "cp", _cupy_like()):
        sync = update_schemes.synchronous(0, 2, 3, None)
        pbn = update_schemes.synchronous_PBN(0, 2, 3, None)
        dep = update_schemes.synchronous_PBN_dependent(0, 2, 3, None)

    assert sync.shape == (2, 3)
    assert np.all(sync == 1)
    assert pbn.shape == (2, 3)
    assert np.all((pbn > 0) & (pbn <= 1))
    assert dep.shape == (2, 3)


def test_asynchronous_set_masks_with_numpy_backend():
    with patch.object(update_schemes, "cp", _cupy_like()):
        plain = update_schemes.asynchronous_set(0, 4, 5, None, set_update_prob=1.0)
        pbn = update_schemes.asynchronous_set_PBN(0, 4, 5, None, set_update_prob=1.0)
        dep = update_schemes.asynchronous_set_PBN_dependent(
            0, 4, 5, None, set_update_prob=1.0
        )

    assert plain.shape == (4, 5)
    assert np.all(plain == 1)
    assert pbn.shape == (4, 5)
    assert dep.shape == (4, 5)


def test_asynchronous_masks_call_kernel():
    fake_kernel = MagicMock()
    with patch.object(update_schemes, "cp", _cupy_like()), patch.object(
        update_schemes, "asynchronous_kernel", fake_kernel
    ):
        mask = update_schemes.asynchronous(0, 3, 4, None, threads_per_block=(2, 2))
        pbn = update_schemes.asynchronous_PBN(0, 3, 4, None, threads_per_block=(2, 2))

    assert mask.shape == (3, 4)
    assert pbn.shape == (3, 4)
    assert fake_kernel.call_count == 2


def test_compute_blocks_per_grid_walkers_nodes():
    from cubewalkers.simulation import compute_blocks_per_grid

    # threads_per_block=(w_threads, n_threads); N=3, W=4, tpb=(4, 2) → (2, 2)
    assert compute_blocks_per_grid(3, 4, (4, 2)) == (2, 2)
    assert compute_blocks_per_grid(5, 100, (32, 1)) == (4, 6)


def test_asynchronous_masks_unequal_threads_per_block():
    fake_kernel = MagicMock()
    tpb = (4, 2)  # (walkers, nodes)
    with patch.object(update_schemes, "cp", _cupy_like()), patch.object(
        update_schemes, "asynchronous_kernel", fake_kernel
    ):
        mask = update_schemes.asynchronous(0, 3, 4, None, threads_per_block=tpb)
        pbn = update_schemes.asynchronous_PBN(0, 3, 4, None, threads_per_block=tpb)

    assert mask.shape == (3, 4)
    assert pbn.shape == (3, 4)
    assert fake_kernel.call_count == 2
    for call in fake_kernel.call_args_list:
        grid, block = call.args[0], call.args[1]
        assert grid == (2, 2)
        assert block == tpb
