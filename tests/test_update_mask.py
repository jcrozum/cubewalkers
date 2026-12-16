import cupy as cp
import pytest

import cubewalkers as cw

pytestmark = pytest.mark.gpu

n = 10000
w = 1000


def test_update_asynchronous():
    asynch = cw.update_schemes.asynchronous(0, n, w, None)
    updates_per_walker = cp.sum(asynch, axis=0)
    for update in updates_per_walker:
        assert update == 1, "One node should be updated for each walker"


def test_update_asynchronous_PBN():
    asynch = cw.update_schemes.asynchronous_PBN(0, n, w, None)
    updates_per_walker = cp.sum(cp.ceil(asynch), axis=0)
    for update in updates_per_walker:
        assert update == 1, "One node should be updated for each walker"


def test_update_synchronous():
    synch = cw.update_schemes.synchronous(0, n, w, None)
    min = cp.min(synch, axis=0)
    for i in range(w):
        assert min[i] == 1, "All nodes must be updated for each walker"


def test_update_synchronous_PBN():
    synch_pbn = cw.update_schemes.synchronous_PBN(0, n, w, None)
    max = cp.max(synch_pbn, axis=0)
    min = cp.min(synch_pbn, axis=0)
    for i in range(w):
        assert (
            max[i] != min[i]
        ), "All nodes must use the different value for each walker"
        assert min[i] != 0, "All nodes must be updated for each walker"


def test_update_synchronous_PBN_dependent():
    synch_pbn_dep = cw.update_schemes.synchronous_PBN_dependent(0, n, w, None)
    max = cp.max(synch_pbn_dep, axis=0)
    min = cp.min(synch_pbn_dep, axis=0)
    for i in range(w):
        assert max[i] == min[i], "All nodes must use the same value for each walker"


def test_update_asynchronous_with_custom_threads():
    asynch = cw.update_schemes.asynchronous_PBN(
        0, n, w, None, threads_per_block=(16, 16)
    )
    updates_per_walker = cp.sum(cp.ceil(asynch), axis=0)
    assert cp.all(updates_per_walker == 1)


def test_update_asynchronous_set():
    mask = cw.update_schemes.asynchronous_set(0, n, w, None, set_update_prob=1.0)
    assert mask.shape == (n, w)
    assert cp.all(mask == 1)


def test_update_asynchronous_set_PBN():
    mask = cw.update_schemes.asynchronous_set_PBN(0, n, w, None, set_update_prob=1.0)
    assert mask.shape == (n, w)
    # With prob=1, every node updates; PBN values are in (0, 1]
    assert cp.all(mask > 0)
    assert cp.all(mask <= 1)


def test_update_asynchronous_set_PBN_dependent():
    mask = cw.update_schemes.asynchronous_set_PBN_dependent(
        0, n, w, None, set_update_prob=1.0
    )
    assert mask.shape == (n, w)
    # Dependent: all nodes in a walker share the same PBN factor
    assert cp.all(cp.max(mask, axis=0) == cp.min(mask, axis=0))
    assert cp.all(mask > 0)
