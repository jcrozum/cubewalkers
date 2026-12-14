import cupy as cp
import pytest

from cubewalkers import conversions

pytestmark = pytest.mark.gpu


class _Node:
    def __init__(self, outputs, inputs):
        self.outputs = outputs
        self.inputs = inputs


class _Net:
    def __init__(self, nodes):
        self.nodes = nodes


def test_cana2cupyLUT_builds_cupy_arrays():
    net = _Net(
        [
            _Node(["0", "1"], [0]),
            _Node(["1"], [0, 1]),
        ]
    )
    out_columns, in_columns = conversions.cana2cupyLUT(net)

    assert isinstance(out_columns, cp.ndarray)
    assert isinstance(in_columns, cp.ndarray)
    assert out_columns.dtype == cp.bool_
    assert in_columns.dtype == cp.int32
    assert out_columns.shape == (2, 2)
    assert in_columns.shape == (2, 2)
    assert cp.all(out_columns == cp.array([[False, True], [True, False]]))
    assert cp.all(in_columns == cp.array([[0, -1], [0, 1]], dtype=cp.int32))


def test_cana2cupyLUT_from_cana_network():
    import warnings

    pytest.importorskip("cana")
    from cana.boolean_network import BooleanNetwork

    logic = {
        0: {"name": "A", "in": [], "out": [0]},
        1: {"name": "B", "in": [0], "out": [1, 0]},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        BN = BooleanNetwork.from_dict(logic)
        out_columns, in_columns = conversions.cana2cupyLUT(BN)

    assert isinstance(out_columns, cp.ndarray)
    assert isinstance(in_columns, cp.ndarray)
    assert out_columns.ndim == 2
    assert in_columns.shape[0] == 2
    assert cp.all(in_columns[1, 0] == 0)
    # outputs may be ints (cana 1.0+) or "0"/"1" strings; both must map correctly
    assert cp.all(out_columns[0, 0] == False)
    assert cp.all(out_columns[1, :2] == cp.array([True, False]))
