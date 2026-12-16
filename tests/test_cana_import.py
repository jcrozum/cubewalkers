import warnings

import pytest

# Cubewalkers import
from cubewalkers import conversions

# Feed-Forward motif with NOT+AND
logic = {
    0: {"name": "3A", "in": [], "out": [0]},
    1: {"name": "B+", "in": [0], "out": [1, 0]},
    2: {"name": "(C)", "in": [0, 1], "out": [0, 0, 0, 1]},
}

cw_rules = "number_3A* = 0\nB_plus_* = !number_3A\n_C_* = number_3A&B_plus_"


def test_cana_import():
    pytest.importorskip("cana")
    # cana 1.0.0-compatible construction (from_dict is deprecated in newer cana)
    from cana.boolean_network import BooleanNetwork

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        BN = BooleanNetwork.from_dict(logic)
        cana_rules = conversions.network_rules_from_cana(BN)

    assert cana_rules == cw_rules
