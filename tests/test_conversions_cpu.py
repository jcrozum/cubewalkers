from unittest.mock import MagicMock, patch

import pytest

from cubewalkers import conversions


def test_cpp2bnet_rewrites_operators():
    cpp_rules = "A* = B && !C || D\n# keep comment || &&\nE* = True"
    bnet = conversions.cpp2bnet(cpp_rules)
    assert "B & !C | D" in bnet
    assert "# keep comment || &&" in bnet
    assert "E* = True" in bnet


def test_clause_from_schema():
    clause = conversions._clause_from_schema("10#", [0, 1, 2], {0: "A", 1: "B", 2: "C"})
    assert clause == "A&!B"


def test_cana_prime_rules_int_and_str_keys():
    assert list(conversions._cana_prime_rules({1: ["11"], "1": ["1#"]}, 1)) == ["11"]
    assert list(conversions._cana_prime_rules({"1": ["1#"]}, 1)) == ["1#"]


def test_cana_prime_implicants_uses_deprecated_api():
    node = MagicMock(
        spec=["_check_compute_canalization_variables", "_prime_implicants"]
    )
    node._prime_implicants = {1: ["1"]}
    node._check_compute_canalization_variables = MagicMock()
    assert conversions._cana_prime_implicants(node) == {1: ["1"]}
    node._check_compute_canalization_variables.assert_called_once_with(
        prime_implicants=True
    )


def test_cana_prime_implicants_modern_fallback():
    node = MagicMock(spec=["function"])
    node.function.get_one_symbol_schemata.return_value = {1: ["12"]}
    assert conversions._cana_prime_implicants(node) == {1: ["12"]}


def test_clause_from_schema_treats_two_as_dont_care():
    # cana one-symbol schemata use "2" for don't-care
    assert conversions._clause_from_schema("12", [0, 1], {0: "A", 1: "B"}) == "A"
    assert conversions._clause_from_schema("21", [0, 1], {0: "A", 1: "B"}) == "B"


def test_cana_output_is_one_accepts_int_and_str():
    assert conversions._cana_output_is_one(1)
    assert conversions._cana_output_is_one("1")
    assert conversions._cana_output_is_one(True)
    assert not conversions._cana_output_is_one(0)
    assert not conversions._cana_output_is_one("0")


def test_node_rule_from_cana_with_fake_nodes():
    constant = MagicMock()
    constant.inputs = []
    constant.id = 0
    constant.constant = True
    constant.state = 0
    assert conversions.node_rule_from_cana(constant, {0: "X"}) == "X* = 0"

    high_bias = MagicMock()
    high_bias.inputs = [0, 1]
    high_bias.id = 0
    high_bias.constant = False
    high_bias.bias.return_value = 0.75
    with patch.object(conversions, "_cana_prime_implicants", return_value={0: ["00"]}):
        rule = conversions.node_rule_from_cana(high_bias, {0: "A", 1: "B"})
        default_named = conversions.node_rule_from_cana(high_bias)
    assert rule == "A* = !(!A&!B)"
    assert default_named.startswith("x0* = !(")

    low_bias = MagicMock()
    low_bias.inputs = [0]
    low_bias.id = 0
    low_bias.constant = False
    low_bias.bias.return_value = 0.25
    with patch.object(conversions, "_cana_prime_implicants", return_value={1: ["1"]}):
        low_rule = conversions.node_rule_from_cana(low_bias, {0: "A"})
    assert low_rule == "A* = A"


def test_network_rules_from_cana_with_fake_network():
    node = MagicMock()
    node.inputs = [0]
    node.id = 0
    node.constant = True
    node.state = 1
    BN = MagicMock()
    BN.name2int = {"3A": 0}
    BN.nodes = [node]
    assert conversions.network_rules_from_cana(BN) == "number_3A* = 1"


def test_node_rule_from_cana_high_bias_and_default_names():
    import warnings

    pytest.importorskip("cana")
    from cana.boolean_node import BooleanNode

    high_bias = BooleanNode(id=0, name="A", k=2, inputs=[0, 1], outputs=[0, 1, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        rule = conversions.node_rule_from_cana(high_bias, {0: "A", 1: "B"})
        default_named = conversions.node_rule_from_cana(high_bias)

    assert rule.startswith("A* = !(")
    assert default_named.startswith("x0* = !(")

    constant = BooleanNode(id=0, name="X", k=0, inputs=[], outputs=[0])
    assert conversions.node_rule_from_cana(constant, {0: "X"}) == "X* = 0"


@pytest.mark.mock
def test_cana2cupyLUT_pads_and_converts():
    node0 = MagicMock()
    node0.outputs = ["0", "1"]
    node0.inputs = [0]
    node1 = MagicMock()
    node1.outputs = ["1"]
    node1.inputs = [0, 1]
    net = MagicMock()
    net.nodes = [node0, node1]

    captured = {}

    def fake_array(data, dtype=None):
        captured.setdefault("calls", []).append((data, dtype))
        return ("array", data, dtype)

    with patch.object(conversions.cp, "array", side_effect=fake_array):
        out_columns, in_columns = conversions.cana2cupyLUT(net)

    assert out_columns[1] == [
        [False, True],
        [True, False],
    ]
    assert in_columns[1] == [
        [0, -1],
        [0, 1],
    ]
