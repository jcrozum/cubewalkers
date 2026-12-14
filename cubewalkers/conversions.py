"""This module contains utilities for converting between Boolean network formats."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import cupy as cp  # type: ignore

from cubewalkers import parser

if TYPE_CHECKING:
    from cana.boolean_network import BooleanNetwork  # type: ignore
    from cana.boolean_node import BooleanNode  # type: ignore


def cana2cupyLUT(
    net: BooleanNetwork,
) -> tuple[cp.NDArray, cp.NDArray]:
    """
    Extract lookup tables and input lists from a CANA network into a CuPy-compatible form.

    For more information about CANA, see: https://github.com/rionbr/CANA.

    Parameters
    ----------
    net : cana.BooleanNetwork
        CANA network to import.

    Returns
    -------
    tuple[NDArray, NDArray]
        Returns a merged lookup table that contains the output column of each rule's
        lookup table (padded by False values). Also returns and inputs table, which
        contains the inputs for each node (padded by -1).
    """
    network_nodes: list[BooleanNode] = net.nodes  # type: ignore
    outs = [list(u.outputs) for u in network_nodes]
    outmax = len(max(outs, key=lambda x: len(x)))
    outs_bool = [
        [_cana_output_is_one(x) for x in out] + [False] * (outmax - len(out))
        for out in outs
    ]  # convert to bool and pad for cupy

    inps = [u.inputs for u in network_nodes]
    inpmax = len(max(inps, key=lambda x: len(x)))
    inps_pad = [inp + [-1] * (inpmax - len(inp)) for inp in inps]  # pad for cupy

    out_columns: cp.NDArray = cp.array(outs_bool, dtype=cp.bool_)  # type: ignore
    in_columns: cp.NDArray = cp.array(inps_pad, dtype=cp.int32)  # type: ignore
    return out_columns, in_columns


def _cana_output_is_one(value: object) -> bool:
    """True for cana LUT entries encoded as 1 / \"1\" / True."""
    return value in (1, "1", True)


def _cana_prime_implicants(node: BooleanNode) -> dict:
    """Return prime implicants using cana 1.0.0's deprecated node API.

    Newer cana versions expose ``node.function.get_one_symbol_schemata()`` and
    deprecate ``_check_compute_canalization_variables`` / ``_prime_implicants``.
    Cubewalkers targets the 1.0.0-compatible path first so PyPI cana keeps
    working; the modern API is only a fallback.
    """
    check = getattr(node, "_check_compute_canalization_variables", None)
    if callable(check):
        check(prime_implicants=True)  # type: ignore
        return node._prime_implicants  # type: ignore
    return node.function.get_one_symbol_schemata()  # type: ignore


def _cana_prime_rules(primes: dict, polarity: int) -> Iterable[str]:
    """Look up prime implicants by polarity (int or str keys)."""
    if polarity in primes:
        return primes[polarity]
    return primes[str(polarity)]


def _clause_from_schema(
    schema: str, inputs: list[int], int2name: dict[int, str]
) -> str:
    """Convert one prime-implicant schema into an algebraic AND-clause.

    Cana one-symbol schemata use ``0`` / ``1`` / ``2``, where ``2`` is
    don't-care (sometimes shown as ``#``).
    """
    terms = []
    for k, out in enumerate(schema):
        if out == "1":
            terms.append(int2name[inputs[k]])
        elif out == "0":
            terms.append("!{name}".format(name=int2name[inputs[k]]))
    return "&".join(terms)


def node_rule_from_cana(
    node: BooleanNode, int2name: dict[int, str] | None = None
) -> str:
    """
    Transforms the prime implicants LUT of a Boolean Node from CANA to algebraic format.

    For more information about CANA, see: https://github.com/rionbr/CANA.

    Parameters
    ----------
    node : BooleanNode
        CANA Boolean node.
    int2name : dict[int, str], optional
        Dictionary with the node ids as keys and node name as values, by default None

    Returns
    -------
    str
        Node rule in algebraic format.
    """
    if int2name is None:
        int2name = {i: "x{}".format(i) for i in node.inputs}

    if node.constant:
        return f"{int2name[node.id]}* = {node.state}"  # type: ignore

    primes = _cana_prime_implicants(node)
    low_bias = node.bias() <= 0.5
    polarity = 1 if low_bias else 0
    clauses = [
        _clause_from_schema(rule, node.inputs, int2name)
        for rule in _cana_prime_rules(primes, polarity)
    ]
    joined = "|".join(clauses)

    if low_bias:
        return "{name}* = {expr}".format(name=int2name[node.id], expr=joined)
    return "{name}* = !({expr})".format(name=int2name[node.id], expr=joined)


def network_rules_from_cana(BN: BooleanNetwork) -> str:
    """
    Transforms the prime implicants LUT of a Boolean Network from CANA to algebraic format.

    For more information about CANA, see: https://github.com/rionbr/CANA.

    Parameters
    ----------
    BN : BooleanNetwork
        CANA Boolean network. See: https://github.com/rionbr/CANA

    Returns
    -------
    str
        Network rules in algebraic format.
    """

    alg_rule = ""
    name2int: dict[str, int] = BN.name2int  # type: ignore
    int2name = {v: parser.name_adjustment(k) for k, v in name2int.items()}
    nodes: list[BooleanNode] = BN.nodes  # type: ignore
    for node in nodes:
        alg_rule += node_rule_from_cana(node=node, int2name=int2name)
        alg_rule += "\n"

    return alg_rule[:-1]


def cpp2bnet(cpp_rules: str) -> str:
    """
    Converts the rules in C++ format to bnet format.

    Parameters
    ----------
    cpp_rules : str
        rules in the C++ form.

    Returns
    -------
    str
        rules in the bnet form.
    """
    bnet_rules = ""
    for line in cpp_rules.split("\n"):
        if not line.startswith("#"):
            line = line.replace("&&", "&")
            line = line.replace("||", "|")
        bnet_rules += line
        bnet_rules += "\n"
    return bnet_rules
