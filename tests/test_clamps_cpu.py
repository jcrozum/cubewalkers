import math

import pytest

from cubewalkers import clamps
from cubewalkers.experiment import Experiment


def test_merge_permanent_and_timed_no_overlap():
    merged = clamps.merge_clamps(
        {"A": 1},
        [("B", 0, 5, 0)],
    )
    assert merged[0][:1] == ("A",)
    assert merged[0][3] == 1
    assert merged[0][2] == math.inf
    assert merged[1][0] == "B"


def test_reject_overlapping_intervals():
    with pytest.raises(ValueError, match="overlapping"):
        clamps.merge_clamps(
            {"A": 1},
            [("A", 0, 3, 0)],
        )


def test_reject_overlapping_timed_only():
    with pytest.raises(ValueError, match="overlapping"):
        clamps.normalize_clamp_intervals(
            [("A", 0, 5, 1), ("A", 5, 10, 0)]
        )


def test_resolve_unknown_node():
    with pytest.raises(KeyError, match="missing"):
        clamps.resolve_intervals(
            [("missing", 0, math.inf, 1)],
            {"A": 0},
        )


def test_parse_simple_experiment_string():
    intervals = clamps.parse_simple_experiment_string(
        "A,0,inf,1\nB,3,5,0\n"
    )
    assert intervals[0] == ("A", 0.0, math.inf, 1)
    assert intervals[1] == ("B", 3.0, 5.0, 0)


def test_parse_rejects_edgetic_and_unforced():
    with pytest.raises(ValueError, match="edgetic"):
        clamps.parse_simple_experiment_string("P-->A,0,inf,1")
    with pytest.raises(ValueError, match="unforced"):
        clamps.parse_simple_experiment_string("A*,0,inf,1")
    with pytest.raises(ValueError, match="non-constant"):
        clamps.parse_simple_experiment_string("A,0,inf,!A")


def test_intervals_from_simple_experiment_permanent():
    exp = Experiment("A,0,inf,1\nB,2,4,0")
    intervals = clamps.intervals_from_simple_experiment(exp)
    by_node = {n: (t0, t1, v) for n, t0, t1, v in intervals}
    assert by_node["A"][0] == 0.0
    assert by_node["A"][1] == math.inf
    assert by_node["A"][2] == 1
    assert by_node["B"] == (2.0, 4.0, 0)


def test_intervals_from_simple_experiment_rejects_expression():
    exp = Experiment("A,0,inf,!A")
    with pytest.raises(ValueError, match="non-constant"):
        clamps.intervals_from_simple_experiment(exp)


def test_fill_clamp_arrays_at_t():
    import numpy as np

    active = np.zeros(3, dtype=np.bool_)
    value = np.zeros(3, dtype=np.bool_)
    intervals = [(1, 2.0, 4.0, 1), (0, 0.0, math.inf, 0)]
    clamps.fill_clamp_arrays_at_t(3, intervals, 3, active=active, value=value)
    assert active.tolist() == [True, True, False]
    assert value.tolist() == [False, True, False]
    clamps.fill_clamp_arrays_at_t(3, intervals, 5, active=active, value=value)
    assert active.tolist() == [True, False, False]
