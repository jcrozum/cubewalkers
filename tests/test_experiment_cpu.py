import pytest

from cubewalkers.experiment import Experiment


def test_experiment_forced_override_and_inf():
    exp = Experiment("""
        # comment
        A,3,5,1
        A,9,inf,!A

        B*,1,2,0
        """)
    assert "A" in exp.overrides
    assert "t__reserved" in exp.overrides["A"]
    assert "false" in exp.force_update_time_strings["B"]
    assert (
        "(t__reserved >= 3 && t__reserved <= 5)" in exp.force_update_time_strings["A"]
    )

    new_rule = exp.new_rule("A, A && B")
    assert new_rule.startswith("A,")
    assert "A && B" in new_rule
    assert "t__reserved" in new_rule

    clamp = exp.time_clamp_string(["A", "B", "C"])
    assert "n__reserved==0" in clamp
    assert "n__reserved==1" in clamp
    assert "n__reserved==2" not in clamp


def test_experiment_edgetic_control():
    # Non-overlapping windows (overlapping edgetic controls raise ValueError)
    exp = Experiment("""
        Parent-->Child,0,1,1
        Parent-->Child,2,4,0
        """)
    assert "Child" in exp.edge_subs
    assert len(exp.edge_subs["Child"]) == 2
    assert exp.edge_subs["Child"][0][0] == "Parent"

    new_rule = exp.new_rule("Child, Parent & Other")
    assert new_rule.startswith("Child,")
    assert "t__reserved" in new_rule
    assert "Other" in new_rule
    assert "(1)" in new_rule or "(0)" in new_rule


def test_experiment_rejects_overlapping_node_controls():
    with pytest.raises(ValueError, match="overlapping experimental controls"):
        Experiment("A,0,inf,0\nA,0,inf,1\n")


def test_experiment_rejects_partial_overlap_node_controls():
    with pytest.raises(ValueError, match="overlapping experimental controls"):
        Experiment("A,0,5,1\nA,5,10,0\n")


def test_experiment_rejects_overlapping_edgetic_controls():
    with pytest.raises(ValueError, match="overlapping experimental controls"):
        Experiment("Parent-->Child,0,inf,1\nParent-->Child,2,4,0\n")


def test_experiment_allows_adjacent_nonoverlapping_windows():
    exp = Experiment("A,0,4,0\nA,5,inf,1\n")
    assert "A" in exp.overrides
