from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import cubewalkers as cw
from cubewalkers import simulation
from cubewalkers.experiment import Experiment

pytestmark = pytest.mark.mock


@pytest.fixture(autouse=True)
def _skip_gpu_walker_init():
    real_initialize = cw.Model.initialize_walkers
    with patch.object(cw.Model, "initialize_walkers"):
        yield real_initialize


def _model(**kwargs):
    defaults = dict(
        rules="A* = A\nB* = A or B",
        n_time_steps=3,
        n_walkers=2,
        model_name="cpu_model",
    )
    defaults.update(kwargs)
    model = cw.Model(**defaults)
    model.initial_states = np.zeros((model.n_variables, model.n_walkers), dtype=bool)
    return model


def test_model_algebraic_init_and_auto_name():
    model = cw.Model("A* = A\nB* = A or B", n_time_steps=3, n_walkers=2)
    assert model.mode == "algebraic"
    assert model.varnames == ["A", "B"]
    assert model.n_variables == 2
    assert model.vardict == {"A": 0, "B": 1}
    assert len(model.name) == cw.Model._automatic_model_name_length
    assert "A__reserved_input" in model.code


def test_model_warns_when_rules_and_lut_both_provided():
    with pytest.warns(UserWarning, match="Lookup table data"):
        model = cw.Model(
            "A* = 0",
            lookup_tables=[[0]],
            node_regulators=[[]],
            model_name="rules_win",
        )
    assert model.mode == "algebraic"
    assert model.name == "rules_win"


def test_model_tabular_init_with_and_without_varnames():
    node_regulators = [[], [0]]
    lookup_tables = [[0, 0], [0, 1]]

    with pytest.raises(TypeError, match="Must specify node_regulators"):
        cw.Model(lookup_tables=lookup_tables, model_name="bad_tabular")

    model = cw.Model(
        lookup_tables=lookup_tables,
        node_regulators=node_regulators,
        model_name="tabular_default_names",
    )
    assert model.mode == "tabular"
    assert model.varnames == ["x0", "x1"]
    assert "A__reserved_LUT" in model.code

    named = cw.Model(
        lookup_tables=lookup_tables,
        node_regulators=node_regulators,
        lookup_table_varnames=["Alpha", "Beta"],
        model_name="tabular_named",
    )
    assert named.varnames == ["Alpha", "Beta"]
    assert named.vardict["Beta"] == 1


def test_model_with_experiment_embeds_controls():
    exp = Experiment("A,0,inf,1")
    model = cw.Model(
        "A* = A\nB* = A",
        experiment=exp,
        model_name="with_experiment",
    )
    assert "t__reserved" in model.code


def test_initialize_walkers_delegates_to_initial_conditions(_skip_gpu_walker_init):
    model = _model()
    fake_states = np.ones((2, 2), dtype=bool)
    with patch.object(
        cw.model.initial_conditions,
        "initial_walker_states",
        return_value=fake_states,
    ) as mocked:
        _skip_gpu_walker_init(model)
    mocked.assert_called_once()
    assert model.initial_states is fake_states


def test_simulate_ensemble_and_reinit_when_walker_count_changes():
    model = _model()
    model.n_walkers = 5
    trajectories = np.zeros((4, 2, 5), dtype=bool)

    with patch.object(model, "initialize_walkers") as reinit, patch.object(
        simulation, "simulate_ensemble", return_value=trajectories
    ) as mocked:
        model.simulate_ensemble(averages_only=True)

    reinit.assert_called_once()
    mocked.assert_called_once()
    assert model.averages_only is True
    assert model.trajectories is trajectories


def test_trajectory_variance_uses_defaults_and_variance_formula():
    model = _model()
    avgs = np.array([0.25, 0.5])

    with patch.object(
        cw.model.cp, "array", side_effect=lambda x: np.array(x)
    ), patch.object(cw.model.cp, "bool_", bool), patch.object(
        simulation, "simulate_ensemble", return_value=avgs
    ):
        variance = model.trajectory_variance([True, False])

    assert np.allclose(variance, avgs * (1 - avgs))


def test_dynamical_impact_accepts_str_and_list_sources():
    model = _model()
    with patch.object(simulation, "dynamical_impact", return_value="impact") as mocked:
        assert model.dynamical_impact("A") == "impact"
        assert (
            model.dynamical_impact(["A", "B"], n_time_steps=1, n_walkers=1) == "impact"
        )
    assert mocked.call_args_list[0].args[1] == 0
    assert mocked.call_args_list[1].args[1] == [0, 1]


def test_source_quasicoherence_and_final_hamming_distance():
    model = _model()
    trajU = object()
    trajP = object()
    diff = object()

    with patch.object(
        simulation, "simulate_perturbation", return_value=(trajU, trajP, diff)
    ), patch.object(
        simulation, "source_quasicoherence", return_value=0.75
    ) as qc, patch.object(
        simulation, "source_final_hamming_distance", return_value=1.25
    ) as hd:
        assert model.source_quasicoherence("A") == 0.75
        assert (
            model.source_quasicoherence(["A", "B"], n_time_steps=2, n_walkers=2) == 0.75
        )
        assert model.source_final_hamming_distance("B") == 1.25
        assert (
            model.source_final_hamming_distance(["A"], n_time_steps=2, n_walkers=2)
            == 1.25
        )

    assert qc.call_count == 2
    assert hd.call_count == 2


def test_aggregate_quasicoherence_and_hamming_and_derrida():
    model = _model()

    with patch.object(
        simulation,
        "simulate_perturbation",
        return_value=(MagicMock(), MagicMock(), MagicMock()),
    ), patch.object(
        simulation, "source_quasicoherence", return_value=1.0
    ), patch.object(
        simulation, "source_final_hamming_distance", return_value=2.0
    ), patch.object(
        simulation, "derrida_coefficient", return_value=0.5
    ) as derrida:
        assert model.quasicoherence() == 1.0
        assert model.final_hamming_distance() == 2.0
        assert model.derrida_coefficient() == 0.5
        assert model.derrida_coefficient(n_walkers=4) == 0.5

    assert derrida.call_count == 2
