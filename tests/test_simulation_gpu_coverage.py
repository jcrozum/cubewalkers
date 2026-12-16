import cupy as cp
import pytest

import cubewalkers as cw
from cubewalkers import simulation

pytestmark = pytest.mark.gpu


@pytest.fixture
def lut_model():
    """Simple LUT model: A*=0, B*=A."""
    lookup_tables = cp.array(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=cp.bool_,
    )
    node_regulators = [[], [0]]
    return cw.Model(
        lookup_tables=lookup_tables,
        node_regulators=node_regulators,
        lookup_table_varnames=["A", "B"],
        n_time_steps=3,
        n_walkers=32,
        model_name="lut_coverage",
    )


def test_simulate_ensemble_random_initial_states_and_averages():
    model = cw.Model("A*=A\nB*=A", n_time_steps=4, n_walkers=16, model_name="avg_cov")
    trajectories = simulation.simulate_ensemble(
        model.kernel,
        model.n_variables,
        T=4,
        W=16,
        initial_states=None,
        averages_only=True,
        T_window=0,  # invalid -> clamped to T+1
        maskfunction=cw.update_schemes.synchronous,
    )
    assert trajectories.shape == (5, 2)
    assert trajectories.dtype == cp.float_


def test_lut_paths_for_perturbation_impact_and_derrida(lut_model):
    impact = lut_model.dynamical_impact("A", n_time_steps=2, n_walkers=32)
    assert impact.shape == (3, 2)

    coherence = lut_model.source_quasicoherence(
        ["A", "B"], n_time_steps=2, n_walkers=32, T_sample=0
    )
    assert 0.0 <= float(coherence) <= 1.0

    distance = lut_model.source_final_hamming_distance(
        ["A", "B"], n_time_steps=2, n_walkers=32, T_sample=99
    )
    assert float(distance) >= 0.0

    # Use model-stored n_walkers (None override path)
    derrida = lut_model.derrida_coefficient()
    assert float(derrida) >= 0.0


def test_model_rules_override_lut_and_tabular_requires_both():
    with pytest.warns(UserWarning, match="Lookup table data"):
        model = cw.Model(
            "A*=0\nB*=A",
            lookup_tables=cp.zeros((2, 4), dtype=cp.bool_),
            node_regulators=[[], [0]],
            n_walkers=4,
            model_name="rules_override_lut",
        )
    assert model.mode == "algebraic"

    with pytest.raises(TypeError, match="Must specify node_regulators"):
        cw.Model(
            lookup_tables=cp.zeros((1, 2), dtype=cp.bool_),
            model_name="missing_regulators",
        )
