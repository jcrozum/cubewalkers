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
        "A", n_time_steps=2, n_walkers=32, T_sample=0
    )
    assert 0.0 <= float(coherence) <= 1.0

    distance = lut_model.source_final_hamming_distance(
        "B", n_time_steps=2, n_walkers=32, T_sample=99
    )
    assert float(distance) >= 0.0

    derrida = lut_model.derrida_coefficient(n_walkers=64)
    assert float(derrida) >= 0.0
