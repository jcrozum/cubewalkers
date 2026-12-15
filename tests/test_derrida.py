import pytest

import cubewalkers as cw

pytestmark = pytest.mark.gpu

test_rules = """
            A* = 0
            B* = !A
            C* = A&B
            """

true_derrida_coef = 2 / 3  # calculated by hand


def test_derrida_estimate():
    test_derrida_model = cw.Model(
        test_rules,
        model_name="Derrida_test",
        seed=42,
    )
    estimated_derrida_coef = test_derrida_model.derrida_coefficient(n_walkers=10000)

    assert abs(estimated_derrida_coef - true_derrida_coef) / true_derrida_coef < 0.1
