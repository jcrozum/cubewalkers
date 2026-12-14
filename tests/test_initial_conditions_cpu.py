from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cubewalkers import initial_conditions

pytestmark = pytest.mark.mock


class _Comparable:
    def __le__(self, other):
        result = MagicMock()
        result.get.return_value = True
        return result


def test_initial_walker_states_applies_biases():
    fake_cp = MagicMock()
    fake_cp.bool_ = lambda x: bool(x)
    fake_cp.random.choice.return_value = np.zeros((2, 3), dtype=bool)
    fake_cp.random.random.return_value = _Comparable()

    with patch.object(initial_conditions, "cp", fake_cp):
        states = initial_conditions.initial_walker_states(
            """
            # comment
            A,1.0

            B,0.0
            """,
            {"A": 0, "B": 1},
            n_walkers=3,
        )

    assert states.shape == (2, 3)
    assert fake_cp.random.choice.called
    # Bias loop should force True for every walker/node listed
    assert np.all(states)
