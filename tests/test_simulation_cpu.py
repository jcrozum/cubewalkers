from unittest.mock import patch

import numpy as np
import pytest

from cubewalkers import simulation

pytestmark = pytest.mark.mock


def test_source_quasicoherence_hard_and_fuzzy():
    trajU = np.array([[1.0, 0.0], [1.0, 1.0]])
    trajP = np.array([[1.0, 0.0], [0.0, 1.0]])
    with patch.object(simulation, "cp", np):
        hard = simulation.source_quasicoherence(trajU, trajP, T_sample=1)
        fuzzy = simulation.source_quasicoherence(
            trajU, trajP, T_sample=1, fuzzy_coherence=True
        )
    assert float(hard) == 0.5
    assert float(fuzzy) == 0.75


def test_source_final_hamming_distance():
    diff = np.array([[1.0, 0.0], [0.0, 1.0]])
    with patch.object(simulation, "cp", np):
        distance = simulation.source_final_hamming_distance(diff, T_sample=1)
    # mean over walkers of per-walker total Hamming distance
    assert float(distance) == 1.0
