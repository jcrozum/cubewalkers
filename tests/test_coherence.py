import pytest

import cubewalkers as cw
from cubewalkers.update_schemes import asynchronous, synchronous

pytestmark = pytest.mark.gpu

rules_zero = """

    A*=B
    B*=A"""

rules_one = """
    A*=!B
    B*=A"""

rules_half = """
    A*=A&B
    B*=A&B"""

rules_fuzzy = """
    A*=B
    B*=C
    C*=A"""


def test_source_quasicoherence_zero():
    mymodel = cw.Model(
        rules_zero,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_zero",
    )
    c = mymodel.source_quasicoherence("A", T_sample=100)
    assert c == 0.0


def test_quasicoherence_zero():
    mymodel = cw.Model(
        rules_zero,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_zero",
    )
    c = mymodel.quasicoherence(T_sample=100)
    assert c == 0.0


def test_source_quasicoherence_one():
    mymodel = cw.Model(
        rules_one,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_one",
    )
    c = mymodel.source_quasicoherence("A", T_sample=100)
    assert c == 1.0


def test_quasicoherence_one():
    mymodel = cw.Model(
        rules_one,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_one",
    )
    c = mymodel.quasicoherence(T_sample=100)
    assert c == 1.0


def test_source_quasicoherence_half_sync():
    mymodel = cw.Model(
        rules_half,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_half_sync",
        seed=42,
    )
    c = mymodel.source_quasicoherence("A", T_sample=100, maskfunction=synchronous)
    assert 0.55 > c > 0.45  # true value is 0.5 in synchronous


def test_source_quasicoherence_half_async():
    mymodel = cw.Model(
        rules_half,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="source_quasicoherence_half_async",
        seed=42,
    )
    c = mymodel.source_quasicoherence("A", T_sample=100, maskfunction=asynchronous)
    assert 0.55 > c > 0.45  # true value is 0.5 in asynchronous


def test_not_fuzzy_quasicoherence_sync():
    mymodel = cw.Model(
        rules_fuzzy,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="quasicoherence_not_fuzzy_sync",
        seed=42,
    )
    c = mymodel.quasicoherence(T_sample=100, maskfunction=synchronous)
    assert 0.55 > c > 0.45  # true value is 0.5 in synchronous


def test_fuzzy_quasicoherence_sync():
    mymodel = cw.Model(
        rules_fuzzy,
        n_time_steps=1000,
        n_walkers=1000,
        model_name="quasicoherence_fuzzy_sync",
        seed=42,
    )
    c = mymodel.quasicoherence(
        T_sample=100, maskfunction=synchronous, fuzzy_coherence=True
    )
    assert 0.7 > c > 0.63  # true value is 2/3 in synchronous
