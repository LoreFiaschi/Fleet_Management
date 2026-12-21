"""Tests of the Monte Carlo replay validator of every model (``validation/replay_mc.py``).

One vehicle serves the mission on day 0 and then stays in the depot, so the damage of a cell is
one draw of the law of its model, and the failure rate of the worst day (day 0) is compared with
the exact tail probability of that law. No test here calls Gurobi.
"""

import math

import numpy as np
import pytest
from scipy.stats import gamma as gamma_law
from scipy.stats import invgauss, norm

from fleet_management.config import load_config
from fleet_management.degradation_model.gamma_utils.gamma_stochastic_validator import (
    validate_gamma_stochastic_schedule,
)
from fleet_management.solver import RESULT_KEYS
from fleet_management.validation.replay_mc import validate_replay_mc

_RUNS = {"repetitions": 40000, "batch_size": 15000}
_MISSION = [[[[0.3, 0.3]]], [[[0.0, 0.0]]]]


def _data(model, **changes):
    data = {"F": 2, "M": 1, "H": [2, 2], "model": model, "repair_model": "ardinf",
            "tau": 0.4, "epsilon": 0.4, "rho": 0.5, "mu_0": 0.0, "replacement_mu": 0.0,
            "mu": _MISSION, "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    data.update(changes)
    return data


def _result(cfg, repair_day=None):
    """Vehicle 0 serves on day 0, then is in the depot (with a repair on ``repair_day``)."""
    T = cfg.T
    x = np.zeros((2, 2, T))
    x[0, 1, 0] = 1.0
    x[0, 0, 1:] = 1.0
    x[1, 0, :] = 1.0
    m = np.zeros((2, 1, T))
    if repair_day is not None:
        m[0, 0, repair_day] = 1.0
    result = dict.fromkeys(RESULT_KEYS)
    result.update(status="optimal", F=2, M=1, L=1, H1=2, H2=2, T=T, model=[[str(cfg.model[0, 0])]] * 2,
                  x=x, m=m, r=np.zeros((2, 1, T)))
    return result


def _worst_rate(report, i=0):
    return report["cells"][i]["worst_step_failure_rate"]


def test_gaussian_matches_the_normal_tail():
    cfg = load_config(_data("gaussian", v=[[[[0.01, 0.01]]], [[[0.0, 0.0]]]], v_0=0.0,
                            reliability_impl="tangent"))
    report = validate_replay_mc(cfg, _result(cfg), **_RUNS)
    assert abs(_worst_rate(report) - norm.sf(1.0)) < 0.009
    assert report["cells"][0]["worst_time_step"] == 0
    assert report["cells"][0]["model"] == "gaussian"


def test_wiener_matches_the_normal_tail_and_keeps_the_noise_at_a_repair():
    cfg = load_config(_data("wiener", sigma=0.1, v_0=0.0, reliability_impl="tangent"))
    report = validate_replay_mc(cfg, _result(cfg), **_RUNS)
    assert abs(_worst_rate(report) - norm.sf(1.0)) < 0.009
    # no mission increment: the damage is the noise, N(0, sigma^2); a repair with rho = 1 sets the
    # mean to 0 and leaves the noise, so the tail on day 1 is that of the noise alone
    cfg = load_config(_data("wiener", sigma=0.1, v_0=0.0, rho=1.0, tau=0.1, mu=[[[[0.0, 0.0]]]] * 2,
                            reliability_impl="tangent"))
    result = _result(cfg, repair_day=1)
    result["x"][0, 1, 0] = 1.0
    report = validate_replay_mc(cfg, result, **_RUNS)
    cell = report["cells"][0]
    assert abs(cell["worst_step_failure_rate"] - norm.sf(1.0)) < 0.009


def test_inverse_gaussian_matches_the_ig_tail():
    cfg = load_config(_data("inverse_gaussian", eta=0.5, tau=0.3, mu=[[[[0.15, 0.15]]], [[[0.0, 0.0]]]]))
    report = validate_replay_mc(cfg, _result(cfg), **_RUNS)
    expected = invgauss.sf(0.3, 0.5, scale=0.3)          # IG(mean 0.15, shape 0.15 / 0.5)
    assert abs(_worst_rate(report) - expected) < 0.009


def test_rainflow_cantelli_uses_a_gamma_of_the_mean_and_variance():
    cfg = load_config(_data("rainflow", bound_method="cantelli", tau=0.4, epsilon=0.3,
                            v=[[[[0.01, 0.01]]], [[[0.0, 0.0]]]], v_0=0.0, replacement_v=0.0,
                            reliability_impl="tangent"))
    report = validate_replay_mc(cfg, _result(cfg), **_RUNS)
    expected = gamma_law.sf(0.4, 9.0, scale=1.0 / 30.0)  # mean 0.3, variance 0.01
    assert abs(_worst_rate(report) - expected) < 0.009


def test_gamma_cell_through_the_generic_validator_equals_the_gamma_function():
    cfg = load_config(_data("gamma", gamma_beta=20.0, tau=0.4))
    result = _result(cfg)
    general = validate_replay_mc(cfg, result, models=("gamma",), check_epsilon=False, **_RUNS)
    gamma_only = validate_gamma_stochastic_schedule(cfg, result, **_RUNS)
    assert general["cells"] == gamma_only["cells"]
    expected = gamma_law.sf(0.4, 6.0, scale=1.0 / 20.0)
    assert abs(_worst_rate(general) - expected) < 0.009


def test_epsilon_comparison():
    cfg = load_config(_data("gaussian", v=[[[[0.01, 0.01]]], [[[0.0, 0.0]]]], v_0=0.0,
                            epsilon=0.05, reliability_impl="tangent"))
    report = validate_replay_mc(cfg, _result(cfg), **_RUNS)            # true rate 0.159 > 0.05
    cell = report["cells"][0]
    assert not cell["epsilon_met"] and cell["epsilon_exceeded_with_confidence"]
    assert not report["valid"]
    loose = load_config(_data("gaussian", v=[[[[0.01, 0.01]]], [[[0.0, 0.0]]]], v_0=0.0,
                              epsilon=0.4, reliability_impl="tangent"))
    report = validate_replay_mc(loose, _result(loose), **_RUNS)
    assert report["cells"][0]["epsilon_met"] and report["valid"]
    assert report["cells"][0]["worst_step_lower_confidence_bound"] <= _worst_rate(report)


def test_refused_models():
    cfg = load_config(_data("rainflow", bound_method="markov", epsilon=0.3, reliability_impl="tangent"))
    with pytest.raises(ValueError, match="no cell"):
        validate_replay_mc(cfg, _result(cfg), repetitions=100)
    with pytest.raises(ValueError, match="markov"):
        validate_replay_mc(cfg, _result(cfg), repetitions=100, on_unsupported="raise")
    with pytest.raises(ValueError, match="on_unsupported"):
        validate_replay_mc(cfg, _result(cfg), repetitions=100, on_unsupported="x")


def test_same_seed_same_report():
    cfg = load_config(_data("gaussian", v=[[[[0.01, 0.01]]], [[[0.0, 0.0]]]], v_0=0.0,
                            reliability_impl="tangent"))
    a = validate_replay_mc(cfg, _result(cfg), repetitions=2000)
    b = validate_replay_mc(cfg, _result(cfg), repetitions=2000)
    a["timing"] = b["timing"] = None
    assert a == b and math.isfinite(a["cells"][0]["maximum_sampled_damage"])
