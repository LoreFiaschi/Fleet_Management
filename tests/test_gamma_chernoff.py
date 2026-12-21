"""Tests of the Chernoff bound of the exact Gamma validator (spec, "Exact validator").

The Chernoff bound of a weighted Gamma sum is a valid upper bound of the tail. The exact
validator uses it when the Moschopoulos series exceeds its term limit or its time limit.
No test here calls Gurobi.
"""

import json
import math

import numpy as np
import pytest
from scipy.stats import gamma as gamma_law

from fleet_management.config import load_config
from fleet_management.degradation_model.gamma_utils.gamma_tail_bound import (
    chernoff_tail_bound,
    moschopoulos_tail_probability,
)
from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
    validate_gamma_tail_bound_schedule,
)
from fleet_management.solver import RESULT_KEYS


def _terms(n, ratio=1.0 / 0.7, shape=6.0, rate=20.0):
    return [shape] * n, [rate * ratio ** j for j in range(n)]


@pytest.mark.parametrize("n, threshold", [(2, 0.8), (4, 2.0), (8, 2.0), (11, 2.5), (13, 1.5)])
def test_chernoff_is_at_least_the_series(n, threshold):
    shapes, rates = _terms(n)
    exact = moschopoulos_tail_probability(shapes, rates, threshold)
    bound = chernoff_tail_bound(shapes, rates, threshold)
    assert exact.upper_bound <= bound <= 1.0


def test_chernoff_is_at_least_the_exact_value_for_random_cases():
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(2, 7))
        shapes = rng.uniform(0.5, 8.0, n)
        rates = rng.uniform(5.0, 60.0, n)
        threshold = float(np.sum(shapes / rates)) * rng.uniform(0.8, 3.0)
        exact = moschopoulos_tail_probability(shapes, rates, threshold)
        assert exact.upper_bound <= chernoff_tail_bound(shapes, rates, threshold) + 1e-15


def test_chernoff_one_term_and_edge_cases():
    # one Gamma: the bound is above the Gamma tail
    assert chernoff_tail_bound([6.0], [20.0], 1.0) >= gamma_law.sf(1.0, 6.0, scale=1 / 20.0)
    # the threshold is at most the mean: the bound is 1
    assert chernoff_tail_bound([6.0], [20.0], 0.3) == 1.0
    assert chernoff_tail_bound([6.0, 2.0], [20.0, 10.0], 0.5) == 1.0
    with pytest.raises(ValueError):
        chernoff_tail_bound([6.0], [20.0], -1.0)


def test_series_time_limit_raises():
    shapes, rates = _terms(13)
    with pytest.raises(RuntimeError, match="did not reach"):
        moschopoulos_tail_probability(shapes, rates, 1.5, time_limit=0.0)


# ---------------------------------------------------------------------------
# The validator: a vehicle repaired many times
# ---------------------------------------------------------------------------
def _many_repairs(repairs):
    """Vehicle 0 serves on odd days and is repaired on even days; vehicle 1 serves the others."""
    days = 2 * repairs
    data = {"F": 2, "M": 1, "H": [2, days - 2], "model": "gamma", "repair_model": "ardinf",
            "tau": 1.0, "epsilon": 0.1, "rho": 0.3, "mu_0": 0.0, "replacement_mu": 0.1,
            "mu": [[[0.3]], [[0.3]]], "gamma_beta": 20.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    cfg = load_config(data)
    x = np.zeros((2, 2, days))
    m = np.zeros((2, 1, days))
    for k in range(days):
        if k % 2 == 0:
            x[0, 1, k], x[1, 0, k] = 1.0, 1.0
        else:
            x[1, 1, k], x[0, 0, k] = 1.0, 1.0
            m[0, 0, k] = 1.0
    result = dict.fromkeys(RESULT_KEYS)
    result.update(status="optimal", F=2, M=1, L=1, H1=2, H2=days - 2, T=days, H=[2, days - 2],
                  model=[["gamma"], ["gamma"]], x=x, m=m, r=np.zeros((2, 1, days)),
                  mu=np.full((2, 1, days), 5.0), g_mu=np.full((2, 1, days), np.nan),
                  z=np.zeros((2, 1, days)))
    return cfg, result


def test_validator_returns_a_value_with_many_repairs():
    cfg, result = _many_repairs(14)
    report = validate_gamma_tail_bound_schedule(cfg, result, max_series_terms=300,
                                                include_steps=True)
    assert report["repairs"] == 14
    assert report["chernoff_evaluations"] > 0
    methods = {step["tail_method"] for step in report["steps"]}
    assert "chernoff" in methods
    for step in report["steps"]:
        assert 0.0 <= step["exact_tail_upper_bound"] <= 1.0
    json.dumps(report, allow_nan=False)
    with pytest.raises(RuntimeError, match="did not reach"):
        validate_gamma_tail_bound_schedule(cfg, result, max_series_terms=300,
                                           chernoff_fallback=False)


def test_validator_chernoff_values_dominate_the_series():
    cfg, result = _many_repairs(8)
    exact = validate_gamma_tail_bound_schedule(cfg, result, include_steps=True)
    assert exact["chernoff_evaluations"] == 0
    fallback = validate_gamma_tail_bound_schedule(cfg, result, max_series_terms=2,
                                                  include_steps=True)
    assert fallback["chernoff_evaluations"] > 0
    for a, b in zip(exact["steps"], fallback["steps"]):
        assert b["exact_tail_upper_bound"] >= a["exact_tail_upper_bound"] - 1e-15
        if b["tail_method"] == "series":
            assert math.isclose(a["exact_tail_upper_bound"], b["exact_tail_upper_bound"])
