"""Tests of the polish of a solution (``validation/polish.py``, spec "Polish of a Solution").

The polish rounds the binaries, recomputes the continuous part from them (the reference trajectory,
the least start ``y`` of the repetitions, ``z`` and ``u``) and checks the rows with ``FeasibilityTol``.
None of the tests needs Gurobi.
"""

import copy
import warnings
from pathlib import Path

import numpy as np
import pytest

import reference_model as rm
from fleet_management import greedy_warm_start as gw
from fleet_management.config import load_config, read_input
from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
    validate_gamma_replay_schedule,
)
from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
    validate_gamma_tail_bound_schedule,
)
from fleet_management.solver import RESULT_KEYS, read_result
from fleet_management.validation.polish import _least_fixed_point, polish_result
from fleet_management.validation.validator import check_result

FIXTURES = Path(__file__).resolve().parents[1] / "results" / "validator_tests"


@pytest.fixture(scope="module")
def fixture():
    cfg = load_config(read_input(FIXTURES / "input.yaml"))
    return cfg, read_result(FIXTURES / "result.yaml")


def _failed(report):
    return {c["name"]: c["violation"] for c in report["checks"] if not c["passed"]}


# ---------------------------------------------------------------------------
# The polished values
# ---------------------------------------------------------------------------
def test_polish_of_a_consistent_result_changes_nothing(fixture):
    cfg, result = fixture
    polished, info = polish_result(cfg, result)
    assert info["binary_rounding"] == 0.0 and info["violations"] == []
    assert max(info["max_state_change"].values()) <= 1e-12
    report = check_result(cfg, result)
    assert report["passed"] and report["polish"]["unpolished"]["passed"]


def test_polished_states_equal_the_reference_trajectory_of_the_greedy_module(fixture):
    cfg, result = fixture
    polished, _ = polish_result(cfg, result)
    profiles = gw._profiles(cfg)
    for i in range(cfg.F):
        for l in range(cfg.L):
            for item in gw._cell_quantities(cfg, i, l, profiles):
                states, anchors = gw._reference_trajectory(cfg, result["x"], result["m"],
                                                           result["r"], i, l, [item])
                np.testing.assert_allclose(polished[item["q"]][i, l], states[item["q"]],
                                           atol=1e-12)
                if item["anchored"]:
                    np.testing.assert_allclose(polished["g_" + item["q"]][i, l],
                                               anchors[item["q"]], atol=1e-12)


def test_gurobi_like_slack_is_removed(fixture):
    """Binaries within IntFeasTol and states below the reference (slack of a big-M row)."""
    cfg, result = fixture
    slack = copy.deepcopy(result)
    for key in ("x", "m", "r"):
        slack[key] = np.where(slack[key] > 0.5, 1.0 - 8e-6, 8e-6)
    slack["mu"] = slack["mu"] - 3e-4
    report = check_result(cfg, slack)
    assert report["passed"], report["polish"]["violations"]
    assert report["polish"]["binary_rounding"] == pytest.approx(8e-6)
    assert report["polish"]["max_state_change"]["mu"] == pytest.approx(3e-4, rel=1e-6)
    # the binary check reads the saved binaries against IntFeasTol, not FeasibilityTol
    assert [c for c in report["checks"] if c["name"] == "binary"][0]["tolerance"] == 1e-5
    too_far = copy.deepcopy(slack)
    too_far["x"] = np.where(result["x"] > 0.5, 1.0 - 2e-5, 2e-5)
    assert "binary" in _failed(check_result(cfg, too_far))


def test_non_numeric_keys_pass_through(fixture):
    """A result built outside the solver may hold a string ``model`` (scalar, list or array), a status
    text, lists and null keys; the polish leaves them as they are."""
    cfg, result = fixture
    for model in ("gaussian", [["gaussian"] * cfg.L] * cfg.F, np.full((cfg.F, cfg.L), "gaussian"), None):
        edited = dict(result, model=model, status="rotation start (not an optimisation result)",
                      component_names=["a", "b"], H=[cfg.H1, cfg.H2], extra="text")
        polished, _ = polish_result(cfg, edited)
        assert polished["model"] is model or np.array_equal(polished["model"], model)
        assert polished["status"] == edited["status"] and polished["extra"] == "text"
        assert check_result(cfg, edited)["passed"]


def test_polish_false_keeps_the_old_path(fixture):
    cfg, result = fixture
    report = check_result(cfg, result, polish=False)
    assert "polish" not in report
    assert report["tolerance"] == {"FeasibilityTol": 1e-6, "IntFeasTol": 1e-5}
    edited = copy.deepcopy(result)
    edited["idle"][2, 0, 1] = 0.0
    assert "idle" in _failed(check_result(cfg, edited, polish=False))
    assert check_result(cfg, edited)["passed"]            # polished: idle is recomputed


def test_a_schedule_that_breaks_a_row_fails_and_the_rows_are_named(fixture):
    cfg, result = fixture
    no_repair = dict(result, m=np.zeros_like(result["m"]), r=np.zeros_like(result["r"]))
    report = check_result(cfg, no_repair)
    assert not report["passed"]
    assert any(name.startswith("loop_") for name in _failed(report))
    records = report["polish"]["violations"]
    assert records and {"row", "i", "l", "k", "cycle", "quantity", "violation"} <= set(records[0])
    assert {r["row"] for r in records} >= {"reliability"}
    assert "max_violation" in report["polish"]["unpolished"]


def test_least_fixed_point():
    one = np.array([[0.5]])
    np.testing.assert_allclose(_least_fixed_point(one, np.array([1.0]), np.array([0.0])), [2.0])
    np.testing.assert_allclose(_least_fixed_point(one, np.array([1.0]), np.array([3.0])), [3.0])
    slow = np.array([[0.99999]])                          # the iteration is too slow: linear solve
    np.testing.assert_allclose(_least_fixed_point(slow, np.array([1e-5]), np.array([0.0])),
                               [1.0], rtol=1e-9)
    grows = np.array([[1.0]])                             # no fixed point: the start is kept
    np.testing.assert_allclose(_least_fixed_point(grows, np.array([0.25]), np.array([2.0])), [2.0])
    two = np.array([[0.5, 0.25], [0.0, 1.0]])             # a state with its anchor
    y = _least_fixed_point(two, np.array([0.5, 0.0]), np.array([0.0, 1.0]))
    np.testing.assert_allclose(y, [1.5, 1.0])


# ---------------------------------------------------------------------------
# Cycles: the polish agrees with the oracle of the reference model
# ---------------------------------------------------------------------------
def test_polish_with_cycles_equals_the_oracle():
    data = {"F": 2, "M": 1, "H": [1, 4], "model": "inverse_gaussian", "tau": 1.0, "epsilon": 0.5,
            "rho": 1.0, "mu_0": 0.0625, "eta": 0.25, "mu": 0.0625, "allow_repair": False,
            "allow_replacement": True, "cycles": 3, "verbose": 0, "C_M": 1.0, "C_R": 0.0,
            "C_rep": 5.0, "C_D": 0.0}
    cfg = load_config(data)
    source, _ = gw.build_greedy_warm_start(cfg)
    out, _ = rm.cycle_trajectory(cfg, source["x"], source["m"], source["r"], source["r_cycles"])
    c_max = source["r_cycles"].shape[2]
    valid = np.arange(c_max)[None, None, :, None] < cfg.cycles[:, :, None, None]
    result = {"x": source["x"], "m": source["m"], "r": source["r"],
              "r_cycles": np.where(valid, source["r_cycles"], np.nan),
              "mu": np.zeros((2, 1, 5)), "mu_cycles": np.zeros((2, 1, c_max, 4)),
              "y_mu": np.zeros((2, 1))}
    polished, info = polish_result(cfg, result)
    np.testing.assert_allclose(polished["mu"], out["mu"][..., 1:], atol=1e-12)
    np.testing.assert_allclose(polished["mu_cycles"], out["mu_cycles"], atol=1e-12)
    np.testing.assert_allclose(polished["y_mu"], out["mu"][..., cfg.H1], atol=1e-12)


# ---------------------------------------------------------------------------
# The Gamma validators
# ---------------------------------------------------------------------------
def _gamma_pair():
    data = {"F": 2, "M": 1, "H": [2, 2], "model": "gamma", "repair_model": "ard1", "tau": 1.0,
            "epsilon": 0.1, "rho": 0.5, "mu_0": 0.2, "replacement_mu": 0.1, "mu": [[[0.3]], [[0.0]]],
            "gamma_beta": 20.0, "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    cfg = load_config(data)
    x = np.zeros((2, 2, 4))
    for i, j, k in ((0, 1, 0), (0, 0, 1), (0, 1, 2), (0, 0, 3), (1, 1, 1), (1, 1, 3)):
        x[i, j, k] = 1.0
    m, r = np.zeros((2, 1, 4)), np.zeros((2, 1, 4))
    m[0, 0, 1], r[0, 0, 3] = 1.0, 1.0
    result = dict.fromkeys(RESULT_KEYS)
    result.update(status="optimal", F=2, M=1, L=1, H1=2, H2=2, T=4, model=[["gamma"], ["gamma"]],
                  x=x, m=m, r=r,
                  mu=np.array([[[0.5, 0.35, 0.65, 0.1]], [[0.2] * 4]]),
                  g_mu=np.array([[[0.2, 0.35, 0.35, 0.1]], [[0.2] * 4]]),
                  z=np.array([[[0.0, 0.15, 0.0, 0.0]], [[0.0] * 4]]))
    return cfg, result


def test_gamma_validators_polish_by_default():
    cfg, result = _gamma_pair()
    low = copy.deepcopy(result)
    low["mu"] = low["mu"] - 1e-3                          # below the reference by 1e-3
    for name, validator in (("replay", validate_gamma_replay_schedule),
                            ("exact", validate_gamma_tail_bound_schedule)):
        assert validator(cfg, result)["valid"], name
        polished = validator(cfg, low)
        assert polished["valid"], name
        assert polished["polish"]["max_state_change"]["mu"] == pytest.approx(1e-3, rel=1e-6)
        assert not validator(cfg, low, polish=False)["valid"], name
        assert "polish" not in validator(cfg, low, polish=False)


# ---------------------------------------------------------------------------
# Bernstein support with the run option bernstein_support
# ---------------------------------------------------------------------------
def _bernstein(option):
    def profile(first, second):
        return [[[[first], [second]]] for _ in range(3)]

    return load_config({
        "F": 3, "M": 2, "H": [1, 1], "model": "rainflow", "bound_method": "bernstein",
        "repair_model": "ardinf", "reliability_impl": "exact", "tau": 1.0, "rho": 0.5,
        "mu_0": 0.0, "replacement_mu": 0.0, "mu": profile(0.8, 0.8), "v": profile(0.008, 0.008),
        "support": profile(0.2, 0.6), "support_0": 0.1, "support_new": 0.1, "v_0": 0.0,
        "replacement_v": 0.0, "epsilon": 0.4, "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
        "bernstein_support": option})


def _serving(cfg, mission):
    """Vehicle 0 serves the mission (1-based) on day 0 and is in the depot on day 1."""
    x = np.zeros((3, 3, 2))
    x[0, mission, 0] = 1.0
    x[0, 0, 1] = 1.0
    return {"x": x, "m": np.zeros((3, 1, 2)), "r": np.zeros((3, 1, 2))}


def _rows(cfg, mission):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return polish_result(cfg, _serving(cfg, mission))[1]["violations"]


def test_bernstein_rows_use_the_support_of_the_run_option():
    # the constant support is the largest one (0.6): the row of vehicle 0 fails on day 0
    constant = _rows(_bernstein("constant"), 1)
    assert [(r["row"], r["i"], r["k"]) for r in constant if r["i"] == 0][0] == ("reliability", 0, 0)
    # with the schedule, the vehicle that serves only mission 1 (support 0.2) meets its rows
    assert _rows(_bernstein("schedule"), 1) == []
    # a vehicle that serves mission 2 (support 0.6) breaks the row of that mission
    served_two = _rows(_bernstein("schedule"), 2)
    assert {(r["row"], r["mission"]) for r in served_two if "mission" in r} == {
        ("reliability_schedule", 2)}
    assert all(r["i"] == 0 for r in served_two)
