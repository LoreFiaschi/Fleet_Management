"""Tools of version 1.1 of the specification: the greedy heuristic, the validators and the reference model.

Every expected outcome comes from spec/spec.tex: "Greedy Heuristic" (eligible vehicles, the matching fall-back,
the off-mission increment, repairs only where ``allow_repair``), "Structural Validator" (the check
``eligibility``, ``depot_gating`` with both flags), "Validators of the Gamma Model" (the rule "Off-mission
terms", the schedule errors of the replay) and "Encoding of the Dynamics" (the off-mission term in the row
without an intervention). Values are written in dyadic fractions, so that every sum is exact. No test needs
Gurobi.
"""

import numpy as np
import pytest

import reference_model as rm
from fleet_management import greedy_warm_start as gw
from fleet_management import solver
from fleet_management.config import load_config
from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
    validate_gamma_replay_schedule,
)
from fleet_management.degradation_model.gamma_utils.gamma_stochastic_validator import (
    validate_gamma_stochastic_schedule,
)
from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
    validate_gamma_tail_bound_schedule,
)
from fleet_management.validation.validator import check_result

# These tests check the saved values as saved. The polish default (``validation/polish.py``)
# recomputes them, so these functions run with ``polish=False``; ``tests/test_polish.py``
# tests the polish.
import functools as _functools
check_result = _functools.partial(check_result, polish=False)
validate_gamma_replay_schedule = _functools.partial(validate_gamma_replay_schedule, polish=False)
validate_gamma_tail_bound_schedule = _functools.partial(validate_gamma_tail_bound_schedule, polish=False)

COSTS = {"C_M": 1.0, "C_R": 1.0, "C_rep": 5.0, "C_D": 0.0}


def _gauss(**changes):
    """A Gaussian fleet of two vehicles and one mission; ``changes`` replace keys."""
    data = {"F": 2, "M": 1, "H": [1, 2], "model": "gaussian", "tau": 1.0, "epsilon": 0.1, "rho": 0.5,
            "mu_0": 0.125, "v_0": 0.0, "mu": 0.25, "v": 0.0, "reliability_impl": "tangent",
            "verbose": 0, **COSTS}
    data.update(changes)
    return data


def _activities(x):
    return [[int(np.argmax(x[i, :, k])) if x[i, :, k].sum() > 0.5 else -1
             for k in range(x.shape[2])] for i in range(x.shape[0])]


# ---------------------------------------------------------------------------
# Greedy heuristic
# ---------------------------------------------------------------------------
def test_greedy_serves_missions_with_eligible_vehicles_only():
    # vehicle 0 is not eligible for mission 1; the free vehicle with the lower proxy state is vehicle 0
    cfg = load_config(_gauss(F=3, M=1, eligible=[[False], [True], [True]]))
    source, _ = gw.build_greedy_warm_start(cfg)
    assert source["x"][0, 1, :].sum() == 0
    assert (source["x"][:, 1, :].sum(axis=0) == 1).all()


def test_greedy_matching_covers_a_day_that_the_one_by_one_rule_cannot():
    # mission 2 is served first (equal difficulty, the larger j first) and takes vehicle 0 (the smaller i);
    # then mission 1 finds no eligible free vehicle. Only the matching gives 1 -> vehicle 0, 2 -> vehicle 1.
    eligible = [[True, True], [False, True], [False, False]]
    cfg = load_config(_gauss(F=3, M=2, eligible=eligible))
    day = gw._matching_assignment(cfg, [1, 0], 0)
    assert sorted(day) == [(0, 0), (1, 1)]
    source, report = gw.build_greedy_warm_start(cfg)
    x = source["x"]
    assert (x[0, 1, :] == 1).all() and (x[1, 2, :] == 1).all()
    assert (x[2, 1:, :] == 0).all()
    assert report.assignment_order == [[2, 1]] * cfg.T


def test_greedy_adds_the_off_mission_increment_to_the_proxy_state():
    # vehicle 0 serves on days 1 and 3, vehicle 1 on day 2; the vehicle without a mission gains mu_off = 1/16
    cfg = load_config(_gauss(mu_off=0.0625))
    profiles = gw._profiles(cfg)
    x, m, r, order, ratio = gw._construction_pass(cfg, profiles["mu"], profiles["mu_off"], 1.0)
    assert _activities(x) == [[1, -1, 1], [-1, 1, -1]]
    assert ratio == pytest.approx(0.6875)            # vehicle 0 on day 3: 1/8 + 1/4 + 1/16 + 1/4
    states, _ = gw._reference_trajectory(cfg, x, m, r, 1, 0, gw._cell_quantities(cfg, 1, 0, profiles))
    np.testing.assert_allclose(states["mu"], [0.1875, 0.4375, 0.5])
    states, _ = gw._reference_trajectory(cfg, x, m, r, 0, 0, gw._cell_quantities(cfg, 0, 0, profiles))
    np.testing.assert_allclose(states["mu"], [0.375, 0.4375, 0.6875])


def test_greedy_off_increment_is_not_added_on_the_day_of_a_repair():
    # vehicle 0 serves on day 1 (the mission adds 0); vehicle 1 is idle and due (1/2 > trigger 1/4): a repair
    cfg = load_config(_gauss(mu_0=0.5, mu=0.0, mu_off=0.0625, H=[1, 1]))
    profiles = gw._profiles(cfg)
    x, m, r, _, _ = gw._construction_pass(cfg, profiles["mu"], profiles["mu_off"], 0.25)
    assert m[:, 0, 0].tolist() == [0.0, 1.0]
    states, _ = gw._reference_trajectory(cfg, x, m, r, 1, 0, gw._cell_quantities(cfg, 1, 0, profiles))
    assert states["mu"][0] == pytest.approx(0.25)    # (1 - rho) * 1/2, without the off term
    states, _ = gw._reference_trajectory(cfg, x, m, r, 0, 0, gw._cell_quantities(cfg, 0, 0, profiles))
    assert states["mu"][0] == pytest.approx(0.5)


def test_greedy_schedules_no_repair_at_a_cell_with_allow_repair_false():
    cfg = load_config(_gauss(L=2, model=["gaussian", "gaussian"], H=[2, 2], mu_0=0.25, rho=1.0,
                             F=3, allow_repair=[True, False]))
    source, _ = gw.build_greedy_warm_start(cfg)
    assert source["m"][:, 1, :].sum() == 0
    assert source["m"][:, 0, :].sum() > 0            # the cell that may be repaired is repaired
    assert source["r"][:, 1, :].sum() > 0            # the loop pass falls back on a replacement


def test_greedy_loop_pass_uses_the_flags_of_each_cell():
    cfg = load_config(_gauss(F=3, L=2, model=["gaussian", "gaussian"], H=[2, 2], mu_0=0.25, rho=1.0,
                             allow_repair=[True, True], allow_replacement=[False, True]))
    source, _ = gw.build_greedy_warm_start(cfg)
    assert source["r"][:, 0, :].sum() == 0


# ---------------------------------------------------------------------------
# Structural validator
# ---------------------------------------------------------------------------
def _result(cfg, x, m=None, r=None):
    """A result dictionary that carries a schedule, with the states of its reference trajectory."""
    F, L, T = cfg.F, cfg.L, cfg.T
    m = np.zeros((F, L, T)) if m is None else m
    r = np.zeros((F, L, T)) if r is None else r
    traj = rm.reference_trajectory(cfg, x, m, r)
    out = {"status": "optimal", "x": x, "m": m, "r": r, "z": np.zeros((F, L, T)), "u": 0.0,
           "objective": 1e6, "step_costs": np.zeros(T), "mu": traj["mu"][..., 1:],
           "F": F, "M": cfg.M, "L": L, "H1": cfg.H1, "H2": cfg.H2}
    return out


def _served(F, M, T, plan):
    """``x`` from ``plan[i][k]`` (the activity of vehicle ``i`` on day ``k``; -1 idle)."""
    x = np.zeros((F, M + 1, T))
    for i, row in enumerate(plan):
        for k, j in enumerate(row):
            if j >= 0:
                x[i, j, k] = 1.0
    return x


def _checks(report):
    return {c["name"]: c for c in report["checks"]}


def test_validator_flags_an_ineligible_assignment():
    cfg = load_config(_gauss(F=3, eligible=[[False], [True], [True]], H=[1, 1]))
    good = _result(cfg, _served(3, 1, 2, [[-1, -1], [1, -1], [-1, 1]]))
    bad = _result(cfg, _served(3, 1, 2, [[1, -1], [-1, -1], [-1, 1]]))
    assert _checks(check_result(cfg, good))["eligibility"]["passed"]
    check = _checks(check_result(cfg, bad))["eligibility"]
    assert not check["passed"] and check["violation"] == 1.0


def test_validator_flags_a_forbidden_repair_and_a_forbidden_replacement():
    cfg = load_config(_gauss(F=3, L=2, model=["gaussian", "gaussian"], H=[1, 1],
                             allow_repair=[True, False], allow_replacement=[False, True]))
    x = _served(3, 1, 2, [[1, 0], [-1, -1], [-1, 1]])
    allowed_m, allowed_r = np.zeros((3, 2, 2)), np.zeros((3, 2, 2))
    allowed_m[0, 0, 1], allowed_r[0, 1, 1] = 1.0, 1.0
    assert _checks(check_result(cfg, _result(cfg, x, allowed_m, allowed_r)))["depot_gating"]["passed"]
    repair_m = np.zeros((3, 2, 2))
    repair_m[0, 1, 1] = 1.0                           # a repair at the cell with allow_repair false
    check = _checks(check_result(cfg, _result(cfg, x, repair_m)))["depot_gating"]
    assert not check["passed"] and check["violation"] == 1.0
    replace_r = np.zeros((3, 2, 2))
    replace_r[0, 0, 1] = 1.0                          # a replacement at the cell with allow_replacement false
    check = _checks(check_result(cfg, _result(cfg, x, None, replace_r)))["depot_gating"]
    assert not check["passed"] and check["violation"] == 1.0


def test_validator_recomputed_objective_counts_replacements_only_where_allowed():
    cfg = load_config(_gauss(F=3, L=2, model=["gaussian", "gaussian"], H=[1, 1],
                             allow_replacement=[False, True]))
    x = _served(3, 1, 2, [[1, 0], [-1, -1], [-1, 1]])
    r = np.zeros((3, 2, 2))
    r[0, 0, 1] = r[0, 1, 1] = 1.0
    from fleet_management.validation.validator import recomputed_objective
    result = _result(cfg, x, None, r)
    assert recomputed_objective(cfg, result) == pytest.approx(1.0 + 5.0)   # C_M for the depot day, C_rep once


# ---------------------------------------------------------------------------
# Gamma validators
# ---------------------------------------------------------------------------
def _gamma(**changes):
    data = {"F": 2, "M": 1, "L": 1, "H": [1, 1], "model": "gamma", "tau": 1.0, "epsilon": 0.1,
            "rho": 0.5, "mu_0": 0.125, "mu": 0.25, "gamma_beta": 20.0, "mu_off": 0.0625,
            "gamma_beta_off": 16.0, "gamma_beta_0": 20.0, "verbose": 0, **COSTS}
    data.update(changes)
    return {key: value for key, value in data.items() if value is not None}


def _gamma_result(cfg, mu):
    """A result of the schedule: vehicle 0 serves on day 1, vehicle 1 on day 2; ``mu`` is ``(F, 1, T)``."""
    x = _served(2, 1, 2, [[1, -1], [-1, 1]])
    out = _result(cfg, x)
    out["mu"] = np.asarray(mu, dtype=float)
    out["model"] = np.array([["gamma"], ["gamma"]])
    out["T"] = 2
    out["z"] = np.full((2, 1, 2), np.nan)
    return out


def test_gamma_replay_includes_the_off_mission_term_on_an_idle_day():
    cfg = load_config(_gamma())
    # by hand: vehicle 0: 1/8 + 1/4 = 3/8, then idle: + 1/16 = 7/16; vehicle 1: 1/8 + 1/16 = 3/16, then 7/16
    exact = [[[0.375, 0.4375]], [[0.1875, 0.4375]]]
    report = validate_gamma_replay_schedule(cfg, _gamma_result(cfg, exact))
    assert report["maximum_errors"]["tracked_mean"] == pytest.approx(0.0, abs=1e-15)
    # a saved mean that ignores the off term is below the reference by 1/16 on the idle day
    without = [[[0.375, 0.375]], [[0.125, 0.375]]]
    report = validate_gamma_replay_schedule(cfg, _gamma_result(cfg, without))
    assert report["maximum_errors"]["tracked_mean"] == pytest.approx(0.0625)
    fields = {(v["i"], v["k"]): v["field"] for v in report["violations"] if v["field"] == "tracked_mean"}
    assert set(fields) == {(0, 1), (1, 0), (1, 1)}   # vehicle 1 also misses the off term of day 1


def test_gamma_replay_without_off_keys_is_the_old_replay():
    cfg = load_config(_gamma(mu_off=None, gamma_beta_off=None))
    report = validate_gamma_replay_schedule(cfg, _gamma_result(cfg, [[[0.375, 0.375]], [[0.125, 0.375]]]))
    assert report["maximum_errors"]["tracked_mean"] == pytest.approx(0.0, abs=1e-15)


def test_gamma_replay_schedule_errors_of_version_1_1():
    cfg = load_config(_gamma(F=3, eligible=[[False], [True], [True]], allow_repair=False,
                             allow_replacement=[True]))
    m = np.zeros((3, 1, 2))
    m[2, 0, 1] = 1.0                                                # a repair where allow_repair is false
    x = _served(3, 1, 2, [[1, -1], [-1, 1], [-1, 0]])              # vehicle 0 is not eligible for mission 1
    result = _result(cfg, x, m)
    result["model"] = np.array([["gamma"]] * 3)
    result["T"] = 2
    result["z"] = np.full((3, 1, 2), np.nan)
    report = validate_gamma_replay_schedule(cfg, result)
    text = " ".join(report["global_violations"])
    assert "not eligible" in text and "allow_repair is false" in text
    assert not report["valid"]


def test_gamma_exact_validator_includes_the_off_term():
    cfg = load_config(_gamma())
    exact = [[[0.375, 0.4375]], [[0.1875, 0.4375]]]
    report = validate_gamma_tail_bound_schedule(cfg, _gamma_result(cfg, exact), include_steps=True)
    step = next(s for s in report["steps"] if (s["i"], s["k"]) == (1, 0))
    assert step["event"] == "idle"
    assert step["exact_mean"] == pytest.approx(0.1875)
    assert any(t["source"] == "off_mission" and t["mean"] == pytest.approx(0.0625) for t in step["terms"])
    assert report["maximum_errors"]["tracked_mean"] == pytest.approx(0.0, abs=1e-12)


def test_gamma_monte_carlo_draws_the_off_term():
    # a very large rate makes every draw close to its mean
    cfg = load_config(_gamma(gamma_beta=1e6, gamma_beta_off=1e6, gamma_beta_0=1e6))
    exact = [[[0.375, 0.4375]], [[0.1875, 0.4375]]]
    report = validate_gamma_stochastic_schedule(cfg, _gamma_result(cfg, exact), repetitions=200)
    damage = {(c["i"], c["l"]): c["maximum_sampled_damage"] for c in report["cells"]}
    assert damage[0, 0] == pytest.approx(0.4375, abs=0.01)
    assert damage[1, 0] == pytest.approx(0.4375, abs=0.01)


# ---------------------------------------------------------------------------
# Reference model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("data", [
    _gauss(L=2, model=["gaussian", "rainflow"], bound_method=["cantelli", "hoeffding"],
           mu_off=0.0625, v_off=[0.0, 0.0], support_off=[0.0, 0.03125], support=0.0625, F=3,
           H=[1, 2], v=[[0.0], [0.0]]),
    _gauss(L=2, model=["gaussian", "wiener"], sigma=[0.0, 0.0625], mu_off=[0.03125, 0.0625], F=3,
           H=[1, 2], v=[[0.0], [0.0]]),
])
def test_reference_model_agrees_with_the_greedy_proxy(data):
    cfg = load_config(data)
    source, _ = gw.build_greedy_warm_start(cfg)
    profiles = gw._profiles(cfg)
    trajectory = rm.reference_trajectory(cfg, source["x"], source["m"], source["r"])
    for i in range(cfg.F):
        for l in range(cfg.L):
            states, _ = gw._reference_trajectory(cfg, source["x"], source["m"], source["r"], i, l,
                                                 gw._cell_quantities(cfg, i, l, profiles))
            for name, values in states.items():
                np.testing.assert_allclose(trajectory[name][i, l, 1:], values, atol=1e-12)


def test_reference_model_day_options_respect_eligibility_and_flags():
    cfg = load_config(_gauss(F=3, eligible=[[True], [False], [True]], allow_replacement=False, H=[1, 1]))
    options = rm._day_options(cfg, (1,))
    # mission 1 by vehicle 0 or 2 (2 ways); each of the two other vehicles: idle, or the depot with none/repair (3)
    assert len(options) == 2 * 3 * 3
    assert all(x[1, 1] == 0 and r.sum() == 0 for x, _, r in options)
    cfg = load_config(_gauss(F=3, eligible=[[True], [False], [True]], allow_replacement=False,
                             allow_repair=False, H=[1, 1]))
    assert len(rm._day_options(cfg, (1,))) == 2 * 2 * 2


def test_reference_model_rows_flag_an_ineligible_mission_and_a_forbidden_repair():
    cfg = load_config(_gauss(F=3, L=2, model=["gaussian", "gaussian"], H=[1, 1], eligible=[[False], [True], [True]],
                             allow_repair=[True, False]))
    x = _served(3, 1, 2, [[1, 0], [-1, -1], [-1, 1]])
    m = np.zeros((3, 2, 2))
    m[0, 1, 1] = 1.0
    sol = _result(cfg, x, m)
    for name in ("v", "R", "K", "g_mu", "g_v", "g_R", "g_K"):
        sol[name] = np.full((3, 2, 2), np.nan)
    rows = {v.row for v in rm.row_violations(cfg, sol)}
    assert {"eligible", "repair_forbidden"} <= rows
