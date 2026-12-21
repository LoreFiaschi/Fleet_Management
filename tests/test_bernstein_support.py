"""Run option ``bernstein_support`` (schedule-dependent Bernstein support).

Every expected outcome comes from the scoping document, subsection "Two refinements of the Route-I
constraints", paragraph "Schedule-dependent Bernstein support", and its derivation in the appendix:

* the constant ``b_l = max(b_start, b_new, max_j b_lj)`` of the option ``"constant"`` (default);
* with ``"schedule"``: the unconditional row at ``c_0 = kappa max(b_start, b_new)/3`` (here also the
  off-mission support), and for each mission ``j`` a row at ``c_j = kappa max(b_lj, b_start, b_new)/3``
  imposed when ``zeta_ij = 1``, with ``zeta_ij >= x_ijk``; the uniform big-M constant is
  ``2 tau (tau - c_0)`` for a row written as ``2 kappa v <= ...``; a mission with ``2 c_j >= tau`` gets
  ``zeta_ij = 0``.

The worked example of the scoping: epsilon 0.01, tau 1, supports 0.02 and 0.30, mean 0.01, variance 4e-6
per day, admits 7 days with the constant support and 90 with the supports actually present.
The tests that build a model need ``gurobipy`` and skip without it.
"""

import math

import numpy as np
import pytest

from fleet_management.config import load_config, mission_support
from fleet_management.degradation_model.rainflow import schedule_constants

_EPS, _TAU = 0.01, 1.0
_KAPPA = math.log(1.0 / _EPS)


def _gp():
    return pytest.importorskip("gurobipy")


def _data(n=7, s2=0.30, s2_vehicle2=None, impl="exact", **changes) -> dict:
    """Vehicles 0 and 2 serve mission 1 only, vehicle 1 serves mission 2 only (its mean is 1e-6).

    The operating phase has ``n + 1`` days: vehicle 0 can serve mission 1 on the first ``n`` days and be
    replaced on day ``n + 1``. Every vehicle has the support ``s2`` for mission 2, as the scoping example.
    """
    s2_vehicle2 = s2 if s2_vehicle2 is None else s2_vehicle2
    support = [[[0.02, s2]], [[0.02, s2]], [[0.02, s2_vehicle2]]]
    mu = [[[0.01, 1e-6]], [[0.01, 1e-6]], [[0.01, 1e-6]]]   # a support needs a positive mean
    v = [[[4e-6, 0.0]], [[4e-6, 0.0]], [[4e-6, 0.0]]]
    data = {
        "F": 3, "M": 2, "H": [1, n + 1], "model": "rainflow", "bound_method": "bernstein",
        "reliability_impl": impl, "tau": _TAU, "epsilon": _EPS, "rho": 0.5,
        "mu_0": 0.0, "support_0": 0.02, "replacement_mu": 0.0, "replacement_v": 0.0,
        "support_new": 0.02, "mu": mu, "v": v, "support": support,
        "vehicles_per_mission": [[1] * (n + 1), [1] * (n + 1)],
        "vehicles_per_mission_trans": [[0], [1]],
        "eligible": [[True, False], [False, True], [True, False]],
        "allow_repair": False, "allow_replacement": True,
        "C_M": 1.0, "C_R": 0.0, "C_rep": 3.0, "C_D": 0.0,
        "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0,
        "gurobi_params": {"DualReductions": 0},
    }
    if impl == "tangent":
        data["tangent_ref"] = 0.1
    data.update(changes)
    return data


def _days(c: float, mu=0.01, v=4e-6) -> int:
    """Largest ``n`` with the certified value ``n mu + c + sqrt(c^2 + 2 kappa n v) <= tau``."""
    n = 0
    while (n + 1) * mu + c + math.sqrt(c * c + 2.0 * _KAPPA * (n + 1) * v) <= _TAU:
        n += 1
    return n


# ---------------------------------------------------------------------------
# The option
# ---------------------------------------------------------------------------
def test_the_default_is_constant():
    assert load_config(_data(impl="tangent")).options["bernstein_support"] == "constant"


@pytest.mark.parametrize("value", ["constant", "schedule"])
def test_the_values_are_accepted(value):
    assert load_config(_data(impl="pwl", bernstein_support=value)).options["bernstein_support"] == value


@pytest.mark.parametrize("value", ["Schedule", "none", 1, True, None])
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="bernstein_support"):
        load_config(_data(bernstein_support=value))


# ---------------------------------------------------------------------------
# The constants (no model)
# ---------------------------------------------------------------------------
def test_the_worked_example_admits_7_days_against_90():
    c_constant, c_schedule = _KAPPA * 0.30 / 3.0, _KAPPA * 0.02 / 3.0
    assert c_constant == pytest.approx(0.4605, abs=1e-4)
    assert c_schedule == pytest.approx(0.0307, abs=1e-4)
    assert _days(c_constant) == 7
    assert _days(c_schedule) == 90


def test_the_derived_supports_of_the_cell():
    cfg = load_config(_data())
    assert cfg.support_const[0, 0] == pytest.approx(0.30)            # b_l, the constant option
    assert cfg.support_base[0, 0] == pytest.approx(0.02)             # b_0 = max(b_start, b_new, b_off)
    assert mission_support(cfg)[0, 0] == pytest.approx([0.02, 0.30])


def test_the_off_mission_support_enters_b0():
    cfg = load_config(_data(mu_off=1e-6, support_off=0.05))
    assert cfg.support_base[0, 0] == pytest.approx(0.05)
    assert mission_support(cfg)[0, 0] == pytest.approx([0.05, 0.30])


def test_the_constants_of_the_cell():
    cfg = load_config(_data(bernstein_support="schedule"))
    sched = schedule_constants(_TAU, _EPS, float(cfg.support_base[0, 0]), mission_support(cfg)[0, 0])
    assert sched["c0"] == pytest.approx(_KAPPA * 0.02 / 3.0)
    assert sched["c"] == pytest.approx([_KAPPA * 0.02 / 3.0, _KAPPA * 0.30 / 3.0])
    assert sched["rows"] == [1] and sched["zero"] == []              # mission 1 is covered by the row at c_0
    assert sched["big_m"] == pytest.approx(2.0 * _TAU * (_TAU - sched["c0"]))
    assert sched["big_m_v"] == pytest.approx(sched["big_m"] / (2.0 * _KAPPA))


def test_a_mission_with_2c_at_least_tau_has_no_row():
    # b = 0.35: 2 kappa b / 3 = 1.075 > tau
    sched = schedule_constants(_TAU, _EPS, 0.02, [0.02, 0.35])
    assert sched["zero"] == [1] and sched["rows"] == []
    sched = schedule_constants(_TAU, _EPS, 0.02, [0.02, 3.0 * _TAU / (2.0 * _KAPPA)])   # 2c = tau exactly
    assert sched["zero"] == [1] and sched["rows"] == []


def test_the_constants_never_exceed_the_constant_support():
    cfg = load_config(_data())
    c_l = _KAPPA * cfg.support_const[0, 0] / 3.0
    sched = schedule_constants(_TAU, _EPS, float(cfg.support_base[0, 0]), mission_support(cfg)[0, 0])
    assert sched["c0"] <= min(sched["c"]) <= max(sched["c"]) <= c_l + 1e-15


def test_the_input_check_uses_c0_with_schedule():
    # b = 0.35 fails tau > 2c with the constant support and holds with the schedule support (b_0 = 0.02)
    with pytest.raises(ValueError, match="tau"):
        load_config(_data(s2=0.35))
    cfg = load_config(_data(s2=0.35, bernstein_support="schedule"))
    assert cfg.options["bernstein_support"] == "schedule"


def test_the_ranges_follow_c0_with_schedule():
    constant = load_config(_data())
    schedule = load_config(_data(bernstein_support="schedule"))
    c0, c = _KAPPA * 0.02 / 3.0, _KAPPA * 0.30 / 3.0
    # exact form: the range of v is V^B = tau (tau - 2c) / (2 kappa); the mean range is tau - c
    assert constant.range_v[0, 0] == pytest.approx(_TAU * (_TAU - 2.0 * c) / (2.0 * _KAPPA))
    assert schedule.range_v[0, 0] == pytest.approx(_TAU * (_TAU - 2.0 * c0) / (2.0 * _KAPPA))
    assert schedule.range_v[0, 0] > constant.range_v[0, 0]
    assert schedule.range_mu[0, 0] == pytest.approx(_TAU - c0)
    assert constant.range_mu[0, 0] == pytest.approx(_TAU - c)


@pytest.mark.parametrize("seed", range(5))
def test_the_big_m_covers_the_conditional_rows(seed):
    """Every point that the unconditional row at c_0 admits violates the row at c_j by at most
    ``2 tau (tau - c_0)`` (rows written as ``2 kappa v <= ...``): exact form, tangent at the same point,
    and a tangent at another point (a pwl segment that is not the selected one)."""
    rng = np.random.default_rng(seed)
    b0 = rng.uniform(0.0, 0.1)
    bj = rng.uniform(b0, 3.0 * _TAU / (2.0 * _KAPPA))
    sched = schedule_constants(_TAU, _EPS, b0, [bj])
    c0, cj = sched["c0"], sched["c"][0]
    if 2.0 * cj >= _TAU:
        return

    def exact(c, mu):                                                # 2 kappa f_c(mu)
        return (_TAU - mu) ** 2 - 2.0 * c * (_TAU - mu)

    def tangent(c, mu, mu_r):                                        # tangent of 2 kappa f_c at mu_r
        u = _TAU - mu_r
        return u * u - 2.0 * c * u - 2.0 * (u - c) * (mu - mu_r)

    for _ in range(200):
        mu, mu_r, mu_q = rng.uniform(0.0, _TAU - c0), rng.uniform(0.0, _TAU), rng.uniform(0.0, _TAU)
        assert exact(c0, mu) - exact(cj, mu) <= sched["big_m"] + 1e-12
        assert tangent(c0, mu, mu_r) - tangent(cj, mu, mu_r) <= sched["big_m"] + 1e-12
        assert exact(c0, mu) - tangent(cj, mu, mu_r) <= sched["big_m"] + 1e-12
        assert tangent(c0, mu, mu_q) - tangent(cj, mu, mu_r) <= sched["big_m"] + 1e-12


# ---------------------------------------------------------------------------
# The model (needs gurobipy)
# ---------------------------------------------------------------------------
def _build(data):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    return cfg, ctx


def _fix_vehicle0(ctx, n):
    """Vehicle 0 serves mission 1 on the operating days 1..n and is replaced on the day n + 1."""
    for k in range(ctx.T):
        for j in range(ctx.M + 1):
            value = 1.0 if (j == 1 and 1 <= k <= n) or (j == 0 and k in (0, n + 1)) else 0.0
            ctx.x[0, j, k].LB = ctx.x[0, j, k].UB = value
    for key, var in ctx.r_rep.items():
        if key[0] == 0:
            var.LB = var.UB = 1.0 if key[2] == n + 1 else 0.0


def _feasible(data, n) -> bool:
    cfg, ctx = _build(data)
    _fix_vehicle0(ctx, n)
    ctx.model.optimize()
    assert ctx.model.Status in (2, 3, 4)
    return ctx.model.Status == 2


@pytest.mark.parametrize("n, constant, schedule", [(7, True, True), (8, False, True)])
def test_a_vehicle_that_never_serves_the_high_mission_admits_more_days(n, constant, schedule):
    assert _feasible(_data(n=n), n) == constant
    assert _feasible(_data(n=n, bernstein_support="schedule"), n) == schedule


@pytest.mark.parametrize("n, feasible", [(90, True), (91, False)])
def test_the_schedule_support_admits_90_days(n, feasible):
    assert _feasible(_data(n=n, bernstein_support="schedule"), n) == feasible


@pytest.mark.parametrize("impl", ["exact", "tangent", "pwl"])
def test_a_schedule_feasible_with_the_constant_support_stays_feasible(impl):
    _gp()
    n = 5
    _, constant = _build(_data(n=n, impl=impl))
    constant.model.optimize()
    assert constant.model.Status == 2
    x = {key: round(var.X) for key, var in constant.x.items()}
    r = {key: round(var.X) for key, var in constant.r_rep.items()}
    cost = constant.model.ObjVal
    _, schedule = _build(_data(n=n, impl=impl, bernstein_support="schedule"))
    for key, var in schedule.x.items():
        var.LB = var.UB = x[key]
    for key, var in schedule.r_rep.items():
        var.LB = var.UB = r[key]
    schedule.model.optimize()
    assert schedule.model.Status == 2                      # feasible: the option only removes conservatism
    assert schedule.model.ObjVal == pytest.approx(cost)
    _, free = _build(_data(n=n, impl=impl, bernstein_support="schedule"))
    free.model.optimize()
    assert free.model.ObjVal <= cost + 1e-6


def test_a_mission_with_2c_at_least_tau_is_never_served_by_that_vehicle():
    # vehicles 0 and 1 have b = 0.35 for mission 2 (2c = 1.075); vehicle 2 has 0.02 and is eligible for both
    data = _data(n=3, s2=0.35, s2_vehicle2=0.02, bernstein_support="schedule",
                 eligible=[[True, True], [True, True], [True, True]])
    cfg = load_config(data)
    assert cfg.options["bernstein_support"] == "schedule"
    _, ctx = _build(data)
    ctx.model.optimize()
    assert ctx.model.Status == 2
    for i in (0, 1):
        assert ctx.extras["zeta"][i, 2].UB == 0.0
        assert all(round(ctx.x[i, 2, k].X) == 0 for k in range(ctx.T))
    assert all(round(ctx.x[2, 2, k].X) == 1 for k in range(ctx.T))   # vehicle 2 serves mission 2 every day


def test_the_default_builds_no_mission_binary():
    _, ctx = _build(_data(n=3, impl="tangent"))
    assert "zeta" not in ctx.extras
    assert not [v for v in ctx.model.getVars() if v.VarName.startswith("zeta")]


def test_the_binary_has_only_the_forcing_direction_and_the_rows_of_the_conditional_form():
    _, ctx = _build(_data(n=3, impl="tangent", bernstein_support="schedule"))
    z = ctx.extras["zeta"][1, 2]
    assert z.VType == "B"
    links = [c for c in ctx.model.getConstrs() if c.ConstrName.startswith("zeta_link_1_2_")]
    assert len(links) == ctx.T
    for k in range(ctx.T):                                           # zeta >= x, no reverse row
        row = ctx.model.getRow(ctx.model.getConstrByName(f"zeta_link_1_2_{k}"))
        coefficients = {row.getVar(t).VarName: row.getCoeff(t) for t in range(row.size())}
        assert coefficients[z.VarName] == 1.0 and coefficients[ctx.x[1, 2, k].VarName] == -1.0
    assert ctx.model.getConstrByName("zeta_rel_1_0_1_0") is not None
    assert ctx.model.getConstrByName("zeta_side_1_0_1_0") is not None
