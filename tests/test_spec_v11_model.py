"""Model builders of version 1.1 of the specification.

Every expected outcome comes from spec/spec.tex: "Decision Variables", "Objective Function",
"Assignment Constraints" (Eq. a_eligible, o_ik), "Depot-Day Compatibility", "Encoding of the
Dynamics" (the rules), "Replacement", the day increments of each model section, the Gamma
"Smallest rate" (Eq. gm_betastar) and the Bernstein support constant (Eq. rf_bsupport).

The tests that build a Gurobi model skip without gurobipy; the others run anywhere. The inputs
are small mappings: F = 3 vehicles, one mission, L = 2 components, H = [1, 2], so that day index
k = 1 is the first day of the operating phase and reads the start of the repetition ``y``.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fleet_management
from fleet_management.config import load_config, off_profile
from fleet_management.degradation_model import gamma

F, L = 3, 2
H = [1, 2]
K = 1                      # day index of the first operating day: its rows read ``y``


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _update(data, changes):
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return data


def _common(**changes):
    data = {"F": F, "M": 1, "L": L, "H": H, "tau": 1.0, "epsilon": 0.1, "rho": 0.5,
            "mu_0": 0.1, "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60}
    return _update(data, changes)


def _gauss(**changes):
    data = _common(model="gaussian", v_0=0.0, mu=0.05, v=0.0001)
    return _update(data, changes)


def _wiener(**changes):
    data = _common(model="wiener", sigma=0.05, mu=0.05)
    return _update(data, changes)


def _gamma(**changes):
    data = _common(model="gamma", mu=0.05, gamma_beta=20.0)
    return _update(data, changes)


def _rainflow(bound, **changes):
    data = _common(model="rainflow", bound_method=bound, mu=0.05)
    if bound == "cantelli":
        data["v"] = 0.0001
    if bound == "hoeffding":
        data["support"] = 0.05
    if bound == "chernoff":
        data.update(cgf=0.3, s_chernoff=5.0)
    return _update(data, changes)


# ---------------------------------------------------------------------------
# Without Gurobi
# ---------------------------------------------------------------------------
def test_off_profile_after_the_phase_lookup():
    """The accessor of the model reads ``off_profile``: (F, L, T), the operating days repeat."""
    cfg = load_config(_gauss(mu_off=[[0.01, 0.02], [0.0, 0.0], [0.0, 0.03]], v_off=0.0))
    profile = off_profile(cfg, "mu_off")
    assert profile.shape == (F, L, cfg.T)
    np.testing.assert_allclose(profile[0, 1], 0.02)
    np.testing.assert_allclose(profile[2, 1], 0.03)
    np.testing.assert_allclose(profile[1], 0.0)


def test_smallest_rate_with_the_off_mission_rate():
    """Eq. gm_betastar: the off-mission days join with the rate gamma_beta_off if mu_off > 0."""
    mu = np.array([0.05, 0.05, 0.05])
    beta = np.array([20.0, 20.0, 20.0])
    # a cell with mu_off > 0 on some day: the off terms enter with their rate
    with_off = gamma.smallest_rate(np.concatenate([mu, [0.0, 0.02, 0.0]]),
                                   np.concatenate([beta, [3.0, 3.0, 3.0]]),
                                   0.1, math.nan, 0.0, math.nan, True)
    assert with_off == 3.0
    # mu_off = 0 on every day: the rate beta_off is not used
    without = gamma.smallest_rate(np.concatenate([mu, [0.0, 0.0, 0.0]]),
                                  np.concatenate([beta, [1.0, 1.0, 1.0]]),
                                  0.1, math.nan, 0.0, math.nan, True)
    assert without == 20.0


def test_config_gamma_rate_for_the_off_mission_days():
    cfg = load_config(_gamma(mu_off=0.02, gamma_beta_off=3.0))
    assert np.allclose(cfg.gamma_beta_off, 3.0)
    with pytest.raises(ValueError, match="gamma_beta_off"):
        load_config(_gamma(mu_off=0.02))


def test_bernstein_support_constant_includes_the_off_mission_support():
    """Eq. rf_bsupport: b is the maximum, the off-mission support included."""
    data = _rainflow("bernstein", v=0.0001, support=0.05, support_0=0.05, support_new=0.05,
                     v_0=0.0, replacement_v=0.0)
    base_b = load_config(data).support_const
    assert np.allclose(base_b, 0.05)
    big = load_config(dict(data, mu_off=0.02, support_off=0.2, v_off=0.0001))
    assert np.allclose(big.support_const, 0.2)


def test_the_accessors_of_the_context_without_gurobi():
    """``off_increment``, ``xm`` and ``xr`` read plain arrays; run with a stand-in ``gurobipy``."""
    src = Path(fleet_management.__file__).resolve().parents[1]
    code = "\n".join([
        "import sys, types",
        "stub = types.ModuleType('gurobipy')",
        "stub.GRB = types.SimpleNamespace()",
        "sys.modules['gurobipy'] = stub",
        "import numpy as np",
        "from fleet_management.degradation_model import base",
        "ctx = base.FleetModel.__new__(base.FleetModel)",
        "ctx.T, ctx.H1, ctx.H2 = 3, 1, 2",
        "ctx.cycles = np.ones((2, 2), dtype=np.int64)",
        "ctx.off = {'mu': np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3),",
        "           'v': np.zeros((2, 2, 3)), 'support': np.zeros((2, 2, 3)),",
        "           'cgf': np.zeros((2, 2, 3))}",
        "assert ctx.off_increment('mu', 1, 0, 2) == 8.0",
        "assert ctx.off_increment('v', 1, 0, 2) == 0.0",
        "try:",
        "    ctx.off_increment('sigma', 0, 0, 0)",
        "    raise SystemExit('KeyError expected')",
        "except KeyError:",
        "    pass",
        "ctx.m_rep = {(0, 0, 0): 'xm000'}",
        "ctx.r_rep = None",
        "assert ctx.xm(0, 0, 0) == 'xm000' and ctx.xm(0, 1, 0) == 0.0",
        "assert ctx.xr(0, 0, 0) == 0.0",
        "ctx.r_rep = {(1, 1, 2): 'xr112'}",
        "assert ctx.xr(1, 1, 2) == 'xr112' and ctx.xr(1, 1, 1) == 0.0",
    ])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


# ---------------------------------------------------------------------------
# With Gurobi (the model is built, not solved)
# ---------------------------------------------------------------------------
def _build(data):
    pytest.importorskip("gurobipy")
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    return cfg, ctx


def _rows(ctx):
    return {row.ConstrName: row for row in ctx.model.getConstrs()}


def _row(ctx, name):
    """(coefficients by variable name, right-hand side, sense) of the linear row ``name``."""
    constr = ctx.model.getConstrByName(name)
    assert constr is not None, f"row {name} is not built"
    expr = ctx.model.getRow(constr)
    coefficients = {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}
    return coefficients, constr.RHS, constr.Sense


def _size(ctx):
    model = ctx.model
    return (model.NumVars, model.NumBinVars, model.NumConstrs, model.NumGenConstrs,
            model.NumQConstrs, model.NumNZs)


def test_an_ineligible_pair_has_upper_bound_zero():
    eligible = [[True, False], [True, True], [True, True]]
    cfg, ctx = _build(_gauss(M=2, eligible=eligible))
    for k in range(cfg.T):
        assert ctx.x[0, 1, k].UB == 1.0
        assert ctx.x[0, 2, k].UB == 0.0                       # vehicle 0 may not serve mission 2
        assert ctx.x[0, 0, k].UB == 1.0                       # the depot stays open
        assert ctx.x[1, 2, k].UB == 1.0


def test_a_cell_without_repair_has_no_repair_binary_and_no_z():
    flags = [[True, False]] * F
    cfg, ctx = _build(_gauss(allow_repair=flags))
    for i in range(F):
        for k in range(cfg.T):
            assert (i, 0, k) in ctx.m_rep and (i, 1, k) not in ctx.m_rep
            assert (i, 0, k) in ctx.z_var and (i, 1, k) not in ctx.z_var
    rows = _rows(ctx)
    assert "mu_repair_0_0_0" in rows and "mu_repair_0_1_0" not in rows
    assert "z_0_0_0" in rows and "z_0_1_0" not in rows
    coefficients, _, _ = _row(ctx, "depot_0_1_1")             # reads x^r and x_0 only
    assert set(coefficients) == {ctx.r_rep[0, 1, 1].VarName, ctx.x[0, 0, 1].VarName}


def test_a_cell_without_replacement_has_no_replacement_binary():
    flags = [[True, False]] * F
    cfg, ctx = _build(_gauss(allow_replacement=flags))
    for i in range(F):
        for k in range(cfg.T):
            assert (i, 0, k) in ctx.r_rep and (i, 1, k) not in ctx.r_rep
            assert (i, 1, k) in ctx.m_rep
    rows = _rows(ctx)
    assert "mu_repl_lb_0_0_0" in rows and "mu_repl_lb_0_1_0" not in rows
    assert "v_repl_ub_0_0_0" in rows and "v_repl_ub_0_1_0" not in rows
    coefficients, _, _ = _row(ctx, "depot_0_1_1")             # reads x^m and x_0 only
    assert set(coefficients) == {ctx.m_rep[0, 1, 1].VarName, ctx.x[0, 0, 1].VarName}
    # the replacement cost is paid only where x^r exists
    objective = ctx.model.getObjective()
    names = {objective.getVar(t).VarName for t in range(objective.size())}
    assert ctx.r_rep[0, 0, 1].VarName in names and len(ctx.r_rep) == F * 1 * cfg.T


def test_no_replacement_anywhere_gives_no_replacement_variables():
    cfg, ctx = _build(_gauss(allow_replacement=False))
    assert ctx.r_rep is None
    assert len(ctx.m_rep) == F * L * cfg.T


def test_a_cell_with_neither_flag_has_no_depot_row():
    flags = [[True, False]] * F
    cfg, ctx = _build(_gauss(allow_repair=flags, allow_replacement=flags))
    rows = _rows(ctx)
    assert "depot_0_0_0" in rows and "depot_0_1_0" not in rows
    assert (0, 1, 0) not in ctx.m_rep and (0, 1, 0) not in ctx.z_var
    assert ctx.r_rep is not None and (0, 1, 0) not in ctx.r_rep


def test_the_selector_row_leaves_the_binaries_that_are_not_built():
    flags = [[True, False]] * F
    cfg, ctx = _build(_gauss(encoding="indicator", allow_repair=flags))
    coefficients, rhs, _ = _row(ctx, "sel_0_1_1")
    assert set(coefficients) == {ctx.nb[0, 1, 1].VarName, ctx.r_rep[0, 1, 1].VarName}
    assert rhs == 1.0
    both = [[True, True]] * F
    cfg, ctx = _build(_gauss(encoding="indicator", allow_repair=False, allow_replacement=both))
    coefficients, _, _ = _row(ctx, "sel_0_1_1")
    assert set(coefficients) == {ctx.nb[0, 1, 1].VarName, ctx.r_rep[0, 1, 1].VarName}
    cfg, ctx = _build(_gauss(encoding="indicator", allow_replacement=False))
    coefficients, _, _ = _row(ctx, "sel_0_1_1")
    assert set(coefficients) == {ctx.nb[0, 1, 1].VarName, ctx.m_rep[0, 1, 1].VarName}


def _mission_coefficient(ctx, name, k=K):
    """(coefficient of x[0, 1, k] in the row ``name``, right-hand side)."""
    coefficients, rhs, sense = _row(ctx, name)
    assert sense == ">"
    return coefficients[ctx.x[0, 1, k].VarName], rhs


def test_the_off_mission_increment_is_in_the_no_intervention_row():
    # day increment: x mu_inc + (1 - x) mu_off, so the row has the coefficient -(mu_inc - mu_off)
    # on x and the right-hand side mu_off (the row is s - s_prev - ... >= mu_off)
    _, ctx = _build(_gauss(mu_off=0.02, v_off=0.00004))
    assert _mission_coefficient(ctx, f"mu_carry_0_0_{K}") == pytest.approx((-0.03, 0.02))
    assert _mission_coefficient(ctx, f"v_carry_0_0_{K}") == pytest.approx((-0.00006, 0.00004))
    _, ctx = _build(_gauss())
    assert _mission_coefficient(ctx, f"mu_carry_0_0_{K}") == pytest.approx((-0.05, 0.0))
    assert _mission_coefficient(ctx, f"v_carry_0_0_{K}") == pytest.approx((-0.0001, 0.0))


def test_the_off_mission_value_of_one_cell_reaches_that_cell_only():
    mu_off = [[0.02, 0.0]] * F
    _, ctx = _build(_gauss(mu_off=mu_off, v_off=0.0))
    assert _mission_coefficient(ctx, f"mu_carry_0_0_{K}")[1] == pytest.approx(0.02)
    assert _mission_coefficient(ctx, f"mu_carry_0_1_{K}") == pytest.approx((-0.05, 0.0))


def test_the_off_mission_profile_follows_the_phase_lookup():
    # operating days 2 and 3 (indices 1 and 2) take different values; day 1 is transitory
    profile = [[[0.01, 0.02], [0.0, 0.0]]] * F                    # (F, L, H2), cell (0, 0): 0.01, 0.02
    _, ctx = _build(_gauss(mu_off=profile, v_off=0.0))
    assert _mission_coefficient(ctx, "mu_carry_0_0_1")[1] == pytest.approx(0.01)
    assert _mission_coefficient(ctx, "mu_carry_0_0_2", 2)[1] == pytest.approx(0.02)


def test_a_wiener_variance_row_has_no_off_mission_term():
    _, ctx = _build(_wiener(mu_off=0.02))
    # the mean row has the off term
    assert _mission_coefficient(ctx, f"mu_carry_0_0_{K}") == pytest.approx((-0.03, 0.02))
    # the variance row: sigma^2 on the mission days only, right-hand side 0
    coefficient, rhs = _mission_coefficient(ctx, f"v_carry_0_0_{K}")
    assert coefficient == pytest.approx(-0.05 ** 2)
    assert rhs == 0.0


def test_a_hoeffding_budget_takes_the_square_of_the_off_mission_support():
    _, ctx = _build(_rainflow("hoeffding", mu_off=0.02, support_off=0.03))
    assert _mission_coefficient(ctx, f"R_carry_0_0_{K}") == pytest.approx(
        (-(0.05 ** 2 - 0.03 ** 2), 0.03 ** 2))


def test_a_chernoff_quantity_takes_the_off_mission_cgf():
    _, ctx = _build(_rainflow("chernoff", mu_off=0.02, cgf_off=0.12))
    assert _mission_coefficient(ctx, f"K_carry_0_0_{K}") == pytest.approx((-(0.3 - 0.12), 0.12))
    assert _mission_coefficient(ctx, f"mu_carry_0_0_{K}") == pytest.approx((-0.03, 0.02))


def test_a_gamma_cell_takes_the_off_mission_rate_into_beta_star():
    cfg, ctx = _build(_gamma(mu_off=0.02, gamma_beta_off=3.0))
    extras = ctx.extras["gamma"]
    assert extras["beta_star"][0, 0] == 3.0
    assert extras["cap"][0, 0] == pytest.approx(gamma.mean_cap(3.0, 1.0, 0.1))
    cfg, ctx = _build(_gamma(gamma_beta_off=1.0))                  # mu_off = 0: the rate is unused
    assert ctx.extras["gamma"]["beta_star"][0, 0] == 20.0


@pytest.mark.parametrize("data", [
    _gauss(), _gauss(encoding="indicator", repair_model="ard1"), _gamma(),
    _wiener(repair_model="ard1"), _rainflow("cantelli"), _rainflow("hoeffding", repair_model="ard1"),
    _rainflow("chernoff", encoding="indicator"), _gauss(allow_replacement=False),
], ids=["gaussian", "gaussian-indicator-ard1", "gamma", "wiener-ard1", "cantelli",
        "hoeffding-ard1", "chernoff-indicator", "gaussian-no-replacement"])
def test_a_version_1_0_input_builds_the_same_model(data):
    """The new keys at their defaults (all true, zero off-mission profiles) change nothing."""
    explicit = dict(data, eligible=True, allow_repair=True, mu_off=0.0, v_off=0.0)
    explicit.setdefault("allow_replacement", True)
    _, plain = _build(data)
    _, spelled = _build(explicit)
    assert _size(plain) == _size(spelled)
    assert {v.VarName for v in plain.model.getVars()} == {v.VarName for v in spelled.model.getVars()}
    assert set(_rows(plain)) == set(_rows(spelled))


def test_a_version_1_0_input_has_every_binary_and_every_row():
    cfg, ctx = _build(_gauss())
    assert len(ctx.m_rep) == F * L * cfg.T and len(ctx.r_rep) == F * L * cfg.T
    assert all(ctx.x[i, j, k].UB == 1.0 for i in range(F) for j in range(2) for k in range(cfg.T))
    coefficients, rhs, _ = _row(ctx, "depot_0_1_1")
    assert set(coefficients) == {ctx.m_rep[0, 1, 1].VarName, ctx.r_rep[0, 1, 1].VarName,
                                 ctx.x[0, 0, 1].VarName}
