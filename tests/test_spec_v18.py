"""Removed degradation r_k in the rows V1 and V3 of the mean (version 1.8 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Relaxation rows", Eqs. a_rdef and a_v13r:

    r_k = mu_{k-1} + delta_mu_k - mu_k,
    r_k <= M^m_mu x^m_k + M_mu x^r_k   (V1 of the mean, big-M form),
    z_k >= r_k - mu^off_k x^m_k - M_mu x^r_k   (V3).

``r_k`` is a free variable, built at every cell and day where V3 is built; the rows have the same solutions
as Eqs. a_v1 and a_v3. The variable is named ``rdeg[i,l,k]`` (the name ``r`` is the replacement binary) and
its definition row ``rdef_i_l_k``.

The cell of the hand computation is the one of ``tests/test_spec_v17.py``: inverse Gaussian, ``tau = 1``,
``epsilon = 0.1``, ``eta = 0.5``, ``rho = 0.2``, ``mu_0 = 0.1``, off-mission increment 0.02,
``M_mu = mu_bar + 0.02`` with ``mu_bar = 0.3823093163``; two vehicles, one mission, ``H = [2, 2]`` (T = 4);
vehicle 0 adds 0.15 per mission day, vehicle 1 has the mission profile 0.

The tests that build a model need ``gurobipy``; the tests that solve skip on the stand-in or without it.
"""

import numpy as np
import pytest

from fleet_management.config import load_config

_MU_BAR = 0.3823093163
_OFF = 0.02
_RHO = 0.2
_M_MU = _MU_BAR + _OFF
_M_REPAIR = _RHO * _MU_BAR + _OFF               # M^m_mu = (1 - a) S_mu + delta_off
_MU_0 = 0.1
_E = 10


def _data(**changes) -> dict:
    data = {
        "F": 2, "M": 1, "H": [2, 2], "model": "inverse_gaussian", "repair_model": "ardinf",
        "tau": 1.0, "epsilon": 0.1, "rho": _RHO, "eta": 0.5,
        "mu_0": _MU_0, "replacement_mu": 0.05, "mu_off": _OFF,
        "mu": [[[[0.15, 0.15]]], [[[0.0, 0.0]]]],
        "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
        "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0,
    }
    data.update(changes)
    return data


def _gp():
    return pytest.importorskip("gurobipy")


def _solves():
    if getattr(_gp(), "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")


def _build(data):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    return cfg, ctx


def _row(ctx, name):
    constr = ctx.model.getConstrByName(name)
    assert constr is not None, f"row {name} is not built"
    expr = ctx.model.getRow(constr)
    return {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}, constr.RHS, constr.Sense


def _names(ctx, prefix):
    return sorted(c.ConstrName for c in ctx.model.getConstrs() if c.ConstrName.startswith(prefix))


# ---------------------------------------------------------------------------
# The variable and its definition (stand-in or Gurobi)
# ---------------------------------------------------------------------------
def test_r_is_a_free_variable_built_once_per_cell_and_day_where_v3_is_built():
    cfg, ctx = _build(_data(relaxation_rows=True))
    names = _names(ctx, "rdef_")
    assert names == sorted(f"rdef_{i}_0_{k}" for i in range(2) for k in range(cfg.T))
    assert names == [n.replace("v3_", "rdef_") for n in _names(ctx, "v3_")]
    var = ctx.model.getVarByName("rdeg[0,0,3]")
    assert var is not None and var.LB == float("-inf") and var.UB == float("inf")
    assert len(ctx.extras["removed"]) == 2 * cfg.T
    ctx.model.dispose()


def test_no_r_without_the_option():
    cfg, ctx = _build(_data())
    assert _names(ctx, "rdef_") == [] and ctx.model.getVarByName("rdeg[0,0,3]") is None
    ctx.model.dispose()


def test_rdef_coefficients_on_a_day_with_the_mission_profile():
    """Vehicle 0, day 4: r - mu_3 ... : r_4 = mu_3 + (0.02 + 0.13 x) - mu_4."""
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs, sense = _row(ctx, "rdef_0_0_3")
    assert sense == "="
    assert row == pytest.approx({"rdeg[0,0,3]": 1.0, "mu[0,0,2]": -1.0, "mu[0,0,3]": 1.0,
                                 "x[0,1,3]": -(0.15 - _OFF)})
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_rdef_on_day_1_reads_the_initial_mean_and_on_day_h1_plus_1_reads_y():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs, _ = _row(ctx, "rdef_0_0_0")
    assert set(row) == {"rdeg[0,0,0]", "mu[0,0,0]", "x[0,1,0]"}
    assert rhs == pytest.approx(_MU_0 + _OFF)
    row, rhs, _ = _row(ctx, f"rdef_0_0_{cfg.H1}")
    assert row["ymu_0_0"] == pytest.approx(-1.0) and f"mu[0,0,{cfg.H1 - 1}]" not in row
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_rdef_at_a_cycle_boundary_reads_the_last_day_of_the_previous_cycle():
    cfg, ctx = _build(_data(relaxation_rows=True, cycles=np.array([[2], [1]])))
    first, real = cfg.T, cfg.H1
    row, rhs, _ = _row(ctx, f"rdef_0_0_{first}")
    assert row == pytest.approx({f"rdeg[0,0,{first}]": 1.0, f"mu[0,0,{first - 1}]": -1.0,
                                 f"mu[0,0,{first}]": 1.0, f"x[0,1,{real}]": -(0.15 - _OFF)})
    assert rhs == pytest.approx(_OFF)
    assert len(_names(ctx, "rdef_0_0_")) == cfg.T + cfg.H2
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# V1 of the mean and V3 written in r
# ---------------------------------------------------------------------------
def test_v1_of_the_mean_and_v3_are_written_in_r():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs, sense = _row(ctx, "v1_mu_0_0_3")
    assert sense == "<" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"rdeg[0,0,3]": 1.0, "m[0,0,3]": -_M_REPAIR, "r[0,0,3]": -_M_MU})
    row, rhs, sense = _row(ctx, "v3_0_0_3")
    assert sense == ">" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "m[0,0,3]": _OFF, "r[0,0,3]": _M_MU})
    ctx.model.dispose()


def test_v1_of_the_mean_at_a_cell_without_v3_is_the_old_carry_form():
    cfg, ctx = _build(_data(relaxation_rows=True, C_R=0.0))
    assert _names(ctx, "rdef_") == [] and _names(ctx, "v3_") == []
    row, rhs, _ = _row(ctx, "v1_mu_0_0_3")
    assert row["mu[0,0,3]"] == pytest.approx(1.0) and row["mu[0,0,2]"] == pytest.approx(-1.0)
    assert row["m[0,0,3]"] == pytest.approx(_M_REPAIR)
    ctx.model.dispose()


def test_v1_of_a_variance_is_unchanged():
    data = {"F": 2, "M": 1, "H": [2, 2], "model": "gaussian", "repair_model": "ardinf", "tau": 1.0,
            "epsilon": 0.1, "rho": _RHO, "mu_0": 0.1, "mu": 0.05, "v": 0.0001, "mu_off": 0.03,
            "v_off": 0.0001, "C_M": 1.0, "C_R": 1.0, "C_rep": 1.0, "C_D": 0.0, "verbose": 0,
            "relaxation_rows": True}
    cfg, ctx = _build(data)
    row, _, _ = _row(ctx, "v1_v_0_0_3")
    assert row["v[0,0,3]"] == pytest.approx(1.0) and row["v[0,0,2]"] == pytest.approx(-1.0)
    assert "rdeg[0,0,3]" not in row
    assert "rdeg[0,0,3]" in _row(ctx, "v1_mu_0_0_3")[0]               # the mean of the same cell uses r
    ctx.model.dispose()


def test_the_indicator_form_builds_no_v1_and_only_v3_uses_r():
    cfg, ctx = _build(_data(relaxation_rows=True, encoding="indicator"))
    assert _names(ctx, "v1_") == []
    assert len(_names(ctx, "rdef_")) == 2 * cfg.T
    row, _, _ = _row(ctx, "v3_0_0_3")
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "m[0,0,3]": _OFF, "r[0,0,3]": _M_MU})
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# Validity and bound (needs Gurobi)
# ---------------------------------------------------------------------------
def _optimum_and_lp(data):
    cfg, ctx = _build(data)
    ctx.model.optimize()
    optimum = ctx.model.ObjVal
    try:
        lp = ctx.model.relax()
    except _gp().GurobiError as error:
        pytest.skip(f"Model.relax failed: {error}")
    lp.Params.OutputFlag = 0
    lp.optimize()
    value = lp.ObjVal
    ctx.model.dispose()
    return optimum, value


_VARIANTS = {
    "plain": {},
    "ard1": {"repair_model": "ard1"},
    "cycles": {"cycles": np.array([[2], [1]])},
    "cycles_ard1": {"repair_model": "ard1", "cycles": np.array([[3], [2]])},
    "evaluation_total_cycles": {"objective_mode": "evaluation_total", "evaluation_horizon": _E,
                                "cycles": np.array([[2], [1]])},
}


@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_r_keeps_the_optimum(variant, encoding):
    _solves()
    changes = dict(_VARIANTS[variant], encoding=encoding)
    opt_off, _ = _optimum_and_lp(_data(**changes))
    opt_on, lp_on = _optimum_and_lp(_data(relaxation_rows=True, **changes))
    assert opt_on == pytest.approx(opt_off, abs=1e-6)
    assert lp_on <= opt_on + 1e-9


def _old_form(monkeypatch):
    """Version 1.7: the rows V1 and V3 hold the expression itself, with no variable r_k and no row rdef."""
    from fleet_management.degradation_model import base

    def expression(ctx, i, l, k, mu_prev):
        return mu_prev + base.day_increment(ctx, i, l, k, "mu") - ctx.mu_var[i, l, k]

    monkeypatch.setattr(base, "removed_var", expression)


@pytest.mark.parametrize("variant", ["plain", "ard1", "cycles", "evaluation_total_cycles"])
def test_the_lp_bound_equals_the_bound_of_version_1_7(variant, monkeypatch):
    _solves()
    changes = dict(_VARIANTS[variant])
    _, lp_new = _optimum_and_lp(_data(relaxation_rows=True, **changes))
    _old_form(monkeypatch)
    _, lp_old = _optimum_and_lp(_data(relaxation_rows=True, **changes))
    assert lp_new == pytest.approx(lp_old, abs=1e-6)


def test_the_old_form_builds_no_variable_r(monkeypatch):
    _gp()
    _old_form(monkeypatch)
    cfg, ctx = _build(_data(relaxation_rows=True))
    assert _names(ctx, "rdef_") == [] and ctx.model.getVarByName("rdeg[0,0,3]") is None
    row, _, _ = _row(ctx, "v3_0_0_3")
    assert row["mu[0,0,2]"] == pytest.approx(-1.0) and row["mu[0,0,3]"] == pytest.approx(1.0)
    ctx.model.dispose()
