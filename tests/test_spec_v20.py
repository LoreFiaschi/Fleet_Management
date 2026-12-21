"""Run option ``mean_dynamics`` (version 2.0 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Removal form of the mean", Eqs. a_rm_state,
a_rm_bounds and a_rm_cost:

    mu_k >= mu_{k-1} + delta_mu_k - w_k - v_k,
    w_k <= M^m_mu x^m_k,  w_k <= rho (mu_{k-1} - g_{k-1}) + mu^off_k,  v_k <= M_mu x^r_k,
    z_k >= w_k - mu^off_k x^m_k          (with v3_offmission = "max": z_k >= w_k - mu^off_hat),

which replace, for the mean of a cell with z and repair, the carry row, the repair row, V1, V2, V3 and r_k.

The cell is the one of ``tests/test_spec_v18.py``: off-mission increment 0.02, ``rho = 0.2``, ``mu_0 = 0.1``,
``M_mu = 0.3823093163 + 0.02``; vehicle 0 adds 0.15 per mission day.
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


def _data_ge(**changes) -> dict:
    """Every mission increment is at least the off-mission increment (the condition of the LP-bound claim)."""
    return _data(mu=[[[[0.15, 0.15]]], [[[0.05, 0.05]]]], **changes)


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
# The option
# ---------------------------------------------------------------------------
def test_the_default_is_rows():
    assert load_config(_data()).options["mean_dynamics"] == "rows"


@pytest.mark.parametrize("value", ["rows", "removal"])
def test_the_values_are_accepted(value):
    assert load_config(_data(mean_dynamics=value)).options["mean_dynamics"] == value


@pytest.mark.parametrize("value", ["Removal", "none", 1, True, None])
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="mean_dynamics"):
        load_config(_data(mean_dynamics=value))


# ---------------------------------------------------------------------------
# The default builds what version 1.9 builds
# ---------------------------------------------------------------------------
def test_rows_builds_no_removal_variable_or_row():
    cfg, ctx = _build(_data(relaxation_rows=True))
    assert _names(ctx, "rm_") == [] and ctx.model.getVarByName("rmw[0,0,3]") is None
    assert len(_names(ctx, "mu_carry_")) + len(_names(ctx, "v1_mu_")) > 0
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# The variables and the rows
# ---------------------------------------------------------------------------
def test_w_and_v_are_nonnegative_and_built_per_cell_and_day():
    # v is built only where replacement is allowed (read as 0 elsewhere)
    cfg, ctx = _build(_data(mean_dynamics="removal", allow_replacement=True))
    for name in ("rmw[0,0,3]", "rmv[0,0,3]"):
        var = ctx.model.getVarByName(name)
        assert var is not None and var.LB == 0.0 and var.UB == float("inf")
    assert len(_names(ctx, "rm_state_")) == 2 * cfg.T
    assert len(_names(ctx, "rm_z_")) == 2 * cfg.T
    ctx.model.dispose()


@pytest.mark.parametrize("relaxation_rows", [False, True])
def test_the_replaced_rows_are_absent_and_the_kept_rows_are_built(relaxation_rows):
    cfg, ctx = _build(_data(mean_dynamics="removal", relaxation_rows=relaxation_rows))
    for prefix in ("mu_carry_", "mu_repair_", "v1_mu_", "v2_mu_", "v3_", "rdef_"):
        assert _names(ctx, prefix) == [], prefix
    assert ctx.model.getVarByName("rdeg[0,0,3]") is None
    assert _row(ctx, "mu_repl_lb_0_0_3")[2] == ">" and _row(ctx, "mu_repl_ub_0_0_3")[2] == "<"
    assert _row(ctx, "z_0_0_3")[2] == ">"                      # Eq. a_z stays
    ctx.model.dispose()


def test_the_state_bounds_and_cost_rows_on_a_day_with_the_mission_profile():
    cfg, ctx = _build(_data(mean_dynamics="removal"))
    row, rhs, sense = _row(ctx, "rm_state_0_0_3")
    assert sense == ">" and rhs == pytest.approx(_OFF)
    assert row == pytest.approx({"mu[0,0,3]": 1.0, "mu[0,0,2]": -1.0, "rmw[0,0,3]": 1.0, "rmv[0,0,3]": 1.0,
                                 "x[0,1,3]": -(0.15 - _OFF)})
    row, rhs, sense = _row(ctx, "rm_wm_0_0_3")
    assert sense == "<" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"rmw[0,0,3]": 1.0, "m[0,0,3]": -_M_REPAIR})
    row, rhs, sense = _row(ctx, "rm_wr_0_0_3")
    assert sense == "<" and rhs == pytest.approx(_OFF)
    assert row == pytest.approx({"rmw[0,0,3]": 1.0, "mu[0,0,2]": -_RHO})
    row, rhs, sense = _row(ctx, "rm_v_0_0_3")
    assert sense == "<" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"rmv[0,0,3]": 1.0, "r[0,0,3]": -_M_MU})
    row, rhs, sense = _row(ctx, "rm_z_0_0_3")
    assert sense == ">" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rmw[0,0,3]": -1.0, "m[0,0,3]": _OFF})
    ctx.model.dispose()


def test_day_1_reads_the_initial_values():
    cfg, ctx = _build(_data(mean_dynamics="removal"))
    row, rhs, _ = _row(ctx, "rm_state_0_0_0")
    assert set(row) == {"mu[0,0,0]", "rmw[0,0,0]", "rmv[0,0,0]", "x[0,1,0]"}
    assert rhs == pytest.approx(_MU_0 + _OFF)
    row, rhs, _ = _row(ctx, "rm_wr_0_0_0")
    assert row == pytest.approx({"rmw[0,0,0]": 1.0}) and rhs == pytest.approx(_RHO * _MU_0 + _OFF)
    ctx.model.dispose()


def test_day_h1_plus_1_reads_the_start_of_the_repetition():
    cfg, ctx = _build(_data(mean_dynamics="removal"))
    row, rhs, _ = _row(ctx, f"rm_state_0_0_{cfg.H1}")
    assert row["ymu_0_0"] == pytest.approx(-1.0) and f"mu[0,0,{cfg.H1 - 1}]" not in row
    assert rhs == pytest.approx(_OFF)
    row, _, _ = _row(ctx, f"rm_wr_0_0_{cfg.H1}")
    assert row == pytest.approx({f"rmw[0,0,{cfg.H1}]": 1.0, "ymu_0_0": -_RHO})
    ctx.model.dispose()


def test_a_cycle_boundary_reads_the_last_day_of_the_previous_cycle_and_the_real_binaries():
    cfg, ctx = _build(_data(mean_dynamics="removal", cycles=np.array([[2], [1]])))
    first, real = cfg.T, cfg.H1
    row, rhs, _ = _row(ctx, f"rm_state_0_0_{first}")
    assert row == pytest.approx({f"mu[0,0,{first}]": 1.0, f"mu[0,0,{first - 1}]": -1.0,
                                 f"rmw[0,0,{first}]": 1.0, f"rmv[0,0,{first}]": 1.0,
                                 f"x[0,1,{real}]": -(0.15 - _OFF)})
    assert rhs == pytest.approx(_OFF)
    row, _, _ = _row(ctx, f"rm_wm_0_0_{first}")
    assert row == pytest.approx({f"rmw[0,0,{first}]": 1.0, f"m[0,0,{real}]": -_M_REPAIR})
    row, _, _ = _row(ctx, f"rm_v_0_0_{first}")
    assert row == pytest.approx({f"rmv[0,0,{first}]": 1.0, f"r[0,0,{first}]": -_M_MU})
    row, _, _ = _row(ctx, f"rm_z_0_0_{first}")
    assert row == pytest.approx({f"z[0,0,{first}]": 1.0, f"rmw[0,0,{first}]": -1.0, f"m[0,0,{real}]": _OFF})
    assert len(_names(ctx, "rm_state_0_0_")) == cfg.T + cfg.H2
    ctx.model.dispose()


def test_ard1_reads_the_anchor_in_the_bound_and_keeps_the_anchor_rows():
    cfg, ctx = _build(_data(mean_dynamics="removal", repair_model="ard1"))
    row, rhs, sense = _row(ctx, "rm_wr_0_0_3")
    assert sense == "<" and rhs == pytest.approx(_OFF)
    assert row == pytest.approx({"rmw[0,0,3]": 1.0, "mu[0,0,2]": -_RHO, "gmu[0,0,2]": _RHO})
    assert _row(ctx, "gmu_set_lb_0_0_3")[2] == "<" and _row(ctx, "gmu_keep_lb_0_0_3")[2] == "<"
    row, _, _ = _row(ctx, f"rm_wr_0_0_{cfg.H1}")
    assert "yg" + "mu_0_0" in row and row["ygmu_0_0"] == pytest.approx(_RHO)
    ctx.model.dispose()


def test_v3_offmission_max_uses_the_largest_off_mission_increment():
    cfg, ctx = _build(_data(mean_dynamics="removal", v3_offmission="max"))
    row, rhs, sense = _row(ctx, "rm_z_0_0_3")
    assert sense == ">" and rhs == pytest.approx(-_OFF)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rmw[0,0,3]": -1.0})
    ctx.model.dispose()


def test_no_v_where_replacement_is_not_allowed():
    cfg, ctx = _build(_data(mean_dynamics="removal", allow_replacement=False))
    assert ctx.model.getVarByName("rmv[0,0,3]") is None and _names(ctx, "rm_v_") == []
    row, _, _ = _row(ctx, "rm_state_0_0_3")
    assert set(row) == {"mu[0,0,3]", "mu[0,0,2]", "rmw[0,0,3]", "x[0,1,3]"}
    ctx.model.dispose()


def test_no_removal_where_repair_is_not_allowed():
    cfg, ctx = _build(_data(mean_dynamics="removal", allow_repair=np.array([[False], [True]])))
    assert ctx.model.getVarByName("rmw[0,0,3]") is None
    assert ctx.model.getVarByName("rmw[1,0,3]") is not None
    assert _row(ctx, "mu_carry_0_0_3")[2] == ">"
    ctx.model.dispose()


def test_the_indicator_encoding_is_refused():
    _gp()
    with pytest.raises(ValueError, match="indicator"):
        _build(_data(mean_dynamics="removal", encoding="indicator"))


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


@pytest.mark.parametrize("v3_offmission", ["daily", "max"])
@pytest.mark.parametrize("relaxation_rows", [False, True])
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_removal_keeps_the_optimum(variant, relaxation_rows, v3_offmission):
    _solves()
    changes = dict(_VARIANTS[variant], relaxation_rows=relaxation_rows, v3_offmission=v3_offmission)
    opt_rows, _ = _optimum_and_lp(_data(**changes))
    opt_rm, lp_rm = _optimum_and_lp(_data(mean_dynamics="removal", **changes))
    assert opt_rm == pytest.approx(opt_rows, abs=1e-6)
    assert lp_rm <= opt_rm + 1e-9


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_removal_keeps_the_optimum_with_mission_increments_above_the_off_mission_one(variant):
    _solves()
    changes = dict(_VARIANTS[variant], relaxation_rows=True)
    opt_rows, _ = _optimum_and_lp(_data_ge(**changes))
    opt_rm, _ = _optimum_and_lp(_data_ge(mean_dynamics="removal", **changes))
    assert opt_rm == pytest.approx(opt_rows, abs=1e-6)


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_the_lp_bound_is_at_least_the_bound_of_the_relaxation_rows(variant):
    _solves()
    changes = dict(_VARIANTS[variant], relaxation_rows=True)
    _, lp_rows = _optimum_and_lp(_data_ge(**changes))
    _, lp_rm = _optimum_and_lp(_data_ge(mean_dynamics="removal", **changes))
    assert lp_rm >= lp_rows - 1e-6
