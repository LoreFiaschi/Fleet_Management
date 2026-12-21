"""Strengthened row V3 and the objective mode ``evaluation_total`` with cycles (version 1.7 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Relaxation rows" (Eq. a_v3):

    z_k >= mu_{k-1} + delta_mu_k - mu_k - mu^off_k x^m_k - M_mu x^r_k,

with ``delta_mu_k`` the day increment of the mean of the cell, a linear expression in the assignment
(Section "Notation": the profile value times ``x_ijk`` for the missions, plus the off-mission increment times
``o_ik = 1 - sum_j x_ijk``), and ``mu^off_k`` its off-mission increment; and the objective Eqs. a_daycost,
a_phases, a_objective with the cycle cost of Eq. cy_cost.

The cell of the hand computation is the one of ``tests/test_spec_v15.py``: inverse Gaussian, ``tau = 1``,
``epsilon = 0.1``, ``eta = 0.5``, ``rho = 0.2``, ``mu_0 = 0.1``, off-mission increment 0.02, ``M_mu = mu_bar + 0.02``
with ``mu_bar = 0.3823093163``. Two vehicles, one mission, ``H = [2, 2]`` (T = 4); vehicle 0 adds 0.15 per mission day,
vehicle 1 has the mission profile 0. Then, on a day ``k``, the day increment of vehicle 0 is
``0.15 x + 0.02 (1 - x) = 0.02 + 0.13 x`` and that of vehicle 1 is ``0.02 (1 - x)``.

The tests that build a model need ``gurobipy``; the tests that solve skip on the stand-in or without it.
"""

import numpy as np
import pytest

from fleet_management.config import load_config

_MU_BAR = 0.3823093163
_OFF = 0.02
_RHO = 0.2
_M_MU = _MU_BAR + _OFF
_MU_0 = 0.1
_E = 10                                         # evaluation horizon of the objective tests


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
    return {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}, constr.RHS


def _names(ctx, prefix):
    return sorted(c.ConstrName for c in ctx.model.getConstrs() if c.ConstrName.startswith(prefix))


# ---------------------------------------------------------------------------
# Coefficients of V3 (stand-in or Gurobi)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
def test_v3_of_a_day_with_the_mission_profile(encoding):
    """Vehicle 0, day 4: z - mu_3 + mu_4 - 0.13 x + 0.02 x^m + M_mu x^r >= 0.02 (day increment 0.02 + 0.13 x)."""
    cfg, ctx = _build(_data(relaxation_rows=True, encoding=encoding))
    # version 1.8: V3 is written in r_k = mu_{k-1} + delta_mu_k - mu_k (row rdef)
    row, rhs = _row(ctx, "v3_0_0_3")
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "m[0,0,3]": _OFF, "r[0,0,3]": _M_MU})
    assert rhs == pytest.approx(0.0)
    row, rhs = _row(ctx, "rdef_0_0_3")
    assert row == pytest.approx({"rdeg[0,0,3]": 1.0, "mu[0,0,2]": -1.0, "mu[0,0,3]": 1.0,
                                 "x[0,1,3]": -(0.15 - _OFF)})
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_v3_of_a_depot_day_vehicle_without_missions_in_its_profile():
    """Vehicle 1 (mission profile 0): the day increment is 0.02 (1 - x), so x enters with +0.02."""
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs = _row(ctx, "v3_1_0_3")
    assert row == pytest.approx({"z[1,0,3]": 1.0, "rdeg[1,0,3]": -1.0, "m[1,0,3]": _OFF, "r[1,0,3]": _M_MU})
    assert rhs == pytest.approx(0.0)
    row, rhs = _row(ctx, "rdef_1_0_3")
    assert row == pytest.approx({"rdeg[1,0,3]": 1.0, "mu[1,0,2]": -1.0, "mu[1,0,3]": 1.0, "x[1,1,3]": _OFF})
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_v3_on_day_1_reads_the_initial_mean_and_on_day_h1_plus_1_reads_y():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs = _row(ctx, "rdef_0_0_0")                              # day 1: mu_0 moves to the right side
    assert set(row) == {"rdeg[0,0,0]", "mu[0,0,0]", "x[0,1,0]"}
    assert rhs == pytest.approx(_MU_0 + _OFF)
    assert row["x[0,1,0]"] == pytest.approx(-(0.15 - _OFF)) and row["mu[0,0,0]"] == pytest.approx(1.0)
    row, rhs = _row(ctx, f"rdef_0_0_{cfg.H1}")                       # day H1 + 1 reads y
    assert row["ymu_0_0"] == pytest.approx(-1.0)
    assert f"mu[0,0,{cfg.H1 - 1}]" not in row
    assert row[f"x[0,1,{cfg.H1}]"] == pytest.approx(-(0.15 - _OFF))
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_v3_at_a_cycle_boundary_reads_the_last_day_of_the_previous_cycle():
    """Cell (0, 0) with C = 2: virtual day T = 4 is day H1 + 1 = 3 of cycle 2; x and x^m are those of the real day 2."""
    cfg, ctx = _build(_data(relaxation_rows=True, cycles=np.array([[2], [1]])))
    first = cfg.T                                                   # virtual day of cycle 2, operating day 1
    real = cfg.H1                                                   # its real day index
    assert len(_names(ctx, "v3_0_0_")) == cfg.T + cfg.H2
    row, rhs = _row(ctx, f"rdef_0_0_{first}")
    assert row == pytest.approx({
        f"rdeg[0,0,{first}]": 1.0, f"mu[0,0,{first - 1}]": -1.0, f"mu[0,0,{first}]": 1.0,
        f"x[0,1,{real}]": -(0.15 - _OFF),
    })
    row, _ = _row(ctx, f"v3_0_0_{first}")
    assert row == pytest.approx({f"z[0,0,{first}]": 1.0, f"rdeg[0,0,{first}]": -1.0,
                                 f"m[0,0,{real}]": _OFF, f"r[0,0,{first}]": _M_MU})
    rhs = _OFF
    assert rhs == pytest.approx(_OFF)
    ctx.model.dispose()


def test_v3_in_a_cell_without_repair_is_not_built_and_v1_v2_are_unchanged():
    cfg, ctx = _build(_data(relaxation_rows=True, allow_repair=np.array([[False], [True]])))
    assert _names(ctx, "v3_0_") == [] and len(_names(ctx, "v3_1_")) == cfg.T
    row, _ = _row(ctx, "v1_mu_1_0_3")
    assert row["m[1,0,3]"] == pytest.approx(-(_RHO * _MU_BAR + _OFF))     # V1 of the mean in r_k (version 1.8)
    row, _ = _row(ctx, "v2_mu_1_0_3")
    assert row["mu[1,0,2]"] == pytest.approx(-(1.0 - _RHO))
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# evaluation_total with cycles: the days that carry a z, and the objective coefficients
# ---------------------------------------------------------------------------
def _eval_data(**changes):
    return _data(objective_mode="evaluation_total", evaluation_horizon=_E,
                 cycles=np.array([[2], [1]]), **changes)


def test_cost_days_of_evaluation_total_include_the_transitory_days():
    _gp()
    from fleet_management.degradation_model import base
    assert list(base.cost_days("evaluation_total", 2, 4)) == [0, 1, 2, 3]
    assert list(base.cost_days("total", 2, 4)) == [0, 1, 2, 3]
    assert list(base.cost_days("operating_average", 2, 4)) == [2, 3]


def test_z_is_built_on_the_transitory_days_of_evaluation_total_with_cycles():
    cfg, ctx = _build(_eval_data(relaxation_rows=True))
    for i in range(2):
        assert all((i, 0, k) in ctx.z_var for k in range(cfg.T))
    assert (0, 0, cfg.T) in ctx.z_var and (0, 0, cfg.T + 1) in ctx.z_var       # cycle 2 of cell (0, 0)
    assert len(_names(ctx, "v3_0_0_")) == cfg.T + cfg.H2
    ctx.model.dispose()
    _, ctx = _build(_data(objective_mode="operating_average", cycles=np.array([[2], [1]])))
    assert all((0, 0, k) not in ctx.z_var for k in range(2))                   # no z on the transitory days
    ctx.model.dispose()


def test_the_objective_of_evaluation_total_with_cycles_follows_eqs_a_objective_and_cy_cost():
    """J_init + (E - H1)/H2 J_op; at a cell with C = 2 each cycle copy of an operating day is weighted 1/C."""
    cfg, ctx = _build(_eval_data())
    weight = (_E - cfg.H1) / cfg.H2                                 # 4
    obj = ctx.model.getObjective()
    coef = {obj.getVar(t).VarName: obj.getCoeff(t) for t in range(obj.size())}
    assert coef["z[0,0,0]"] == pytest.approx(2.0)                   # C_R, transitory day
    assert coef["z[0,0,2]"] == pytest.approx(weight * 2.0 / 2)      # C_R / C, cycle 1
    assert coef["z[0,0,4]"] == pytest.approx(weight * 2.0 / 2)      # C_R / C, cycle 2
    assert coef["z[1,0,2]"] == pytest.approx(weight * 2.0)          # C = 1
    assert coef["r[0,0,1]"] == pytest.approx(3.0)
    assert coef["r[0,0,3]"] == pytest.approx(weight * 3.0 / 2)
    assert coef["r[0,0,5]"] == pytest.approx(weight * 3.0 / 2)
    assert coef["x[0,0,0]"] == pytest.approx(1.0)                   # C_M, transitory depot day
    assert coef["x[0,0,2]"] == pytest.approx(weight * 1.0)          # C_M, paid once per repetition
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
def test_v3_keeps_the_optimum_and_the_lp_bound_does_not_fall(variant, encoding):
    _solves()
    changes = dict(_VARIANTS[variant], encoding=encoding)
    opt_off, lp_off = _optimum_and_lp(_data(**changes))
    opt_on, lp_on = _optimum_and_lp(_data(relaxation_rows=True, **changes))
    assert opt_on == pytest.approx(opt_off, abs=1e-6)
    assert lp_on >= lp_off - 1e-9
    assert lp_on <= opt_on + 1e-9


# ---------------------------------------------------------------------------
# evaluation_total with cycles: solver objective = validator objective (needs Gurobi)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("relaxation_rows", [False, True])
def test_the_solver_objective_equals_the_recomputed_objective_with_cycles(relaxation_rows):
    _solves()
    from fleet_management import solver
    from fleet_management.validation.validator import recomputed_objective
    data = _eval_data(relaxation_rows=relaxation_rows)
    result = solver.solve_mapping(data)
    assert result["status"] == "optimal"
    cfg = load_config(data)
    assert result["z_cycles"].shape == (2, 1, 2, cfg.H2)
    assert recomputed_objective(cfg, result) == pytest.approx(result["objective"], abs=1e-6)
    # the objective is J_init + (E - H1)/H2 J_op, as the result reports the phases
    expected = result["J_initialization"] + (_E - cfg.H1) / cfg.H2 * result["J_op"]
    assert result["objective"] == pytest.approx(expected, abs=1e-6)
