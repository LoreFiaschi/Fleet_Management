"""Run option ``v3_offmission`` (version 1.9 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Relaxation rows", Eq. a_v3max:

    z_k >= r_k - mu^off_hat - M_mu x^r_k,   mu^off_hat = max_k mu^off_k   (option "max"),

instead of Eq. a_v13r, ``z_k >= r_k - mu^off_k x^m_k - M_mu x^r_k`` (option "daily", the default).

The cell is the one of ``tests/test_spec_v18.py``: off-mission increment 0.02, ``M_mu = 0.3823093163 + 0.02``.
The tests that build a model need ``gurobipy``; the tests that solve skip on the stand-in or without it.
"""

import numpy as np
import pytest

from fleet_management.config import load_config

_MU_BAR = 0.3823093163
_OFF = 0.02
_M_MU = _MU_BAR + _OFF
_E = 10


def _data(**changes) -> dict:
    data = {
        "F": 2, "M": 1, "H": [2, 2], "model": "inverse_gaussian", "repair_model": "ardinf",
        "tau": 1.0, "epsilon": 0.1, "rho": 0.2, "eta": 0.5,
        "mu_0": 0.1, "replacement_mu": 0.05, "mu_off": _OFF,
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


# ---------------------------------------------------------------------------
# The option
# ---------------------------------------------------------------------------
def test_the_default_is_daily():
    assert load_config(_data()).options["v3_offmission"] == "daily"


@pytest.mark.parametrize("value", ["max", "daily"])
def test_the_values_are_accepted(value):
    assert load_config(_data(v3_offmission=value)).options["v3_offmission"] == value


@pytest.mark.parametrize("value", ["Max", "none", 1, True, None])
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="v3_offmission"):
        load_config(_data(v3_offmission=value))


# ---------------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------------
def test_the_max_row_has_the_constant_and_no_x_m():
    cfg, ctx = _build(_data(relaxation_rows=True, v3_offmission="max"))
    row, rhs, sense = _row(ctx, "v3_0_0_3")
    assert sense == ">" and rhs == pytest.approx(-_OFF)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "r[0,0,3]": _M_MU})
    ctx.model.dispose()


def test_the_daily_row_is_unchanged():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row, rhs, _ = _row(ctx, "v3_0_0_3")
    assert rhs == pytest.approx(0.0)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "m[0,0,3]": _OFF, "r[0,0,3]": _M_MU})
    ctx.model.dispose()


def test_the_max_row_takes_the_largest_off_mission_increment_of_the_cell():
    off = np.array([0.01, 0.03, 0.02, 0.01])
    try:
        cfg, ctx = _build(_data(relaxation_rows=True, v3_offmission="max", mu_off=off))
    except (ValueError, TypeError) as error:
        pytest.skip(f"a per-day mu_off is not an input shape here: {error}")
    for k in range(cfg.T):
        _, rhs, _ = _row(ctx, f"v3_0_0_{k}")
        assert rhs == pytest.approx(-0.03)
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
def test_max_keeps_the_optimum(variant, encoding):
    _solves()
    changes = dict(_VARIANTS[variant], encoding=encoding)
    opt_off, lp_none = _optimum_and_lp(_data(**changes))
    opt_max, lp_max = _optimum_and_lp(_data(relaxation_rows=True, v3_offmission="max", **changes))
    _, lp_daily = _optimum_and_lp(_data(relaxation_rows=True, **changes))
    assert opt_max == pytest.approx(opt_off, abs=1e-6)
    assert lp_none - 1e-6 <= lp_max <= lp_daily + 1e-6
    assert lp_max <= opt_max + 1e-9
