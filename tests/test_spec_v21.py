"""Run option ``v3_form`` (version 2.1 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Relaxation rows", Eq. a_v3drop:

    z_k >= mu_{k-1} - mu_k - M_mu x^r_k          (option "drop", no r_k; V1 of the mean as in Eq. a_v1),

instead of Eq. a_v13r, ``z_k >= r_k - mu^off_k x^m_k - M_mu x^r_k`` (option "plus", the default).
"drop" is not allowed with mean_dynamics = "removal".

The cell is the one of ``tests/test_spec_v18.py``: off-mission increment 0.02, ``M_mu = 0.3823093163 + 0.02``.
The tests that build a model need ``gurobipy``; the tests that solve skip on the stand-in or without it.
"""

import numpy as np
import pytest

from fleet_management.config import load_config

_MU_BAR = 0.3823093163
_OFF = 0.02
_RHO = 0.2
_M_MU = _MU_BAR + _OFF
_M_REPAIR = _RHO * _MU_BAR + _OFF               # M^m_mu = (1 - a) S_mu + delta_off, Eq. a_v1
_E = 10


def _data(**changes) -> dict:
    data = {
        "F": 2, "M": 1, "H": [2, 2], "model": "inverse_gaussian", "repair_model": "ardinf",
        "tau": 1.0, "epsilon": 0.1, "rho": _RHO, "eta": 0.5,
        "mu_0": 0.1, "replacement_mu": 0.05, "mu_off": _OFF,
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
def test_the_default_is_plus():
    assert load_config(_data()).options["v3_form"] == "plus"


@pytest.mark.parametrize("value", ["plus", "drop"])
def test_the_values_are_accepted(value):
    assert load_config(_data(v3_form=value)).options["v3_form"] == value


@pytest.mark.parametrize("value", ["Drop", "none", 1, True, None])
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="v3_form"):
        load_config(_data(v3_form=value))


def test_drop_with_the_removal_form_is_refused():
    with pytest.raises(ValueError, match="v3_form"):
        load_config(_data(v3_form="drop", mean_dynamics="removal"))


def test_plus_with_the_removal_form_is_accepted():
    cfg = load_config(_data(v3_form="plus", mean_dynamics="removal"))
    assert cfg.options["v3_form"] == "plus" and cfg.options["mean_dynamics"] == "removal"


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------
def test_the_drop_row_has_the_net_drop_and_no_x_m():
    cfg, ctx = _build(_data(relaxation_rows=True, v3_form="drop"))
    row, rhs, sense = _row(ctx, "v3_0_0_3")
    assert sense == ">" and rhs == pytest.approx(0.0)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "mu[0,0,3]": 1.0, "mu[0,0,2]": -1.0, "r[0,0,3]": _M_MU})
    ctx.model.dispose()


def test_the_drop_form_builds_no_r_k():
    cfg, ctx = _build(_data(relaxation_rows=True, v3_form="drop"))
    assert _names(ctx, "rdef_") == [] and ctx.model.getVarByName("rdeg[0,0,3]") is None
    ctx.model.dispose()


def test_v1_of_the_mean_keeps_the_form_of_the_carry_row_with_the_small_constant():
    cfg, ctx = _build(_data(relaxation_rows=True, v3_form="drop"))
    row, _, sense = _row(ctx, "v1_mu_0_0_3")
    assert sense == ">"
    assert row["m[0,0,3]"] == pytest.approx(_M_REPAIR) and row["r[0,0,3]"] == pytest.approx(_M_MU)
    assert row["mu[0,0,3]"] == pytest.approx(1.0) and row["mu[0,0,2]"] == pytest.approx(-1.0)
    ctx.model.dispose()


def test_plus_builds_r_k_as_before():
    cfg, ctx = _build(_data(relaxation_rows=True, v3_form="plus"))
    row, rhs, _ = _row(ctx, "v3_0_0_3")
    assert rhs == pytest.approx(0.0)
    assert row == pytest.approx({"z[0,0,3]": 1.0, "rdeg[0,0,3]": -1.0, "m[0,0,3]": _OFF, "r[0,0,3]": _M_MU})
    assert _names(ctx, "rdef_") != []
    ctx.model.dispose()


def test_without_the_relaxation_rows_the_option_changes_nothing():
    _, plus = _build(_data(v3_form="plus"))
    _, drop = _build(_data(v3_form="drop"))
    assert _names(plus, "v3_") == [] and _names(drop, "v3_") == []
    assert plus.model.NumConstrs == drop.model.NumConstrs and plus.model.NumVars == drop.model.NumVars
    plus.model.dispose()
    drop.model.dispose()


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


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_drop_keeps_the_optimum(variant):
    _solves()
    changes = _VARIANTS[variant]
    opt_off, _ = _optimum_and_lp(_data(**changes))
    opt_drop, lp_drop = _optimum_and_lp(_data(relaxation_rows=True, v3_form="drop", **changes))
    assert opt_drop == pytest.approx(opt_off, abs=1e-6)
    assert lp_drop <= opt_drop + 1e-9


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_the_lp_bound_of_drop_lies_between_none_and_plus(variant):
    _solves()
    changes = _VARIANTS[variant]
    _, lp_none = _optimum_and_lp(_data_ge(**changes))
    _, lp_drop = _optimum_and_lp(_data_ge(relaxation_rows=True, v3_form="drop", **changes))
    _, lp_plus = _optimum_and_lp(_data_ge(relaxation_rows=True, v3_form="plus", **changes))
    assert lp_none - 1e-6 <= lp_drop <= lp_plus + 1e-6
