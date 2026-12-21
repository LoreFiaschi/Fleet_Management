"""Relaxation rows (version 1.5 of the specification).

Every expected outcome comes from spec/spec.tex: the run option ``relaxation_rows`` and the paragraph
"Relaxation rows" (Eqs. a_v1, a_v2, a_v3) after the natural ranges (Eq. a_mmu): ``S_s = M_s`` minus the
largest off-mission increment, ``M^m_s = (1 - a) S_s + delta_off``, the repair factor ``a`` of Eq. a_psi.

The cell of the hand computation: inverse Gaussian, ``eta = 0.5``, ``epsilon = 0.1``, ``tau = 1``, so the
mean cap is ``mu_bar = 0.3823093163`` (``tests/test_inverse_gaussian.py``); ``mu_0 = 0.1``, replacement
mean 0.05, off-mission increment 0.02, ``rho = 0.2``, ``ardinf``. Then ``a = 0.8``,
``S_mu = max(0.1, 0.05, mu_bar) = mu_bar``, ``M_mu = mu_bar + 0.02`` and
``M^m_mu = 0.2 mu_bar + 0.02``. Two vehicles, one mission, ``H = [2, 2]`` (T = 4).

The tests that build a model need ``gurobipy`` (the recording stand-in is enough); the tests that
solve skip on the stand-in.
"""

import numpy as np
import pytest

from fleet_management.config import base_range, load_config, natural_range

_MU_BAR = 0.3823093163
_OFF = 0.02
_RHO = 0.2
_A = 1.0 - _RHO
_M_MU = _MU_BAR + _OFF
_M_REPAIR = _RHO * _MU_BAR + _OFF               # (1 - a) S + delta_off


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
    return {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}


def _names(ctx, prefix):
    return sorted(c.ConstrName for c in ctx.model.getConstrs() if c.ConstrName.startswith(prefix))


# ---------------------------------------------------------------------------
# Option and ranges (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_run_option_defaults_to_false_and_is_checked():
    assert load_config(_data()).options["relaxation_rows"] is False
    assert load_config(_data(relaxation_rows=True)).options["relaxation_rows"] is True
    with pytest.raises(ValueError):
        load_config(_data(relaxation_rows="yes"))


def test_base_range_is_the_natural_range_without_the_off_mission_increment():
    cfg = load_config(_data())
    assert base_range(cfg, "mu")[0, 0] == pytest.approx(_MU_BAR)
    assert natural_range(cfg, "mu")[0, 0] == pytest.approx(_M_MU)
    assert np.isnan(base_range(cfg, "v")).all() and np.isnan(natural_range(cfg, "v")).all()


# ---------------------------------------------------------------------------
# Rows (stand-in or Gurobi)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
def test_no_relaxation_row_without_the_option(encoding):
    cfg, ctx = _build(_data(encoding=encoding))
    for prefix in ("v1_", "v2_", "v3_"):
        assert _names(ctx, prefix) == []
    if encoding == "bigm":
        row = _row(ctx, "mu_carry_0_0_1")
        assert row["m[0,0,1]"] == pytest.approx(_M_MU) and row["r[0,0,1]"] == pytest.approx(_M_MU)
        assert _M_MU == pytest.approx(cfg.range_mu[0, 0])
    ctx.model.dispose()


def test_v1_replaces_the_constant_on_the_repair_binary_in_the_big_m_form():
    cfg, ctx = _build(_data(relaxation_rows=True))
    assert _names(ctx, "mu_carry_") == []                           # V1 is the carry row
    assert len(_names(ctx, "v1_")) == 2 * cfg.T                     # two vehicles, every day
    row = _row(ctx, "v1_mu_0_0_1")                                  # version 1.8: V1 of the mean in r_k <= ...
    assert row["m[0,0,1]"] == pytest.approx(-_M_REPAIR)             # (1 - a) S + delta_off
    assert row["r[0,0,1]"] == pytest.approx(-_M_MU)                 # M_s on the replacement
    assert row["rdeg[0,0,1]"] == pytest.approx(1.0) and len(row) == 3
    ctx.model.dispose()


def test_v1_reads_y_on_day_h1_plus_1():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row = _row(ctx, f"rdef_0_0_{cfg.H1}")                           # index H1 is day H1 + 1 (r_k is defined once)
    assert "ymu_0_0" in row and row["ymu_0_0"] == pytest.approx(-1.0)
    ctx.model.dispose()


@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
def test_v2_and_v3_in_both_encodings(encoding):
    cfg, ctx = _build(_data(relaxation_rows=True, encoding=encoding))
    T = cfg.T
    assert len(_names(ctx, "v2_")) == 2 * T and len(_names(ctx, "v3_")) == 2 * T
    assert (len(_names(ctx, "v1_")) == 2 * T) == (encoding == "bigm")
    row = _row(ctx, "v2_mu_0_0_3")                                  # mu_3 >= a mu_2 - M x^r_3
    assert row["mu[0,0,3]"] == pytest.approx(1.0)
    assert row["mu[0,0,2]"] == pytest.approx(-_A)
    assert row["r[0,0,3]"] == pytest.approx(_M_MU)
    assert len(row) == 3
    row = _row(ctx, "v3_0_0_3")                                     # Eq. a_v13r (version 1.8), see test_spec_v18.py
    assert row["z[0,0,3]"] == pytest.approx(1.0) and row["rdeg[0,0,3]"] == pytest.approx(-1.0)
    assert row["r[0,0,3]"] == pytest.approx(_M_MU)
    assert row["m[0,0,3]"] == pytest.approx(_OFF)                   # mu^off x^m
    assert len(row) == 4
    row = _row(ctx, "rdef_0_0_3")                                   # Eq. a_rdef: day increment 0.02 + 0.13 x
    assert row["mu[0,0,2]"] == pytest.approx(-1.0) and row["mu[0,0,3]"] == pytest.approx(1.0)
    assert row["x[0,1,3]"] == pytest.approx(-(0.15 - _OFF))
    ctx.model.dispose()


def test_the_start_of_the_horizon_reads_the_initial_value_and_the_loop_reads_y():
    cfg, ctx = _build(_data(relaxation_rows=True))
    row = _row(ctx, f"v2_mu_0_0_{cfg.H1}")
    assert row["ymu_0_0"] == pytest.approx(-_A)
    row = _row(ctx, f"rdef_0_0_{cfg.H1}")
    assert row["ymu_0_0"] == pytest.approx(-1.0)
    row = _row(ctx, "v2_mu_0_0_0")                                  # day 1: the constant a mu_0 moves to the right side
    assert set(row) == {"mu[0,0,0]", "r[0,0,0]"}
    constr = ctx.model.getConstrByName("v2_mu_0_0_0")
    assert constr.RHS == pytest.approx(_A * 0.1)
    ctx.model.dispose()


def test_a_cell_without_repair_gets_no_relaxation_row_and_without_replacement_no_x_r_term():
    data = _data(relaxation_rows=True, allow_repair=np.array([[False], [True]]),
                 allow_replacement=np.array([[True], [False]]))
    cfg, ctx = _build(data)
    assert _names(ctx, "v1_mu_0_") == [] and _names(ctx, "v2_mu_0_") == [] and _names(ctx, "v3_0_") == []
    assert _names(ctx, "mu_carry_0_0_")                             # the carry row of the cell stays
    assert len(_names(ctx, "v2_mu_1_0_")) == cfg.T
    assert "r[1,0,1]" not in _row(ctx, "v2_mu_1_0_1")
    assert "r[1,0,1]" not in _row(ctx, "v3_1_0_1")
    ctx.model.dispose()


def test_a_cycle_chains_the_relaxation_rows():
    cfg, ctx = _build(_data(relaxation_rows=True, cycles=np.array([[2], [1]])))
    first_of_cycle_2 = cfg.T                                        # virtual day T reads the last day of cycle 1
    row = _row(ctx, f"v2_mu_0_0_{first_of_cycle_2}")
    assert f"mu[0,0,{first_of_cycle_2 - 1}]" in row
    assert f"r[0,0,{first_of_cycle_2}]" in row
    assert len(_names(ctx, "v2_mu_0_")) == cfg.T + cfg.H2
    row = _row(ctx, f"v1_mu_0_0_{first_of_cycle_2}")
    assert row[f"m[0,0,{cfg.H1}]"] == pytest.approx(-_M_REPAIR)      # x^m is shared: the real day
    ctx.model.dispose()


def test_the_option_adds_exactly_the_v2_and_v3_rows():
    _, off = _build(_data())
    _, on = _build(_data(relaxation_rows=True))
    assert len(on.model.getConstrs()) == len(off.model.getConstrs()) + 3 * 2 * 4   # V1 replaces the carry row; V2, V3 and the definition rdef of r_k (version 1.8)
    off.model.dispose()
    on.model.dispose()


# ---------------------------------------------------------------------------
# Validity (needs Gurobi)
# ---------------------------------------------------------------------------
def _optimum_and_lp(data):
    cfg, ctx = _build(data)
    ctx.model.optimize()
    optimum = ctx.model.ObjVal
    try:
        lp = ctx.model.relax()
    except _gp().GurobiError as error:                              # for example: no relaxation of general constraints
        pytest.skip(f"Model.relax failed: {error}")
    lp.Params.OutputFlag = 0
    lp.optimize()
    value = lp.ObjVal
    ctx.model.dispose()
    return optimum, value


@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
def test_the_optimum_is_unchanged_and_the_lp_bound_does_not_fall(encoding):
    _solves()
    opt_off, lp_off = _optimum_and_lp(_data(encoding=encoding))
    opt_on, lp_on = _optimum_and_lp(_data(encoding=encoding, relaxation_rows=True))
    assert opt_on == pytest.approx(opt_off, abs=1e-6)
    assert lp_on >= lp_off - 1e-9
    assert lp_on <= opt_on + 1e-9


def test_v1_of_a_variance_uses_the_squared_repair_factor():
    data = {"F": 2, "M": 1, "H": [2, 2], "model": "gaussian", "repair_model": "ardinf", "tau": 1.0,
            "epsilon": 0.1, "rho": _RHO, "mu_0": 0.1, "mu": 0.05, "v": 0.0001, "mu_off": 0.03,
            "v_off": 0.0001, "C_M": 1.0, "C_R": 1.0, "C_rep": 1.0, "C_D": 0.0, "verbose": 0,
            "relaxation_rows": True}
    cfg, ctx = _build(data)
    s_v, m_v = base_range(cfg, "v")[0, 0], natural_range(cfg, "v")[0, 0]
    assert m_v > s_v                                                # an off-mission increment of v
    row = _row(ctx, "v1_v_0_0_3")
    assert row["m[0,0,3]"] == pytest.approx((1.0 - _A ** 2) * s_v + (m_v - s_v))
    assert row["r[0,0,3]"] == pytest.approx(m_v)
    assert _row(ctx, "v2_v_0_0_3")["v[0,0,2]"] == pytest.approx(-_A ** 2)
    ctx.model.dispose()
