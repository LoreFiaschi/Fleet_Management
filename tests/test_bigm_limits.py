"""Big-M constants near the limits of epsilon.

The natural range of the variance (and of ``R``) is the largest value that the reliability row of the cell
allows on a day, in the form that is built (spec, Eq. a_mmu): ``max over 0 <= mu <= side of the cap``.
It never exceeds the value of the exact row, ``c_2 tau^2 + c_1 tau`` (``V_max = tau^2 / kappa_G^2`` at a
Gaussian or Wiener cell, ``1.6e7 tau^2`` at ``epsilon = 0.4999``). A tangent row caps the variance at ``mu = 0``
below the exact row, by ``c_2 mu_r^2``; the ``pwl`` row, by ``c_2 (tau / (2 P))^2``.
Near the limit of epsilon (0.5 at Gaussian and Wiener cells, 1 at rainflow Cantelli, Hoeffding and
Bernstein cells) the input check warns.
The tests that build a model need ``gurobipy`` and skip without it.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.special import ndtri

from fleet_management import config
from fleet_management.config import load_config


def _base(model, **changes) -> dict:
    data = {
        "F": 2, "M": 1, "H": [1, 4], "model": model, "tau": 1.0, "rho": 0.5, "mu_0": 0.0,
        "mu": 0.05, "C_M": 1.0, "C_R": 0.0, "C_rep": 3.0, "C_D": 0.0, "allow_repair": False,
        "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0, "gurobi_params": {"DualReductions": 0},
    }
    data.update(changes)
    return data


def _data(kind, eps, impl="tangent", **changes) -> dict:
    """One small input per kind of cell: ``gaussian``, ``wiener``, ``cantelli``, ``hoeffding``, ``bernstein``."""
    if kind == "gaussian":
        data = _base("gaussian", v=1e-4)
    elif kind == "wiener":
        data = _base("wiener", sigma=0.01)
    elif kind == "cantelli":
        data = _base("rainflow", bound_method="cantelli", v=1e-4)
    elif kind == "hoeffding":
        data = _base("rainflow", bound_method="hoeffding", support=0.1)
    else:
        data = _base("rainflow", bound_method="bernstein", v=1e-4, support=0.1, support_0=0.1,
                     support_new=0.1)
    data.update(epsilon=eps, reliability_impl=impl, tangent_ref=0.5, pwl_points=8)
    data.update(changes)
    return data


def _ranges(data, tight):
    saved = config.TIGHT_RANGES
    config.TIGHT_RANGES = tight
    try:
        cfg = load_config(data)
    finally:
        config.TIGHT_RANGES = saved
    return cfg


_KINDS = ("gaussian", "wiener", "cantelli", "hoeffding", "bernstein")
_EPS = {"gaussian": 0.4, "wiener": 0.4, "cantelli": 0.3, "hoeffding": 0.3, "bernstein": 0.3}


# ---------------------------------------------------------------------------
# The constants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("impl", ["exact", "tangent", "pwl"])
def test_the_new_constant_is_never_larger_than_the_old_one(kind, impl):
    data = _data(kind, _EPS[kind], impl)
    old, new = _ranges(data, False), _ranges(data, True)
    for key in ("range_mu", "range_v", "range_R", "range_K"):
        a, b = getattr(old, key), getattr(new, key)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert (b[~np.isnan(b)] <= a[~np.isnan(a)] * (1.0 + 1e-12)).all()
    key = "range_R" if kind == "hoeffding" else "range_v"
    if impl == "exact":
        assert getattr(new, key)[0, 0] == pytest.approx(getattr(old, key)[0, 0], rel=1e-12)
    else:
        assert getattr(new, key)[0, 0] < getattr(old, key)[0, 0]


@pytest.mark.parametrize("impl", ["exact", "tangent", "pwl"])
def test_the_constant_is_finite_at_epsilon_0_4999(impl):
    with pytest.warns(UserWarning, match="epsilon"):
        cfg = load_config(_data("gaussian", 0.4999, impl))
    assert np.isfinite(cfg.range_v).all()
    v_max = 1.0 / ndtri(0.4999) ** 2
    assert v_max == pytest.approx(1.6e7, rel=0.01)
    factor = {"exact": 1.0, "tangent": 1.0 - 0.5 ** 2, "pwl": 1.0 - 1.0 / (4.0 * 8 ** 2)}[impl]
    assert cfg.range_v[0, 0] == pytest.approx(v_max * factor, rel=1e-9)


def test_the_bernstein_constant_of_a_tangent_row():
    # f(mu) = c2 (tau - mu)^2 + c1 (tau - mu), tangent at mu_r: its largest value on [0, tau - c] is at mu = 0
    eps, tau, b, ref = 0.3, 1.0, 0.1, 0.5
    kappa = math.log(1.0 / eps)
    c2, c1 = 1.0 / (2.0 * kappa), -b / 3.0
    mu_r = ref * tau
    f = lambda m: c2 * (tau - m) ** 2 + c1 * (tau - m)
    df = lambda m: -2.0 * c2 * (tau - m) - c1
    expected = f(mu_r) - df(mu_r) * mu_r
    cfg = load_config(_data("bernstein", eps, "tangent"))
    assert cfg.range_v[0, 0] == pytest.approx(expected, rel=1e-12)
    assert cfg.range_v[0, 0] < tau * (tau - 2.0 * kappa * 0.1 / 3.0) / (2.0 * kappa)


def test_the_range_keeps_the_start_and_replacement_values():
    # base = max(s_0, s_new, row): a start value above the row bound stays the range
    cfg = load_config(_data("gaussian", 0.4, "tangent", v_0=0.0004, mu_0=0.2))
    row = (1.0 - 0.5 ** 2) / ndtri(0.4) ** 2
    assert cfg.range_v[0, 0] == pytest.approx(row)
    assert cfg.range_v[0, 0] >= 0.0004


def test_the_input_check_of_the_start_value_still_uses_the_exact_range():
    # v_0 may lie between the range of the tangent row and V^C: the check of v_0 is the one of the exact row
    v_c = 0.3 / 0.7
    cfg = load_config(_data("cantelli", 0.3, "tangent", v_0=0.9 * v_c))
    assert cfg.range_v[0, 0] == pytest.approx(0.9 * v_c)


# ---------------------------------------------------------------------------
# The warning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, eps", [("gaussian", 0.4995), ("wiener", 0.4995), ("cantelli", 0.9995),
                                       ("hoeffding", 0.9995), ("bernstein", 0.9995)])
def test_epsilon_near_the_limit_warns_and_names_the_cell(kind, eps):
    with pytest.warns(UserWarning, match=r"cell \(i=0, l=0\)") as record:
        load_config(_data(kind, eps))
    assert any("epsilon" in str(w.message) and "limit" in str(w.message) for w in record)


@pytest.mark.parametrize("kind, eps", [("gaussian", 0.45), ("wiener", 0.4989), ("cantelli", 0.5),
                                       ("hoeffding", 0.998), ("bernstein", 0.9)])
def test_epsilon_away_from_the_limit_does_not_warn(kind, eps):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_config(_data(kind, eps))


def test_the_warning_names_the_cell_of_a_mixed_fleet():
    data = _data("gaussian", [0.3, 0.4999])
    data["model"] = ["gaussian", "gaussian"]
    data["v"] = [[1e-4], [1e-4]]
    data["L"] = 2
    with pytest.warns(UserWarning, match=r"cell \(i=0, l=1\)"):
        load_config(data)


# ---------------------------------------------------------------------------
# The model (needs gurobipy)
# ---------------------------------------------------------------------------
def _solve(data, tight):
    pytest.importorskip("gurobipy")
    from fleet_management.degradation_model import base
    saved = config.TIGHT_RANGES
    config.TIGHT_RANGES = tight
    try:
        cfg = load_config(data)
        ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
        ctx.model.optimize()
    finally:
        config.TIGHT_RANGES = saved
    assert ctx.model.Status == 2
    return ctx


@pytest.mark.parametrize("impl", ["tangent", "pwl"])
@pytest.mark.parametrize("relaxation_rows", [False, True])
def test_the_same_optimum_with_the_old_and_the_new_constants(impl, relaxation_rows):
    # 0.3 per day for 4 operating days exceeds tau: the vehicles are replaced and alternate
    data = _data("gaussian", 0.4, impl, mu=0.3, v=4e-4, F=3, C_rep=3.0,
                 relaxation_rows=relaxation_rows, allow_replacement=True)
    old, new = _solve(data, False), _solve(data, True)
    assert new.model.ObjVal == pytest.approx(old.model.ObjVal, abs=1e-6)
    assert new.state_range["v"][0, 0] < old.state_range["v"][0, 0]
    assert new.model.getVarByName("v[0,0,0]").UB == pytest.approx(new.state_range["v"][0, 0])
