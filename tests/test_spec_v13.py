"""Natural ranges (Eq. a_mmu) and the Jensen check at Chernoff cells (version 1.3 of the specification).

Every expected outcome comes from spec/spec.tex: the paragraph "Natural ranges" of the section
"Encoding of the Dynamics" (``M_s = max(s_0, s_new, sbar_row) + delta_off``), the variables table
(``mu`` in ``[0, M_mu]``), "Consistency Checks" (an initial or replacement mean lies in ``[0, tau]``;
``cgf >= s mu`` up to a relative tolerance of 1e-9) and the big-M rows of the section.

The tests of ``natural_range`` and of the checks need no Gurobi. The tests that build a model skip
without ``gurobipy``. Fleet of the inputs: F = 2 vehicles, M = 1 mission, L = 1 component,
H = [1, 2], tau = 1, epsilon = 0.1, so kappa = ln(1/epsilon) = ln 10.
"""

import math

import numpy as np
import pytest

from fleet_management.config import load_config, natural_range
from fleet_management.degradation_model.gamma import mean_cap
from fleet_management.degradation_model.inverse_gaussian import ig_mean_cap

KAPPA = math.log(10.0)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _small(model, bound=None, **changes):
    """Two vehicles, one mission, one component: a valid input of one model."""
    data = {"F": 2, "M": 1, "H": [1, 2], "model": model, "tau": 1.0, "epsilon": 0.1,
            "rho": 0.5, "mu_0": 0.1, "mu": 0.05, "C_M": 1.0, "C_R": 1.0, "C_rep": 1.0,
            "C_D": 1.0, "repair_model": "ard1", "verbose": 0}
    if model == "gaussian":
        data["v"] = 0.0001
    elif model == "inverse_gaussian":
        data["eta"] = 0.15
    elif model == "gamma":
        data["gamma_beta"] = 20.0
    elif model == "rainflow":
        data["bound_method"] = bound
        if bound == "cantelli":
            data["v"] = 0.0001
        elif bound == "hoeffding":
            data["support"] = 0.05
        elif bound == "chernoff":
            data.update(cgf=0.3, s_chernoff=5.0)
    data.update(changes)
    return data


def _M(data, q="mu"):
    return natural_range(load_config(data), q)[0, 0]


# ---------------------------------------------------------------------------
# M_mu at one cell of each model (no Gurobi)
# ---------------------------------------------------------------------------
def test_gaussian_mean_range_is_tau_plus_the_off_mission_increment():
    # mubar_row = tau = 1 (side row); mu_0 = 0.1 and mu_new = 0 are smaller; the largest off-mission
    # increment is 0.03: M_mu = 1 + 0.03
    assert _M(_small("gaussian")) == 1.0
    assert _M(_small("gaussian", mu_off=[[0.01, 0.03]])) == pytest.approx(1.03, rel=1e-12)


def test_inverse_gaussian_mean_range():
    # mubar_row = ig_mean_cap(eta, tau, eps) (Eq. ig_row); mu_0 = 0.1 and mu_new = 0.05 are
    # smaller than the cap (asserted); off-mission increment 0.02: M_mu = cap + 0.02
    cap = ig_mean_cap(0.15, 1.0, 0.1)
    assert cap > 0.1
    data = _small("inverse_gaussian", replacement_mu=0.05, mu_off=0.02)
    assert _M(data) == pytest.approx(cap + 0.02, rel=1e-12)


def test_gamma_mean_range_and_mu_new_through_the_smallest_rate():
    # beta* is the smallest rate of a term with a positive mean: gamma_beta = 20 (missions),
    # gamma_beta_new = 2 (replacement, only if allow_replacement). mubar_row = A_1(beta* tau, eps)/beta*
    new = dict(replacement_mu=0.05, gamma_beta_new=2.0)
    with_replacement = _M(_small("gamma", **new))
    assert with_replacement == pytest.approx(max(0.1, 0.05, mean_cap(2.0, 1.0, 0.1)), rel=1e-12)
    without = _M(_small("gamma", allow_replacement=False, **new))
    assert without == pytest.approx(max(0.1, mean_cap(20.0, 1.0, 0.1)), rel=1e-12)
    assert with_replacement != without


def test_markov_mean_range():
    # mubar_row = eps tau = 0.1. mu_0 = 0.05 < 0.1: M = 0.1 + off 0.03; mu_0 = 0.25 > 0.1: M = 0.25
    assert _M(_small("rainflow", "markov", mu_0=0.05, mu_off=0.03)) == pytest.approx(0.13, rel=1e-12)
    assert _M(_small("rainflow", "markov", mu_0=0.25)) == 0.25


def test_chernoff_mean_range():
    # mubar_row = tau - kappa/s = 1 - ln(10)/5 = 0.5394829; cgf_off >= s mu_off = 0.25
    row = 1.0 - KAPPA / 5.0
    assert _M(_small("rainflow", "chernoff")) == pytest.approx(row, rel=1e-12)
    # mu_0 cannot exceed the row: cgf_0 >= s mu_0 and cgf_0 <= s tau - kappa force mu_0 <= tau - kappa/s
    data = _small("rainflow", "chernoff", mu_off=0.05, cgf_off=0.25)
    assert _M(data) == pytest.approx(row + 0.05, rel=1e-12)


def test_the_largest_off_mission_increment_over_both_phases_is_added():
    # operating off-mission increment 0.03, transitory 0.07: delta_off = 0.07
    data = _small("gaussian", mu_off=0.03, mu_off_trans=0.07)
    assert _M(data) == pytest.approx(1.07, rel=1e-12)


def test_the_mission_increments_do_not_count():
    # an intervention day is a depot day: only the off-mission increment is added
    assert _M(_small("gaussian", mu=0.4)) == 1.0
    assert _M(_small("gaussian", mu=0.4, mu_trans=0.3, mu_off=0.02)) == pytest.approx(1.02, rel=1e-12)


def test_a_mean_is_limited_to_tau_in_the_input_but_not_as_a_variable():
    with pytest.raises(ValueError, match="replacement_mu"):
        load_config(_small("gaussian", replacement_mu=1.5))
    with pytest.raises(ValueError, match="mu_0"):
        load_config(_small("gaussian", mu_0=1.2))


# ---------------------------------------------------------------------------
# The other quantities: the old range plus the largest off-mission increment (no Gurobi)
# ---------------------------------------------------------------------------
def test_variance_ranges_add_v_off():
    # Gaussian: V_max = tau^2/Phi^-1(1-eps)^2 = 1/1.2815516^2; Cantelli: eps tau^2/(1-eps) = 1/9
    # Gaussian needs mu_off >= 3 sqrt(v_off) = 0.06
    v_max = 1.0 / 1.2815515655446004 ** 2
    assert _M(_small("gaussian"), "v") == pytest.approx(v_max, rel=1e-12)
    data = _small("gaussian", mu_off=0.07, v_off=0.0004)
    assert _M(data, "v") == pytest.approx(v_max + 0.0004, rel=1e-12)
    data = _small("rainflow", "cantelli", mu_off=0.01, v_off=0.0003)
    assert _M(data, "v") == pytest.approx(0.1 / 0.9 + 0.0003, rel=1e-12)


def test_hoeffding_range_adds_the_off_mission_increment_of_R():
    # R: 2 tau^2/kappa; the increment of R is support^2: support_off = 0.1 gives 0.01
    row = 2.0 / KAPPA
    assert _M(_small("rainflow", "hoeffding"), "R") == pytest.approx(row, rel=1e-12)
    data = _small("rainflow", "hoeffding", mu_off=0.02, support_off=0.1)
    assert _M(data, "R") == pytest.approx(row + 0.01, rel=1e-12)


def test_chernoff_range_adds_cgf_off():
    # K: s tau - kappa = 5 - ln 10; cgf_off = 0.4 >= s mu_off = 0.25
    row = 5.0 - KAPPA
    assert _M(_small("rainflow", "chernoff"), "K") == pytest.approx(row, rel=1e-12)
    data = _small("rainflow", "chernoff", mu_off=0.05, cgf_off=0.4)
    assert _M(data, "K") == pytest.approx(row + 0.4, rel=1e-12)


def test_untracked_quantities_have_no_range():
    assert np.isnan(_M(_small("gaussian"), "R")) and np.isnan(_M(_small("gaussian"), "K"))


def test_config_fields_hold_the_natural_ranges():
    cfg = load_config(_small("rainflow", "chernoff", mu_off=0.05, cgf_off=0.4))
    for q, field in (("mu", "range_mu"), ("K", "range_K")):
        np.testing.assert_array_equal(getattr(cfg, field), natural_range(cfg, q))


# ---------------------------------------------------------------------------
# The Jensen check at Chernoff cells (no Gurobi). s = 5, mu = 0.05 so s mu = 0.25.
# ---------------------------------------------------------------------------
def _chernoff(**changes):
    return _small("rainflow", "chernoff", **changes)


def test_jensen_passes_at_equality():
    load_config(_chernoff(cgf=0.25))
    load_config(_chernoff(mu_off=0.05, cgf_off=0.25))
    load_config(_chernoff(mu_0=0.1, cgf_0=0.5, replacement_mu=0.1, cgf_new=0.5))


def test_jensen_fails_at_one_mission_and_day():
    with pytest.raises(ValueError, match="cgf"):
        load_config(_chernoff(cgf=[[[0.3, 0.2]]]))          # day 2: 0.2 < 0.25
    with pytest.raises(ValueError, match="cgf"):
        load_config(_chernoff(cgf=0.3, cgf_trans=0.2))      # transitory day


def test_jensen_relative_tolerance_is_1e_9():
    # the tolerance is 1e-9 * max(1, |cgf|, |s mu|), here 1e-9
    load_config(_chernoff(cgf=0.25 - 5e-10))
    with pytest.raises(ValueError, match="cgf"):
        load_config(_chernoff(cgf=0.25 - 2e-9))


def test_jensen_fails_off_mission_and_at_the_states():
    with pytest.raises(ValueError, match="cgf_off"):
        load_config(_chernoff(mu_off=0.05, cgf_off=0.2))
    with pytest.raises(ValueError, match="cgf_0"):
        load_config(_chernoff(mu_0=0.1, cgf_0=0.4))
    with pytest.raises(ValueError, match="cgf_new"):
        load_config(_chernoff(replacement_mu=0.1, cgf_new=0.4))


def test_jensen_on_the_replacement_state_needs_allow_replacement():
    load_config(_chernoff(replacement_mu=0.1, cgf_new=0.4, allow_replacement=False))


# ---------------------------------------------------------------------------
# Rows and bounds of a model (need gurobipy)
# ---------------------------------------------------------------------------
def _build(data):
    pytest.importorskip("gurobipy")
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


def test_carry_row_and_mu_bounds_use_M_mu():
    # Gaussian, ard1: M_mu = 1 + 0.03 (off-mission increment 0.03)
    cfg, ctx = _build(_small("gaussian", mu_off=0.03))
    big_m = 1.03
    assert cfg.range_mu[0, 0] == pytest.approx(big_m, rel=1e-12)
    # the row s >= s_prev + inc - M (x^m + x^r) is stored as s - s_prev + M (x^m + x^r) >= inc,
    # so the stored coefficient has the sign +M; its size is M_mu
    coefficients = _row(ctx, "mu_carry_0_0_1")
    interventions = {n: c for n, c in coefficients.items() if n.startswith(("m[", "r["))}
    assert interventions and all(abs(c) == pytest.approx(big_m, rel=1e-12)
                                 for c in interventions.values())
    upper = {v.VarName: v.UB for v in ctx.model.getVars()
             if v.VarName.startswith(("mu[", "ymu_", "gmu", "ygmu_"))}
    assert upper and all(u == pytest.approx(big_m, rel=1e-12) for u in upper.values())


def test_markov_carry_row_uses_the_row_cap():
    # Markov: M_mu = max(0.05, 0.1) + 0 = 0.1 = eps tau
    cfg, ctx = _build(_small("rainflow", "markov", mu_0=0.05))
    coefficients = _row(ctx, "mu_carry_0_0_1")
    interventions = [c for n, c in coefficients.items() if n.startswith(("m[", "r["))]
    assert interventions and all(abs(c) == pytest.approx(0.1, rel=1e-12) for c in interventions)
