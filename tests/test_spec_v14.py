"""Symmetry-breaking rows (version 1.4 of the specification).

Every expected outcome comes from spec/spec.tex: the subsection "Symmetry-Breaking Rows" (the classes
of identical vehicles, ``w_k = T + 1 - k``, ``f_i = sum_k w_k x_{i0k}``, the rows of Eq. a_symmetry), the
run option ``symmetry_breaking`` and the first paragraph of "Start, Hints and Completion" (the
relabelling of a warm-start source, the report key ``symmetry_relabelled``).

The classes and the relabelling need no Gurobi. The tests that build or solve a model skip without
``gurobipy``; the solving tests also skip on the recording stand-in of the scratchpad.
Fleet of the inputs: F = 4 vehicles, M = 1 mission, L = 1 component, H = [1, 2], so T = 3.
"""

import numpy as np
import pytest

from fleet_management.config import load_config, symmetry_classes, symmetry_relabel


def _small(**changes):
    data = {"F": 4, "M": 1, "H": [1, 2], "model": "gaussian", "tau": 1.0, "epsilon": 0.1,
            "rho": 0.5, "mu_0": 0.1, "mu": 0.05, "v": 0.0001, "C_M": 1.0, "C_R": 1.0,
            "C_rep": 1.0, "C_D": 1.0, "repair_model": "ard1", "verbose": 0}
    data.update(changes)
    return data


# ---------------------------------------------------------------------------
# Classes (no Gurobi)
# ---------------------------------------------------------------------------
def test_identical_vehicles_form_one_class():
    cfg = load_config(_small())
    assert cfg.symmetry_classes == [[0, 1, 2, 3]]
    assert symmetry_classes(cfg) == [[0, 1, 2, 3]]


def test_a_vehicle_that_differs_in_one_value_of_one_profile_is_not_in_the_class():
    mu = np.full((4, 1, 1, 2), 0.05)
    mu[2, 0, 0, 1] = 0.06                           # vehicle 2, last day only
    cfg = load_config(_small(mu=mu))
    assert cfg.symmetry_classes == [[0, 1, 3]]


def test_a_class_needs_two_vehicles():
    mu_0 = np.array([[0.1], [0.2], [0.3], [0.1]])
    assert load_config(_small(mu_0=mu_0)).symmetry_classes == [[0, 3]]
    mu_0 = np.array([[0.1], [0.2], [0.3], [0.4]])
    assert load_config(_small(mu_0=mu_0)).symmetry_classes == []


def test_a_flag_and_the_eligibility_separate_vehicles():
    allow_repair = np.array([[True], [True], [False], [True]])
    assert load_config(_small(allow_repair=allow_repair)).symmetry_classes == [[0, 1, 3]]
    eligible = np.ones((4, 1), dtype=bool)
    eligible[1, 0] = False
    assert load_config(_small(eligible=eligible)).symmetry_classes == [[0, 2, 3]]


def test_nan_equals_nan():
    cfg = load_config(_small())
    assert np.isnan(cfg.gamma_beta_0).all() and np.isnan(cfg.v_max_user).all()   # NaN at every vehicle
    assert cfg.symmetry_classes == [[0, 1, 2, 3]]
    v_max_user = np.array([[np.nan], [0.01], [np.nan], [np.nan]])
    assert load_config(_small(v_max_user=v_max_user)).symmetry_classes == [[0, 2, 3]]


def test_two_classes_are_listed_by_their_first_vehicle():
    mu_0 = np.array([[0.1], [0.2], [0.1], [0.2]])
    assert load_config(_small(mu_0=mu_0)).symmetry_classes == [[0, 2], [1, 3]]


def test_the_run_option_defaults_to_false_and_is_checked():
    assert load_config(_small()).options["symmetry_breaking"] is False
    assert load_config(_small(symmetry_breaking=True)).options["symmetry_breaking"] is True
    with pytest.raises(ValueError):
        load_config(_small(symmetry_breaking="yes"))


# ---------------------------------------------------------------------------
# Relabelling of a source (no Gurobi)
# ---------------------------------------------------------------------------
def _source():
    """T' = 3 days, 4 vehicles, one mission: vehicle 0 serves every day, vehicles 1 to 3 stay in the depot."""
    x = np.zeros((4, 2, 3))
    x[0, 1, :] = 1.0
    x[1:, 0, :] = 1.0
    m = np.zeros((4, 1, 3))
    m[3, 0, 1] = 1.0
    r = np.zeros((4, 1, 3))
    r[2, 0, 2] = 1.0
    r_cycles = np.arange(4 * 1 * 2 * 2, dtype=float).reshape(4, 1, 2, 2)
    return {"H1": 1, "H2": 2, "x": x, "m": m, "r": r, "r_cycles": r_cycles}


def test_relabel_sorts_by_f_in_non_increasing_order_and_ties_by_index():
    source = _source()
    out, moved = symmetry_relabel(source, [[0, 1, 2, 3]])
    # f = 0 for vehicle 0 and f = 3 + 2 + 1 = 6 for vehicles 1, 2, 3: the order is 1, 2, 3, 0
    assert moved == 4
    assert (out["x"][:3, 0, :] == 1).all() and (out["x"][3, 1, :] == 1).all()
    assert out["x"][0:3, 1, :].sum() == 0


def test_relabel_moves_every_array_of_a_vehicle_together():
    source = _source()
    out, _ = symmetry_relabel(source, [[0, 1, 2, 3]])
    order = [1, 2, 3, 0]
    for key in ("x", "m", "r", "r_cycles"):
        assert np.array_equal(out[key], source[key][order])
    assert out["m"][2, 0, 1] == 1.0 and out["r"][1, 0, 2] == 1.0       # vehicles 3 and 2 moved
    assert out["H1"] == 1 and out["H2"] == 2
    assert source["x"][0, 1, 0] == 1.0                                  # the input is unchanged


def test_relabel_counts_only_the_vehicles_that_moved():
    x = np.zeros((4, 2, 3))
    x[0, 0, :] = 1.0                                # f = 6
    x[1, 0, 0] = 1.0                                # f = 3
    x[2, 0, 0] = 1.0                                # f = 3 (tie with vehicle 1: index order)
    x[3, 1, :] = 1.0                                # f = 0
    source = {"H1": 1, "H2": 2, "x": x}
    out, moved = symmetry_relabel(source, [[0, 1, 2, 3]])
    assert moved == 0 and out is source
    out, moved = symmetry_relabel(source, [[1, 2]])
    assert moved == 0
    swapped = {"H1": 1, "H2": 2, "x": x[[0, 2, 1, 3]]}
    assert symmetry_relabel(swapped, [[1, 2]])[1] == 0             # a tie keeps its place
    x2 = x.copy()
    x2[2, 0, :] = 1.0                               # vehicle 2: f = 6, vehicle 1: f = 3
    out, moved = symmetry_relabel({"H1": 1, "H2": 2, "x": x2}, [[1, 2]])
    assert moved == 2
    assert np.array_equal(out["x"][1], x2[2]) and np.array_equal(out["x"][2], x2[1])


def _long_source():
    """T' = 5 days (H1' = 1, H2' = 4), 4 vehicles, one mission. The model has H = [1, 2], T = 3, so
    its days 0, 1, 2 read the source days 0, 1, 2. Vehicle 0 is in the depot on the source days 1 and 3,
    vehicle 1 on the source day 0 only, vehicles 2 and 3 never."""
    x = np.zeros((4, 2, 5))
    x[:, 1, :] = 1.0
    for i, days in ((0, (1, 3)), (1, (0,))):
        for d in days:
            x[i, :, d] = (1.0, 0.0)
    return {"H1": 1, "H2": 4, "x": x}


def test_relabel_computes_f_on_the_days_of_the_model():
    source = _long_source()
    # on its own days: f_0 = 4 + 2 = 6 > f_1 = 5, the order 0, 1 holds
    assert symmetry_relabel(source, [[0, 1, 2, 3]])[1] == 0
    # mapped to the days 0, 1, 2 with the weights 3, 2, 1: f_0 = 2 < f_1 = 3, the order is 1, 0, 2, 3
    out, moved = symmetry_relabel(source, [[0, 1, 2, 3]], [0, 1, 2])
    assert moved == 2
    assert np.array_equal(out["x"], source["x"][[1, 0, 2, 3]])


def test_relabel_leaves_the_vehicles_outside_a_class_in_place():
    source = _source()
    out, moved = symmetry_relabel(source, [[1, 2, 3]])
    assert moved == 0                                # vehicles 1, 2, 3 are tied
    assert out is source


# ---------------------------------------------------------------------------
# Rows and warm start of a model (need gurobipy)
# ---------------------------------------------------------------------------
def _gp():
    return pytest.importorskip("gurobipy")


def _solves():
    gp = _gp()
    if getattr(gp, "STUB", False):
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


def _sym_names(ctx):
    return sorted(c.ConstrName for c in ctx.model.getConstrs() if c.ConstrName.startswith("sym_"))


def test_no_row_without_the_option():
    _, ctx = _build(_small())
    assert _sym_names(ctx) == []
    ctx.model.dispose()


def test_rows_one_per_consecutive_pair_with_the_weights():
    mu_0 = np.array([[0.1], [0.2], [0.1], [0.1], [0.2], [0.3]])
    data = _small(F=6, mu_0=mu_0, symmetry_breaking=True)
    cfg, ctx = _build(data)
    assert cfg.symmetry_classes == [[0, 2, 3], [1, 4]]
    assert ctx.symmetry_classes == [[0, 2, 3], [1, 4]]
    assert _sym_names(ctx) == sorted(["sym_0_2", "sym_2_3", "sym_1_4"])
    assert len(_sym_names(ctx)) == sum(len(c) - 1 for c in cfg.symmetry_classes)
    T = cfg.T
    for name, (i, j) in (("sym_0_2", (0, 2)), ("sym_2_3", (2, 3)), ("sym_1_4", (1, 4))):
        row = _row(ctx, name)
        assert len(row) == 2 * T
        for k in range(T):                          # day k + 1 has the weight T - k
            assert row[f"x[{i},0,{k}]"] == pytest.approx(T - k)
            assert row[f"x[{j},0,{k}]"] == pytest.approx(-(T - k))
        constr = ctx.model.getConstrByName(name)
        assert constr.Sense == ">" and constr.RHS == 0.0
    ctx.model.dispose()


def test_a_warm_start_that_violates_the_order_is_relabelled():
    _gp()
    from fleet_management.degradation_model import base
    cfg, ctx = _build(_small(symmetry_breaking=True))
    report = base.apply_binary_warm_start(ctx, _source(), "start")
    assert report["applied"] and report["symmetry_relabelled"] == 4
    ctx.model.update()
    for k in range(3):                              # the serving vehicle of the source is now vehicle 3
        assert ctx.x[3, 1, k].Start == 1.0 and ctx.x[0, 0, k].Start == 1.0
        assert ctx.x[0, 1, k].Start == 0.0
    assert ctx.m_rep[2, 0, 1].Start == 1.0          # the repair of source vehicle 3 sits at index 2
    ctx.model.dispose()


def test_a_source_of_another_horizon_is_ordered_on_the_days_of_the_model():
    _gp()
    from fleet_management.degradation_model import base
    cfg, ctx = _build(_small(symmetry_breaking=True))
    report = base.apply_binary_warm_start(ctx, _long_source(), "start")
    assert report["symmetry_relabelled"] == 2
    ctx.model.update()
    T = cfg.T
    f = [sum((T - k) * ctx.x[i, 0, k].Start for k in range(T)) for i in range(cfg.F)]
    assert f == [3.0, 2.0, 0.0, 0.0]
    for i, j in ((0, 1), (1, 2), (2, 3)):           # every row sym_i_j: f_i - f_j >= 0
        assert f[i] - f[j] >= 0
    ctx.model.dispose()


def test_a_warm_start_is_not_relabelled_without_the_option():
    _gp()
    from fleet_management.degradation_model import base
    cfg, ctx = _build(_small())
    report = base.apply_binary_warm_start(ctx, _source(), "start")
    assert "symmetry_relabelled" not in report
    ctx.model.update()
    assert ctx.x[0, 1, 0].Start == 1.0
    ctx.model.dispose()


def test_the_optimal_objective_is_the_same_with_and_without_the_rows():
    _solves()
    from fleet_management.degradation_model import base
    objective = {}
    for flag in (False, True):
        result = base.solve_mixed(load_config(_small(mip_gap=0.0, symmetry_breaking=flag)))
        assert result["status"] == "optimal"
        objective[flag] = result["objective"]
    assert objective[True] == pytest.approx(objective[False], rel=1e-9, abs=1e-9)


def test_a_relabelled_source_is_accepted_and_the_solution_is_ordered():
    _solves()
    from fleet_management.degradation_model import base
    cfg = load_config(_small(mip_gap=0.0, symmetry_breaking=True))
    result = base.solve_mixed(cfg, warm_start=_source())
    assert result["warm_start"]["applied"] and result["warm_start"]["symmetry_relabelled"] == 4
    x = result["x"]
    T = cfg.T
    f = np.rint(x[:, 0, :]) @ (T - np.arange(T))
    assert (np.diff(f) <= 1e-9).all()               # f non-increasing along the class
