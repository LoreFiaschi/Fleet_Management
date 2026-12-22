"""Window rows of case_study/scripts/instance/window_rows.py, and the options of solve_case.py and gap_split.py.

The coefficients of a few rows of a hand-made case are compared with values computed from the formulas of the module
docstring. The rows are valid if (a) the optimum of tiny instances is the same with and without them and (b) at every
binary point of the model without the rows, the largest value of (left side minus right side) of each row over the
continuous variables is at most 1e-6. The tests that build a model need ``gurobipy``; the option tests do not.
Tiny synthetic instances only.
"""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fleet_management.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
import window_rows                                                              # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_for_window_tests", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Tiny instances
# ---------------------------------------------------------------------------
def _data(F=3, M=1, L=1, H=(2, 4), mu=None, off=0.0, mu_0=0.1, new=0.05, rho=0.5, repair="ardinf", **changes):
    """Gamma cells with one rate 2 (the cap is 0.4149 at tau = 1, epsilon = 0.1); mission increments `mu` of the
    L components and M missions over the H2 operating days, shape (L, M, H2)."""
    H2 = H[1]
    mu = mu if mu is not None else [[[0.17, 0.12, 0.2, 0.15][:H2] + [0.15] * max(0, H2 - 4)] * M] * L
    data = {"F": F, "M": M, "L": L, "H": list(H), "model": "gamma", "repair_model": repair, "encoding": "bigm",
            "tau": 1.0, "epsilon": 0.1, "rho": rho, "mu_0": mu_0, "replacement_mu": new, "mu": mu,
            "mu_off": off, "gamma_beta": 2.0, "gamma_beta_off": 2.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0}
    data.update(changes)
    return data


def _gp():
    gp = pytest.importorskip("gurobipy")
    if getattr(gp, "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")
    return gp


def _build(data, lengths=None, components=None):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.Params.OutputFlag = 0
    ctx.model.update()
    stats = None
    if lengths is not None:
        names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
        stats = window_rows.add_window_rows(ctx, lengths, components, names)
    return cfg, ctx, stats


def _row(ctx, name):
    constr = ctx.model.getConstrByName(name)
    assert constr is not None, f"row {name} is not built"
    expr = ctx.model.getRow(constr)
    return {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}, constr.RHS, constr.Sense


# ---------------------------------------------------------------------------
# Coefficients of a hand-made case
# ---------------------------------------------------------------------------
# One mission, two vehicles, H1 = 2, H2 = 3 (days 0..4), mu = (0.1, 0.2, 0.3) on the operating days, off-mission 0.02,
# mu_0 = 0.05, rho = 0.4 (a = 0.6), no transitory profile: the increments of the days are 0.1, 0.2, 0.1, 0.2, 0.3.
HAND = dict(F=2, M=1, L=1, H=(2, 3), mu=[[[0.1, 0.2, 0.3]]], off=0.02, mu_0=0.05, new=0.03, rho=0.4)


def _hand():
    cfg, ctx, stats = _build(_data(**HAND), [1, 2, 3])
    cap = ctx.model.getConstrByName("rel_0_0_0").RHS
    ub = ctx.mu_var[0, 0, 0].UB                 # UB of mu; the cap row bounds mu further
    uby = ctx.start_vars["mu"][0, 0].UB
    assert cap == pytest.approx(0.414912231273, rel=1e-9)
    return ctx, stats, cap, ub, uby


def test_hand_case_counts():
    ctx, stats, cap, ub, uby = _hand()
    assert stats["cells_used"] == 2 and stats["cells_skipped"] == {}
    assert stats["rows"] == {1: 10, 2: 10, 3: 10}               # 2 cells, 5 start days
    # per cell: h = 1 has 3 terms at k = 0 (x, r, m; prev is the constant 0.05) and 4 at k = 1..4 (prev too): 19;
    # h = 2: 2 x, 2 r, 2 m (+ prev): 6 + 4 * 7 = 34; h = 3: 9 + 4 * 10 = 49
    assert stats["nonzeros"] == {1: 38, 2: 68, 3: 98}
    ctx.model.dispose()


def test_hand_case_the_first_day_row_has_the_initial_value_in_the_right_side():
    ctx, stats, cap, ub, uby = _hand()
    # k = 0, h = 1: prev = 0.05 constant; inc_0 = 0.02 + 0.08 x; alpha = max(0, 0.05 - cap) + 0.02 = 0.02;
    # beta^r = 0.07, beta^m = 0.02 + 0.4 * 0.05 = 0.04; gamma^r = 0.02, gamma^m = 0.02
    row, rhs, sense = _row(ctx, "win_0_0_0_1")
    assert sense == "<"
    assert rhs == pytest.approx(cap - 0.02 - 0.05)
    assert row == pytest.approx({"x[0,1,0]": 0.08, "r[0,0,0]": -0.02, "m[0,0,0]": -0.02})
    ctx.model.dispose()


def test_hand_case_a_row_with_a_variable_previous_state():
    ctx, stats, cap, ub, uby = _hand()
    assert min(cap, ub) >= 0.12 and uby >= 0.12                    # the minima below are alpha, not beta
    # k = 1, h = 2: prev = mu[0,0,0]; day 1: inc 0.02 + 0.18 x[0,1,1]; day 2 reads y: inc 0.02 + 0.08 x[0,1,2];
    # day 1: alpha = 0.02 + dhat_2 = 0.02 + 0.1 = 0.12; day 2: alpha = max(0, uby - cap) + 0.02
    B1 = min(cap, ub)
    g1r, g1m = min(0.12, 0.02 + B1), min(0.12, 0.02 + 0.4 * B1)
    a2 = max(0.0, uby - cap) + 0.02
    g2r, g2m = min(a2, 0.02 + uby), min(a2, 0.02 + 0.4 * uby)
    row, rhs, sense = _row(ctx, "win_0_0_1_2")
    assert rhs == pytest.approx(cap - 0.04)
    expected = {"mu[0,0,0]": 1.0, "x[0,1,1]": 0.18, "x[0,1,2]": 0.08,
                "r[0,0,1]": -g1r, "m[0,0,1]": -g1m, "r[0,0,2]": -g2r, "m[0,0,2]": -g2m}
    assert row == pytest.approx(expected)
    ctx.model.dispose()


def test_hand_case_a_window_that_starts_at_h1_reads_y_and_one_that_wraps_goes_to_h1():
    ctx, stats, cap, ub, uby = _hand()
    row, rhs, sense = _row(ctx, "win_0_0_2_1")                       # day 2 = H1 reads y
    assert row[next(n for n in row if n.startswith("ymu"))] == pytest.approx(1.0)
    row, rhs, sense = _row(ctx, "win_0_0_4_2")                       # days 4 and H1 = 2: day 2 reads y
    assert rhs == pytest.approx(cap - 0.04)
    assert row["mu[0,0,3]"] == pytest.approx(1.0)
    assert row["x[0,1,4]"] == pytest.approx(0.28) and row["x[0,1,2]"] == pytest.approx(0.08)
    ctx.model.dispose()


def test_the_x_coefficients_are_minus_those_of_the_carry_row():
    cfg, ctx, stats = _build(_data(**HAND), [1])
    for k in range(5):
        carry, _, _ = _row(ctx, f"mu_carry_0_0_{k}")
        window, _, _ = _row(ctx, f"win_0_0_{k}_1")
        for name, c in window.items():
            if name.startswith("x["):
                assert c == pytest.approx(-carry[name])
    ctx.model.dispose()


def test_the_repair_factor_is_read_from_the_repair_row():
    ctx, stats, cap, ub, uby = _hand()
    row, _, _ = _row(ctx, "mu_repair_0_0_1")
    assert -row["mu[0,0,0]"] == pytest.approx(0.6)
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# Which cells get rows
# ---------------------------------------------------------------------------
def test_components_select_by_substring_and_skips_are_counted():
    names = ["Battery pack", "Tires"]
    data = _data(L=2, component_names=names, allow_repair=[True, False], allow_replacement=[True, False])
    cfg, ctx, stats = _build(data, [1, 2], ["tire"])
    assert stats["cells_not_selected"] == 3 and stats["cells_used"] == 0
    assert stats["cells_skipped"] == {"no repair and no replacement allowed": 3}
    ctx.model.dispose()
    cfg, ctx, stats = _build(data, [1, 2], ["BATT"])
    assert stats["cells_used"] == 3 and stats["cells_not_selected"] == 3
    assert not [c for c in ctx.model.getConstrs() if c.ConstrName.startswith("win_0_1_")]
    ctx.model.dispose()


def test_no_lengths_add_no_row():
    cfg, ctx, _ = _build(_data())
    before = ctx.model.NumConstrs
    stats = window_rows.add_window_rows(ctx, [])
    assert ctx.model.NumConstrs == before and stats["rows"] == {}
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# Validity on tiny instances
# ---------------------------------------------------------------------------
M2 = [[[0.1, 0.08, 0.12, 0.09], [0.07, 0.11, 0.06, 0.1]]]
CASES = {
    "ardinf": _data(),
    "ard1_relax_off_replace": _data(repair="ard1", off=0.02, new=0.08, relaxation_rows=True),
    "cycles2": _data(H=(2, 3), mu=[[[0.17, 0.12, 0.2]]], cycles=2, off=0.01),
    "near_cap": _data(mu_0=[[0.4], [0.1], [0.12]], new=0.02, off=0.01),
    "two_missions": _data(M=2, mu=M2, off=0.01),
    "two_comp_flags": _data(L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]]], allow_repair=[True, False],
                            allow_replacement=[True, True], off=0.02, new=0.06),
    "no_replacement": _data(allow_replacement=False, off=0.01, mu_0=0.2, relaxation_rows=True),
    "repair_only_ard1_h1": _data(H=(1, 5), mu=[[[0.14, 0.1, 0.17, 0.12, 0.15]]], repair="ard1", rho=0.7, new=0.1),
    "removal_form": _data(off=0.02, new=0.06, relaxation_rows=True, mean_dynamics="removal"),
    "indicator": _data(encoding="indicator", off=0.015, new=0.04),
}
LENGTHS = [1, 2, 3, 5, 8]
POINT_OBJECTIVES = 5
SMALLER = {"indicator": ([1, 2, 3], 6)}       # (lengths, random objectives): its LPs are MIPs (indicator rows), slow
POINTS_EACH = 10
TOL = 1e-6


def _optimum(data, lengths):
    cfg, ctx, stats = _build(data, lengths)
    model = ctx.model
    model.Params.MIPGap = 0.0
    model.Params.TimeLimit = 120.0
    model.optimize()
    status, value = model.Status, (model.ObjVal if model.SolCount else None)
    model.dispose()
    return status, value, stats


@pytest.mark.parametrize("case", list(CASES))
def test_the_optimum_is_the_same_with_the_rows(case):
    status0, value0, _ = _optimum(CASES[case], None)
    status1, value1, stats = _optimum(CASES[case], LENGTHS)
    assert status0 == 2, f"the instance {case} must be feasible (status {status0})"
    assert sum(stats["rows"].values()) > 0 and stats["cells_used"] > 0
    assert status1 == status0
    assert value1 == pytest.approx(value0, rel=1e-6, abs=1e-9)


def _binary_points(model, binaries, seed, objectives=POINT_OBJECTIVES):
    """Distinct binary points of the model: the pool solutions of several random objectives on the binaries."""
    import gurobipy as gp
    rng = np.random.default_rng(seed)
    model.Params.PoolSearchMode = 2
    model.Params.PoolSolutions = POINTS_EACH
    model.Params.TimeLimit = 60.0
    points = set()
    for _ in range(objectives):
        coeffs = rng.uniform(-1.0, 1.0, len(binaries))
        model.setObjective(gp.LinExpr(coeffs.tolist(), binaries), gp.GRB.MINIMIZE)
        model.optimize()
        assert model.SolCount > 0
        for n in range(model.SolCount):
            model.Params.SolutionNumber = n
            points.add(tuple(int(round(v)) for v in model.getAttr("Xn", binaries)))
    return sorted(points)


@pytest.mark.parametrize("case", list(CASES))
def test_every_row_holds_at_every_binary_point(case):
    import gurobipy as gp
    data = CASES[case]
    lengths, objectives = SMALLER.get(case, (LENGTHS, POINT_OBJECTIVES))
    _, with_rows, stats = _build(data, lengths)
    rows = []
    for c in with_rows.model.getConstrs():
        if c.ConstrName.startswith("win_"):
            expr = with_rows.model.getRow(c)
            rows.append((c.ConstrName, [expr.getVar(t).index for t in range(expr.size())],
                         [expr.getCoeff(t) for t in range(expr.size())], float(c.RHS)))
    assert len(rows) == sum(stats["rows"].values()) > 0
    with_rows.model.dispose()

    _, ctx, _ = _build(data)
    model = ctx.model
    binaries = [v for v in model.getVars() if v.VType == gp.GRB.BINARY]
    index = [v.index for v in binaries]
    points = _binary_points(model, binaries, len(case), objectives)
    assert len(points) >= 4
    lp = model if model.NumGenConstrs else model.relax()           # relax() drops the indicator constraints
    lp.Params.OutputFlag = 0
    lp.Params.PoolSearchMode = 0
    lp.Params.Method = 0                                           # primal simplex restarts from the last basis
    lp.update()
    lpvars = lp.getVars()
    row_exprs = [(name, gp.LinExpr(coefs, [lpvars[i] for i in idx]), rhs) for name, idx, coefs, rhs in rows]
    worst, tight = -float("inf"), set()
    for point in points:
        for i, value in zip(index, point):
            lpvars[i].LB = lpvars[i].UB = float(value)
        for name, expr, rhs in row_exprs:
            lp.setObjective(expr, gp.GRB.MAXIMIZE)
            lp.optimize()
            assert lp.Status == gp.GRB.OPTIMAL, f"{case}: the LP at a binary point has status {lp.Status}"
            excess = lp.ObjVal - rhs
            worst = max(worst, excess)
            assert excess <= TOL, f"{case}: {name} is violated by {excess} at a binary point"
            if excess > -1e-7:
                tight.add(name)
    assert tight, f"{case}: no row is tight at any of the {len(points)} points"
    model.dispose()


def test_lengths_longer_than_the_axis_are_skipped():
    cfg, ctx, stats = _build(_data(H=(1, 2)), [1, 2, 3, 4, 9])           # Tv = 3
    assert stats["rows"][1] == 3 * 3 and stats["rows"][2] == 3 * 3 and stats["rows"][3] == 3 * 3
    assert stats["rows"][4] == 0 and stats["rows"][9] == 0
    ctx.model.dispose()


def test_slack_counts_rows_and_tight_rows_per_length():
    gp = _gp()
    cfg, ctx, stats = _build(_data(), [1, 2])
    model = ctx.model
    model.setObjective(gp.quicksum(ctx.mu_var.values()), gp.GRB.MAXIMIZE)
    model.optimize()
    result = window_rows.window_row_slack(model)
    assert set(result) == {1, 2}
    assert result[1]["rows"] == stats["rows"][1] and result[2]["rows"] == stats["rows"][2]
    assert all(entry["max_violation"] <= TOL for entry in result.values())
    assert any(entry["tight"] > 0 for entry in result.values())
    model.dispose()


# ---------------------------------------------------------------------------
# Options (no Gurobi)
# ---------------------------------------------------------------------------
def test_parse_window_lengths():
    assert window_rows.parse_window_lengths(None) is None
    assert window_rows.parse_window_lengths("8,1,4,4") == [1, 4, 8]
    for bad in ("", "0", "1,a", "-2", ","):
        with pytest.raises(SystemExit):
            window_rows.parse_window_lengths(bad)


def test_parse_window_components():
    assert window_rows.parse_window_components(None) is None
    assert window_rows.parse_window_components("Tire, BATT ") == ["tire", "batt"]
    with pytest.raises(SystemExit):
        window_rows.parse_window_components(" , ")


@pytest.mark.parametrize("script", ["solve_case.py", "gap_split.py"])
def test_the_scripts_list_the_options(script):
    out = subprocess.run([sys.executable, str(SCRIPTS / script), "--help"], capture_output=True, text=True,
                         timeout=120).stdout
    assert "--window-rows LENGTHS" in out and "--window-components SUBSTRINGS" in out


@pytest.mark.parametrize("script, args", [("solve_case.py", ["x.yaml"]),
                                          ("gap_split.py", ["x.yaml", "--schedule", "s.h5"])])
def test_the_scripts_refuse_bad_values(script, args):
    for extra in (["--window-rows", "1,a"], ["--window-rows", "0"], ["--window-components", "tire"]):
        done = subprocess.run([sys.executable, str(SCRIPTS / script)] + args + extra, capture_output=True,
                              text=True, timeout=120)
        assert done.returncode != 0
        assert "window" in done.stderr


def test_without_the_options_the_report_has_no_window_section():
    gap_split = _load("gap_split")
    args = type("A", (), {"input": "i", "schedule": "s", "relaxation_rows": False, "relaxation_set": None,
                          "symmetry_breaking": False, "v3_offmission": None, "v3_form": None,
                          "mean_dynamics": None, "gurobi_param": []})()
    split = {("depot", None): 1.0}
    counts = {("r", 0): (1, 0, 0, 0.0)}
    lines = gap_split.report_lines(args, ["a"], 1.0, 2.0, split, {("depot", None): 2.0}, counts, counts, 2.0, "x")
    assert not any("Window" in line or "window" in line for line in lines)


def test_the_window_section_of_the_report():
    gap_split = _load("gap_split")
    stats = {"lengths": [1, 4], "components": ["tire"], "rows": {1: 10, 4: 40}, "nonzeros": {1: 50, 4: 400},
             "cells_used": 2, "cells_not_selected": 3, "cells_skipped": {"a reason": 1}}
    lp = {1: {"rows": 10, "tight": 3, "max_violation": 0.0}}
    sc = {1: {"rows": 10, "tight": 5, "max_violation": 0.0}, 4: {"rows": 40, "tight": 7, "max_violation": 1e-9}}
    text = "\n".join(gap_split.window_lines(None, stats, lp, sc))
    assert "# Window rows" in text and "--window-rows 1,4" in text and "skipped (a reason): 1" in text
    assert "| 1 | 10 | 50 | 3 | 5 |" in text and "| 4 | 40 | 400 | - | 7 |" in text
