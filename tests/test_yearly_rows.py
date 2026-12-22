"""Yearly rows of case_study/scripts/instance/yearly_rows.py, the options of the scripts and the presolve check.

The coefficients of a hand-made case are compared with values computed from the formulas of the module docstring. The
rows are valid if (a) the optimum of tiny instances is the same with and without them and (b) at every binary point of
the model without the rows (the pool solutions of random objectives), every row holds within 1e-6 (the rows hold binary
variables only, so the maximum of the excess over the continuous variables is the excess itself). With kind "balance"
the LP value is unchanged (c). The tests that build a model need ``gurobipy``; the option tests do not.
Tiny synthetic instances only.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fleet_management.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
import dw_core                                                                  # noqa: E402
import lagrange_bound                                                           # noqa: E402
import yearly_rows                                                              # noqa: E402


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


def _build(data, kind=None, components=None):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.Params.OutputFlag = 0
    ctx.model.update()
    stats = None
    if kind is not None:
        names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
        stats = yearly_rows.add_yearly_rows(ctx, kind, components, names)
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
# mu_0 = 0.05, rho = 0.4: on the operating days 2, 3, 4 delta - off = 0.08, 0.18, 0.28 and dhat = 0.1, 0.2, 0.3.
HAND = dict(F=2, M=1, L=1, H=(2, 3), mu=[[[0.1, 0.2, 0.3]]], off=0.02, mu_0=0.05, new=0.03, rho=0.4)
DELTA = {2: 0.08, 3: 0.18, 4: 0.28}
DHAT = {2: 0.1, 3: 0.2, 4: 0.3}


def _carry_coefficients(ctx, k):
    """(M_k, Mm_k) of the cell (0, 0) on day k as the built rows give them (V1 row if it exists, else the carry row)."""
    name = f"v1_mu_0_0_{k}" if ctx.model.getConstrByName(f"v1_mu_0_0_{k}") is not None else f"mu_carry_0_0_{k}"
    coefs, _, sense = _row(ctx, name)
    sign = 1.0 if sense == ">" else -1.0
    return sign * coefs.get(f"r[0,0,{k}]", 0.0), sign * coefs.get(f"m[0,0,{k}]", 0.0)


@pytest.mark.parametrize("relax", [False, True])
def test_hand_case_the_balance_row_and_the_cut_follow_the_formulas(relax):
    cfg, ctx, stats = _build(_data(**HAND, relaxation_rows=relax), "both")
    big = _carry_coefficients(ctx, 2)[0]
    mm = [_carry_coefficients(ctx, k)[1] for k in (2, 3, 4)]
    assert all(_carry_coefficients(ctx, k)[0] == pytest.approx(big) for k in (2, 3, 4)) and big > 0.0
    assert stats["cells_used"] == 2 and stats["cells_skipped"] == {}
    assert stats["rows"]["balance"] == 2 and stats["rows"]["smir"] == 2

    row, rhs, sense = _row(ctx, "yb_0_0")
    expected = {f"x[0,1,{k}]": -DELTA[k] for k in DELTA}
    expected.update({f"r[0,0,{k}]": big for k in DELTA})
    expected.update({f"m[0,0,{k}]": m for k, m in zip(DELTA, mm)})
    assert sense == ">" and rhs == pytest.approx(3 * 0.02)
    assert row == pytest.approx(expected)

    W = sum(DHAT.values())
    b = W / big
    f = b - math.floor(b)
    cell = next(c for c in stats["cells"] if (c["i"], c["l"]) == (0, 0))
    assert cell["b"] == pytest.approx(b) and cell["f"] == pytest.approx(f)
    if f >= 1e-6:
        row, rhs, sense = _row(ctx, "ys_0_0")
        expected = {f"x[0,1,{k}]": -DELTA[k] for k in DELTA}
        expected.update({f"r[0,0,{k}]": big * f for k in DELTA})
        expected.update({f"m[0,0,{k}]": m for k, m in zip(DELTA, mm)})
        assert sense == ">" and rhs == pytest.approx(big * f * math.ceil(b) - (W - 3 * 0.02))
        assert row == pytest.approx(expected)
        assert cell["cut"]
    ctx.model.dispose()


def test_hand_case_with_cycles_the_repair_coefficient_adds_up_per_real_day():
    cfg, ctx, stats = _build(_data(**dict(HAND, cycles=2)), "balance")
    row, rhs, sense = _row(ctx, "yb_0_0")                       # Tv = 8, K = days 2..7; real days 2, 3, 4, 2, 3, 4
    big = _carry_coefficients(ctx, 2)[0]
    mm2 = _carry_coefficients(ctx, 2)[1]
    assert sum(1 for n in row if n.startswith("r[")) == 6 and all(row[n] == pytest.approx(big)
                                                                 for n in row if n.startswith("r["))
    assert row["m[0,0,2]"] == pytest.approx(2 * mm2)
    assert row["x[0,1,2]"] == pytest.approx(-2 * DELTA[2]) and row["x[0,1,4]"] == pytest.approx(-2 * DELTA[4])
    assert rhs == pytest.approx(6 * 0.02)
    ctx.model.dispose()


def test_a_cell_without_replacement_uses_the_repair_count_and_skips_unequal_coefficients():
    cfg, ctx, stats = _build(_data(allow_replacement=False, off=0.01, mu_0=0.2, relaxation_rows=True), "both")
    assert stats["cells_used"] > 0
    cut = [c for c in stats["cells"] if c["cut"]]
    for c in cut:
        row, rhs, sense = _row(ctx, f"ys_{c['i']}_{c['l']}")
        assert not any(n.startswith("r[") for n in row) and any(n.startswith("m[") for n in row)
        assert c["b"] is not None and c["f"] >= 1e-6
    assert len(cut) + sum(stats["cuts_skipped"].values()) == stats["cells_used"]
    ctx.model.dispose()


def test_cells_are_selected_by_substring_and_skips_are_counted():
    names = ["Battery pack", "Tires"]
    data = _data(L=2, component_names=names, allow_repair=[True, False], allow_replacement=[True, False])
    cfg, ctx, stats = _build(data, "both", ["tire"])
    assert stats["cells_not_selected"] == 3 and stats["cells_used"] == 0
    assert stats["cells_skipped"] == {"no repair and no replacement allowed": 3}
    ctx.model.dispose()
    cfg, ctx, stats = _build(data, "balance", ["BATT"])
    assert stats["cells_used"] == 3 and stats["cells_not_selected"] == 3
    assert not [c for c in ctx.model.getConstrs() if c.ConstrName.startswith(("yb_0_1", "ys_0_1"))]
    ctx.model.dispose()


def test_an_indicator_cell_is_skipped():
    cfg, ctx, stats = _build(_data(encoding="indicator", off=0.015, new=0.04), "both")
    assert stats["cells_used"] == 0 and sum(stats["cells_skipped"].values()) == cfg.F
    ctx.model.dispose()


def test_kind_balance_adds_no_cut_and_kind_smir_no_balance_row():
    cfg, ctx, stats = _build(_data(off=0.01), "balance")
    assert stats["rows"]["smir"] == 0 and stats["rows"]["balance"] > 0
    ctx.model.dispose()
    cfg, ctx, stats = _build(_data(off=0.01), "smir")
    assert stats["rows"]["balance"] == 0
    assert not [c for c in ctx.model.getConstrs() if c.ConstrName.startswith("yb_")]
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
    "drop_form": _data(off=0.02, new=0.06, relaxation_rows=True, v3_form="drop"),
}
POINT_OBJECTIVES = 5
POINTS_EACH = 10
TOL = 1e-6


def _optimum(data, kind):
    cfg, ctx, stats = _build(data, kind)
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
    status1, value1, stats = _optimum(CASES[case], "both")
    assert status0 == 2, f"the instance {case} must be feasible (status {status0})"
    assert stats["rows"]["balance"] > 0 and stats["cells_used"] > 0, stats["cells_skipped"]
    assert status1 == status0
    assert value1 == pytest.approx(value0, rel=1e-6, abs=1e-9)


def _binary_points(model, binaries, seed):
    """Distinct binary points of the model: the pool solutions of several random objectives on the binaries."""
    import gurobipy as gp
    rng = np.random.default_rng(seed)
    model.Params.PoolSearchMode = 2
    model.Params.PoolSolutions = POINTS_EACH
    model.Params.TimeLimit = 60.0
    points = set()
    for _ in range(POINT_OBJECTIVES):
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
    _, with_rows, stats = _build(data, "both")
    rows = []
    for c in with_rows.model.getConstrs():
        if c.ConstrName.startswith(("yb_", "ys_")):
            expr = with_rows.model.getRow(c)
            assert c.Sense == ">"
            rows.append((c.ConstrName, [expr.getVar(t).index for t in range(expr.size())],
                         [expr.getCoeff(t) for t in range(expr.size())], float(c.RHS)))
    assert len(rows) == sum(stats["rows"].values()) > 0
    with_rows.model.dispose()

    _, ctx, _ = _build(data)
    model = ctx.model
    binaries = [v for v in model.getVars() if v.VType == gp.GRB.BINARY]
    position = {v.index: p for p, v in enumerate(binaries)}
    points = _binary_points(model, binaries, len(case))
    assert len(points) >= 4
    worst = -float("inf")
    for point in points:
        for name, idx, coefs, rhs in rows:
            assert all(i in position for i in idx), f"{name} holds a variable that is not binary"
            excess = rhs - sum(c * point[position[i]] for i, c in zip(idx, coefs))
            worst = max(worst, excess)
            assert excess <= TOL, f"{case}: {name} is violated by {excess} at a binary point"
    model.dispose()


@pytest.mark.parametrize("case", [c for c in CASES if c not in ("removal_form",)])
def test_the_lp_value_is_unchanged_by_the_balance_rows_and_not_lowered_by_the_cuts(case):
    def lp_value(kind):
        cfg, ctx, _ = _build(CASES[case], kind)
        relaxed = ctx.model.relax()
        relaxed.Params.OutputFlag = 0
        relaxed.optimize()
        assert relaxed.Status == 2
        value = relaxed.ObjVal
        relaxed.dispose()
        ctx.model.dispose()
        return value

    base_value = lp_value(None)
    assert lp_value("balance") == pytest.approx(base_value, rel=1e-7, abs=1e-9)
    assert lp_value("both") >= base_value - 1e-7 * max(1.0, abs(base_value))


def test_the_removal_form_lp_value_is_unchanged_by_the_balance_rows():
    def lp_value(kind):
        cfg, ctx, _ = _build(CASES["removal_form"], kind)
        relaxed = ctx.model.relax()
        relaxed.Params.OutputFlag = 0
        relaxed.optimize()
        value = relaxed.ObjVal
        relaxed.dispose()
        ctx.model.dispose()
        return value

    assert lp_value("balance") == pytest.approx(lp_value(None), rel=1e-7, abs=1e-9)


def test_the_slack_counts_rows_per_kind():
    gp = _gp()
    cfg, ctx, stats = _build(_data(off=0.01), "both")
    model = ctx.model
    model.setObjective(gp.quicksum(ctx.mu_var.values()), gp.GRB.MAXIMIZE)
    model.optimize()
    result = yearly_rows.yearly_row_slack(model)
    assert result["balance"]["rows"] == stats["rows"]["balance"]
    assert result["smir"]["rows"] == stats["rows"]["smir"]
    assert all(entry["max_violation"] <= TOL for entry in result.values())
    model.dispose()


# ---------------------------------------------------------------------------
# Blocks and the presolve check
# ---------------------------------------------------------------------------
def test_every_yearly_row_is_in_the_block_of_its_vehicle():
    cfg, ctx, stats = _build(_data(off=0.01, L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]]]), "both")
    split = dw_core.split_by_vehicle(ctx.model, cfg.F)
    found = 0
    for i, block in enumerate(split.blocks):
        for r in block.row_idx:
            name = split.row_names[r]
            if name.startswith(("yb_", "ys_")):
                assert name.split("_")[1] == str(i)
                found += 1
    assert found == sum(stats["rows"].values()) > 0
    ctx.model.dispose()


def test_the_vehicle_problem_without_the_yearly_rows_has_fewer_rows():
    cfg, ctx, stats = _build(_data(off=0.01), "both")
    split = dw_core.split_by_vehicle(ctx.model, cfg.F)
    full = dw_core.VehicleProblem(split, 0, 1, name_rows=True)
    short = dw_core.VehicleProblem(split, 0, 1, name_rows=True, drop_rows=("yb_", "ys_"))
    cells = [c for c in stats["cells"] if c["i"] == 0]
    cuts = sum(c["cut"] for c in cells)
    assert full.size()["rows"] - short.size()["rows"] == len(cells) + cuts
    names = full._model(True)[0].getAttr("ConstrName", full._model(True)[0].getConstrs())
    assert sorted(n for n in names if n.startswith(("yb_", "ys_"))) == sorted(
        [f"yb_0_{c['l']}" for c in cells] + [f"ys_0_{c['l']}" for c in cells if c["cut"]])
    assert not [n for n in short._model(True)[0].getAttr("ConstrName", short._model(True)[0].getConstrs())
                if n.startswith(("yb_", "ys_"))]
    full.dispose()
    short.dispose()
    ctx.model.dispose()


def test_the_presolve_check_runs_and_reports_counts():
    cfg, ctx, stats = _build(_data(off=0.01), "both")
    split = dw_core.split_by_vehicle(ctx.model, cfg.F)
    problem = dw_core.VehicleProblem(split, 0, 1, name_rows=True)
    prices = {key: 0.0 for key in split.link_rows}
    problem.set_prices(prices)
    with_rows, without = lagrange_bound.presolve_check(split, problem, None, 1, prices, True)
    cells = [c for c in stats["cells"] if c["i"] == 0]
    assert with_rows["balance"] == len(cells) and with_rows["smir"] == sum(c["cut"] for c in cells)
    assert without["balance"] == 0 and without["smir"] == 0
    assert with_rows["rows_before"] == without["rows_before"] + with_rows["balance"] + with_rows["smir"]
    for c in (with_rows, without):
        assert c["rows_after"] <= c["rows_before"] and c["cols_after"] <= c["cols_before"]
        assert c["balance_kept"] <= c["balance"] and c["smir_kept"] <= c["smir"]
    text = "\n".join(yearly_rows.presolve_lines([("class 0", with_rows, without)]))
    assert "with the yearly rows" in text and "without the yearly rows" in text and "removed or rewritten" in text
    only, none = lagrange_bound.presolve_check(split, problem, None, 1, prices, False)
    assert none is None and only["rows_before"] == with_rows["rows_before"]
    problem.dispose()
    ctx.model.dispose()


def _run_lagrange(tmp_path, tag, extra):
    import json
    _gp()
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(_data(off=0.01)), encoding="utf-8")
    out = tmp_path / f"{tag}.md"
    lagrange_bound.main([str(path), "--vehicle-time-limit", "60", "--threads", "1", "--out", str(out)] + extra)
    return out.read_text(encoding="utf-8")


def _table_values(text, column):
    """The numbers of the column `column` of the class table of a report, row by row."""
    lines = text.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("| class (members) | n |"))
    at = [c.strip() for c in lines[start].strip("|").split("|")].index(column)
    out = []
    for line in lines[start + 2:]:
        if line.startswith("| total"):
            break
        out.append(line.strip("|").split("|")[at].strip())
    return out


def test_yearly_rows_after_the_lp_keep_z_lp_and_lambda_and_the_vehicle_problem_has_the_rows(tmp_path):
    plain = _run_lagrange(tmp_path, "plain", ["--presolve-check"])
    after = _run_lagrange(tmp_path, "after", ["--yearly-rows", "both", "--yearly-after-lp", "--presolve-check"])

    def z_lp(text):
        return float(next(line for line in text.splitlines() if line.startswith("- z_LP:")).split(":")[1])

    assert z_lp(after) == pytest.approx(z_lp(plain), rel=1e-9)
    assert [float(v) for v in _table_values(after, "v^LP")] == pytest.approx(
        [float(v) for v in _table_values(plain, "v^LP")], rel=1e-6, abs=1e-9)  # the same lambda*, rows implied by the LP
    assert "rows added after the LP" in after and "rows added after the LP" not in plain
    assert "the identity and L(lambda*) are skipped" in after and "identity z_LP" not in after
    assert "identity z_LP" in plain
    line = next(l for l in after.splitlines() if "with the yearly rows" in l and "without" not in l)
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert int(cells[6].split("/")[0]) > 0                                     # yb rows in the vehicle problem


def test_yearly_after_lp_needs_yearly_rows():
    done = subprocess.run([sys.executable, str(SCRIPTS / "lagrange_bound.py"), "x.yaml", "--yearly-after-lp"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "--yearly-after-lp needs --yearly-rows" in done.stderr


# ---------------------------------------------------------------------------
# Options (no Gurobi)
# ---------------------------------------------------------------------------
def test_parse_yearly_components():
    assert yearly_rows.parse_yearly_components(None) is None
    assert yearly_rows.parse_yearly_components("Tire, BATT ") == ["tire", "batt"]
    with pytest.raises(SystemExit):
        yearly_rows.parse_yearly_components(" , ")


def test_the_parser_of_lagrange_bound_takes_the_options():
    args = lagrange_bound.build_parser().parse_args(["x.yaml", "--yearly-rows", "both", "--yearly-components", "tire",
                                                     "--presolve-check"])
    assert args.yearly_rows == "both" and args.yearly_components == "tire" and args.presolve_check
    defaults = lagrange_bound.build_parser().parse_args(["x.yaml"])
    assert defaults.yearly_rows is None and defaults.yearly_components is None and not defaults.presolve_check


@pytest.mark.parametrize("script", ["solve_case.py", "gap_split.py", "lagrange_bound.py", "vehicle_trace.py"])
def test_the_scripts_list_the_options(script):
    out = subprocess.run([sys.executable, str(SCRIPTS / script), "--help"], capture_output=True, text=True,
                         timeout=120).stdout
    out = " ".join(out.split())
    assert "--yearly-rows {balance,smir,both}" in out and "--yearly-components SUBSTRINGS" in out


@pytest.mark.parametrize("script, args", [("solve_case.py", ["x.yaml"]),
                                          ("gap_split.py", ["x.yaml", "--schedule", "s.h5"]),
                                          ("lagrange_bound.py", ["x.yaml"]),
                                          ("vehicle_trace.py", ["x.yaml", "--vehicle", "0"])])
def test_the_scripts_refuse_bad_values(script, args):
    for extra in (["--yearly-rows", "all"], ["--yearly-components", "tire"]):
        done = subprocess.run([sys.executable, str(SCRIPTS / script)] + args + extra, capture_output=True,
                              text=True, timeout=120)
        assert done.returncode != 0
        assert "yearly" in done.stderr
