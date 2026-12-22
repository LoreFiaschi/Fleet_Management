"""Trace of one vehicle problem: case_study/scripts/instance/vehicle_trace.py.

Tests on tiny synthetic instances. (a) the summary objective equals the solver's objective for the LP and the MIP
solution and its split adds up to it; (b) the week table has T rows and its values match the solution vectors;
(c) with components, only the kept components appear; (d) the options and the pure table functions (no Gurobi).
The tests that build a model need ``gurobipy``.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from fleet_management.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
import dw_core                                                                  # noqa: E402
import vehicle_trace                                                            # noqa: E402


# ---------------------------------------------------------------------------
# Tiny instances
# ---------------------------------------------------------------------------
def _data(F=3, M=1, L=1, H=(2, 4), mu=None, off=0.0, mu_0=0.1, new=0.05, rho=0.5, repair="ardinf", **changes):
    """Gamma cells with one rate 2; mission increments `mu` of the L components and M missions over the H2 operating
    days, shape (L, M, H2)."""
    H2 = H[1]
    mu = mu if mu is not None else [[[0.17, 0.12, 0.2, 0.15][:H2] + [0.15] * max(0, H2 - 4)] * M] * L
    data = {"F": F, "M": M, "L": L, "H": list(H), "model": "gamma", "repair_model": repair, "encoding": "bigm",
            "tau": 1.0, "epsilon": 0.1, "rho": rho, "mu_0": mu_0, "replacement_mu": new, "mu": mu,
            "mu_off": off, "gamma_beta": 2.0, "gamma_beta_off": 2.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0}
    data.update(changes)
    return data


M2 = [[[0.1, 0.08, 0.12, 0.09], [0.07, 0.11, 0.06, 0.1]]]
CASES = {
    "one_mission": _data(F=2),
    "two_missions": _data(M=2, mu=M2, off=0.01),
    "two_components": _data(L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]]],
                            allow_repair=[True, True], allow_replacement=[True, True], off=0.02, new=0.06,
                            component_names=["battery", "tire"]),
}


def _gp():
    gp = pytest.importorskip("gurobipy")
    if getattr(gp, "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")
    return gp


def _setup(data, i=1, components=None):
    """The model, its split, the prices lambda*, the arguments and the solved vehicle problem of vehicle i: returns a
    dict with cfg, ctx, split, lmbda, args, kept, problem, vlp, mip."""
    _gp()
    import gap_split
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.Params.OutputFlag = 0
    ctx.model.update()
    split = dw_core.split_by_vehicle(ctx.model, cfg.F)
    relaxed = gap_split.solve_lp(ctx.model, 60, 1)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    ctx.model.dispose()
    argv = ["x.yaml", "--vehicle", str(i), "--mip-gap", "0", "--mip-time-limit", "60"]
    if components:
        argv += ["--components", components]
    args = vehicle_trace.build_parser().parse_args(argv)
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    kept = list(range(cfg.L)) if components is None else vehicle_trace.component_indices(components, names)
    problem = dw_core.VehicleProblem(split, i, 1, components=kept if components else None)
    problem.set_prices(lmbda)
    vlp = problem.solve_lp(60)
    mip = problem.solve_mip(60, 0.0)
    assert mip["optimal"]
    return dict(cfg=cfg, ctx=ctx, split=split, lmbda=lmbda, args=args, kept=kept, names=names, problem=problem,
                vlp=vlp, mip=mip, lp_vec=problem.lp_vector)


def _close(a, b):
    return a == pytest.approx(b, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------------------
# (a) the summary objective and its split
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(CASES))
def test_the_summary_objective_equals_the_solver_objective_and_the_split_adds_up(case):
    s = _setup(CASES[case])
    problem = s["problem"]
    for vec, value in ((s["lp_vec"], s["vlp"]), (s["mip"]["solutions"][0], s["mip"]["ObjVal"])):
        summary = vehicle_trace.solution_summary(problem, vec, s["kept"])
        assert _close(summary["objective"], value)
        assert _close(sum(v for key, v in vehicle_trace.cost_terms(problem, vec).items() if key != "objective"),
                      summary["objective"])
        assert "revenue" in summary and "sum x depot" in summary and "sum idle" in summary
    problem.dispose()


def test_the_summary_sums_match_the_vector():
    s = _setup(CASES["two_missions"])
    problem, vec = s["problem"], s["mip"]["solutions"][0]
    summary = vehicle_trace.solution_summary(problem, vec, s["kept"])
    pos = {n: p for p, n in enumerate(problem.names)}
    T, i = s["ctx"].T, problem.i
    assert _close(summary["sum x depot"], sum(vec[pos[f"x[{i},0,{k}]"]] for k in range(T)))
    for j in (1, 2):
        assert _close(summary[f"sum x line {j}"], sum(vec[pos[f"x[{i},{j},{k}]"]] for k in range(T)))
    assert _close(summary["sum idle"], T - sum(vec[pos[f"x[{i},{j},{k}]"]] for j in range(3) for k in range(T)))
    assert _close(summary["sum r, component 0"], sum(v for n, v in zip(problem.names, vec) if n.startswith(f"r[{i},0,")))
    assert _close(summary["sum m, component 0"], sum(v for n, v in zip(problem.names, vec) if n.startswith(f"m[{i},0,")))
    assert summary["weeks with a fractional depot value"] == 0.0              # a MIP solution
    problem.dispose()


# ---------------------------------------------------------------------------
# (b) the week table
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(CASES))
def test_the_week_table_has_T_rows_and_matches_the_vectors(case):
    s = _setup(CASES[case])
    ctx, problem, split, lmbda = s["ctx"], s["problem"], s["split"], s["lmbda"]
    i = problem.i
    pos = {n: p for p, n in enumerate(problem.names)}
    for vec in (s["lp_vec"], s["mip"]["solutions"][0]):
        records = vehicle_trace.week_records(ctx, problem, vec, s["kept"], split)
        assert [rec["k"] for rec in records] == list(range(ctx.T))
        text = vehicle_trace.week_table(records, s["kept"], s["names"], "t")
        assert len(text) == 4 + ctx.T                                          # title, blank, head, rule, rows
        for rec in records:
            k = rec["k"]
            xs = [vec[pos[f"x[{i},{j},{k}]"]] for j in range(ctx.M + 1)]
            assert rec["phase"] == ("transitory" if k < ctx.H1 else "operating")
            assert _close(rec["x0"], xs[0]) and _close(rec["idle"], 1.0 - sum(xs))
            assert _close(rec["revenue"], sum(lmbda[j, k] * xs[j] for j in range(1, ctx.M + 1)))
            assert _close(rec["xline"], max(xs[1:]))
            for l in s["kept"]:
                m, r, mu, inc, cap = rec["comp"][l]
                assert _close(mu, vec[pos[f"mu[{i},{l},{k}]"]])
                for value, family in ((m, "m"), (r, "r")):
                    if f"{family}[{i},{l},{k}]" in pos:
                        assert _close(value, vec[pos[f"{family}[{i},{l},{k}]"]])
                    else:
                        assert value is None
    problem.dispose()


def test_the_increment_of_the_week_is_the_missions_weighted_by_x_plus_the_off_mission_value():
    data = CASES["two_missions"]
    s = _setup(data)
    ctx, problem = s["ctx"], s["problem"]
    i = problem.i
    vec = s["lp_vec"]
    pos = {n: p for p, n in enumerate(problem.names)}
    records = vehicle_trace.week_records(ctx, problem, vec, s["kept"], s["split"])
    profile, off = data["mu"][0], data["mu_off"]
    for rec in records:
        k = rec["k"]
        if k < ctx.H1:
            continue
        h = (k - ctx.H1) % ctx.H2
        xs = [vec[pos[f"x[{i},{j},{k}]"]] for j in (1, 2)]
        expected = sum(profile[j][h] * xs[j] for j in range(2)) + off * (1.0 - sum(xs))
        assert _close(rec["comp"][0][3], expected)
    problem.dispose()


def test_the_depot_weeks_are_those_with_a_depot_share():
    s = _setup(CASES["two_components"])
    ctx, problem = s["ctx"], s["problem"]
    i = problem.i
    pos = {n: p for p, n in enumerate(problem.names)}
    vec = s["lp_vec"]
    records = vehicle_trace.week_records(ctx, problem, vec, s["kept"], s["split"])
    found = vehicle_trace.depot_weeks(records, s["kept"])
    expected = [k for k in range(ctx.T) if vec[pos[f"x[{i},0,{k}]"]] > 1e-6]
    assert [row[0] for row in found] == expected
    for k, x0, total, largest, count, mission in found:
        rm = [sum(vec[pos[n]] for n in (f"r[{i},{l},{k}]", f"m[{i},{l},{k}]") if n in pos) for l in s["kept"]]
        assert _close(total, sum(rm)) and _close(largest, max(rm)) and count == sum(1 for v in rm if v > 1e-6)
        assert mission == (sum(vec[pos[f"x[{i},{j},{k}]"]] for j in range(1, ctx.M + 1)) > 1e-6)
    problem.dispose()


# ---------------------------------------------------------------------------
# (c) only the kept components appear
# ---------------------------------------------------------------------------
def test_with_components_only_the_kept_components_appear():
    s = _setup(CASES["two_components"], components="tire")
    assert s["kept"] == [1] and s["args"].components == "tire"
    problem, vec, ctx = s["problem"], s["mip"]["solutions"][0], s["ctx"]
    summary = vehicle_trace.solution_summary(problem, vec, s["kept"])
    assert "sum r, component 1" in summary and "sum m, component 1" in summary
    assert not any("component 0" in key for key in summary)
    records = vehicle_trace.week_records(ctx, problem, vec, s["kept"], s["split"])
    assert all(set(rec["comp"]) == {1} for rec in records)
    lp_records = vehicle_trace.week_records(ctx, problem, s["lp_vec"], s["kept"], s["split"])
    mip = s["mip"]
    lines = vehicle_trace.report_lines(s["args"], ctx, s["names"], s["kept"], problem, s["vlp"],
                                       vehicle_trace.solution_summary(problem, s["lp_vec"], s["kept"]), lp_records, mip,
                                       summary, records)
    text = "\n".join(lines)
    assert "1 (tire)" in text and "m tire" in text and "mu tire" in text
    assert "battery" not in text and "component 0" not in text
    assert "# Depot weeks of the LP" in text and "# Difference LP minus MIP" in text and "LP - MIP" in text
    problem.dispose()


# ---------------------------------------------------------------------------
# (d) the options and the pure functions (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_options_parse():
    args = vehicle_trace.build_parser().parse_args(
        ["x.yaml", "--vehicle", "44", "--components", "tire", "--mip-time-limit", "30", "--mip-gap", "1e-4",
         "--threads", "4", "--relaxation-rows", "--v3-form", "drop", "--out", "r.md", "--gurobi-param", "A=1"])
    assert args.vehicle == 44 and args.components == "tire" and args.mip_time_limit == 30.0 and args.mip_gap == 1e-4
    assert args.threads == 4 and args.relaxation_rows and args.v3_form == "drop" and args.out == "r.md"
    assert args.gurobi_param == ["A=1"]
    defaults = vehicle_trace.build_parser().parse_args(["x.yaml", "--vehicle", "0"])
    assert defaults.components is None and defaults.mip_gap == 1e-6 and defaults.mip_time_limit == 600.0
    assert not defaults.relaxation_rows and defaults.out is None


def test_the_script_lists_its_options_and_needs_a_vehicle():
    script = str(SCRIPTS / "vehicle_trace.py")
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=120).stdout
    for option in ("--vehicle", "--components", "--mip-time-limit", "--mip-gap", "--threads", "--out"):
        assert option in out
    done = subprocess.run([sys.executable, script, "x.yaml"], capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "--vehicle" in done.stderr


def test_the_tables_of_made_up_records():
    rec = {"k": 3, "phase": "operating", "revenue": 12.5, "line": None, "xline": 0.0, "x0": 0.4, "idle": 0.1,
           "share": 0.5, "comp": {1: (0.3, 0.2, 0.7, 0.05, 0.9), 2: (None, 0.0, 0.1, None, None)}}
    table = vehicle_trace.week_table([rec], [1, 2], ["a", "b", "c"], "title")
    assert table[0] == "title" and table[2].count("|") == table[4].count("|") and "m c" in table[2]
    assert "| 3 | operating | 12.5 | - | 0 | 0.4 | 0.1 | 0.3 | 0.2 | 0.7 | 0.05 | 0.9 | - | 0 | 0.1 | - | - |" in table[4]
    assert vehicle_trace.depot_weeks([rec], [1, 2]) == [(3, 0.4, 0.5, 0.5, 1, True)]
    assert vehicle_trace.depot_weeks([dict(rec, x0=0.0)], [1, 2]) == []
    diff = vehicle_trace.difference_table({"objective": 5.0, "a": 1.0}, {"objective": 7.0, "b": 2.0})
    assert "| objective | 5 | 7 | -2 |" in diff and "| a | 1 | - | - |" in diff and "| b | - | 2 | - |" in diff
