"""Split the gap between the LP relaxation and a schedule by cost term and component.

Usage: python gap_split.py INPUT --schedule RESULT.h5 [--relaxation-rows] [--symmetry-breaking]
       [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}] [--v3-form {plus,drop}]
       [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE] [--expected-cost EUR]
       [--window-rows LENGTHS] [--window-components SUBSTRINGS] [--yearly-rows {balance,smir,both}]
       [--yearly-components SUBSTRINGS] [--threads N] [--time-limit SECONDS] [--out REPORT.md]

The model is built as solve_case.py builds it (the same run options, the original cost coefficients, no tie-break).
Step 1, the LP: the model is relaxed (Model.relax) and solved by the barrier method with crossover; the objective
at its solution is split by cost term and component.
Step 2, the schedule: the binaries of RESULT.h5 are read as solve_case.py --start reads them and mapped onto the
model by apply_binary_warm_start (day mapping, relabelling with --symmetry-breaking, selectors); every binary that
gets a value is fixed to it (lb = ub) and the remaining model is solved. Its objective must equal the true cost of
the schedule within a relative 1e-6: --expected-cost EUR, else the attribute "objective" of RESULT.h5. A result
file of a run with --tie-break holds the perturbed objective, so give --expected-cost for it (the line "true cost
of the best schedule" of the log).
The terms are named by the variables of the model's objective: the depot term (x[i,0,k]), the repair term (z) and
the replacement term (r) per component, every other variable family by its name, and the objective constant.
The report is a Markdown table term x component with the LP value, the schedule value, the difference and its
share of the gap (difference over the total difference), sorted by share, and the counts of the binaries r, m and
the depot binaries x[i,0,k] in the LP and in the schedule. The script writes no model or solution file.
--trace BUS,COMP (repeatable) and --trace-auto N add a trace of cells: for each cell, the constants of its rows
(M_s, M^m_s, the repair factor a, s_new, the cap, the largest weekly increment), then for the LP and for the
schedule one row per week of the model's time line (assignment, m, r, each tracked state and its weekly increment,
the cap row's left and right side, z, the tight rows) and a summary (weeks with a fractional r or m, sums, the
largest drop of the state in one week and the tight rows that allow it). BUS and COMP are 0-based, as in the
variable names (with --symmetry-breaking, the relabelled buses). --trace-auto N takes the N cells among the tire
components (names with "tire") with the largest sum of r in the schedule minus the sum in the LP. The tables go
into the report after the other tables. Without the options nothing changes.
--window-rows LENGTHS (a comma list, for example 1,2,4,8,13) and --window-components SUBSTRINGS (a comma list of
substrings of the component names; default all) add the window rows of window_rows.py to the model after the build,
before the relaxation, so the LP and the model with the schedule fixed both have them. The report gets a section
"Window rows": the options, the cells used and skipped, and per length the rows, the nonzeros, the rows tight at
the LP solution and the rows tight at the schedule (slack below 1e-7), and the largest violation (it must be at
most 1e-6). The same counts go to the log. Without the options nothing changes.
--yearly-rows {balance,smir,both} and --yearly-components SUBSTRINGS add the yearly wear rows of yearly_rows.py in the
same way; the report gets a section "Yearly rows": the statistics, per kind the rows, nonzeros, tight rows at the LP
solution and at the schedule, the largest violation, and b and f of the rounding cut of each cell.
"""
import argparse
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solve_case import load_source, parse_gurobi_param, prepare_start       # noqa: E402
from window_rows import (add_window_rows, parse_window_components, parse_window_lengths,   # noqa: E402
                         stats_lines, window_row_slack)
from yearly_rows import (add_arguments as add_yearly_arguments, add_yearly_rows, cell_lines,   # noqa: E402
                         check_arguments as check_yearly_arguments, stats_lines as yearly_stats_lines,
                         yearly_row_slack)

VAR_KEY = re.compile(r"^([A-Za-z]+)\[(\d+),(\d+),(\d+)\]$")
TOL = 1e-6


def term_of(name):
    """(term, component l or None) of the variable `name` in the objective.

    x[i,0,k] is the depot term, z[i,l,k] the repair term and r[i,l,k] the replacement term (component l);
    any other variable is named by its family: the name before the first "[", or the whole name (u)."""
    m = VAR_KEY.match(name)
    if m:
        family, a, b, k = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if family == "x" and b == 0:
            return "depot", None
        if family == "z":
            return "repair", b
        if family == "r":
            return "replacement", b
        return f"other: {family}", (b if family != "x" else None)
    return f"other: {name.split('[')[0]}", None


def objective_split(model):
    """Value of the objective at the solution of `model`: dict (term, component) -> value.

    Read from the coefficients of Model.getObjective and the values X of the variables; the objective
    constant ObjCon is the entry ("constant", None)."""
    expr = model.getObjective()
    parts = defaultdict(float)
    for t in range(expr.size()):
        var = expr.getVar(t)
        parts[term_of(var.VarName)] += expr.getCoeff(t) * var.X
    parts["constant", None] += float(model.ObjCon)
    return dict(parts)


def binary_counts(model, L):
    """Counts of the binaries at the solution: per component l the families r and m, and the depot binaries.

    Returns {("r", l) or ("m", l) or ("depot", None): (count, fractional, at one, sum)}."""
    values = defaultdict(list)
    for var in model.getVars():
        m = VAR_KEY.match(var.VarName)
        if not m:
            continue
        family, b = m.group(1), int(m.group(3))
        if family in ("r", "m"):
            values[family, b].append(var.X)
        elif family == "x" and b == 0:
            values["depot", None].append(var.X)
    counts = {}
    for key, vals in values.items():
        counts[key] = (len(vals), sum(1 for v in vals if TOL < v < 1.0 - TOL),
                       sum(1 for v in vals if v >= 1.0 - TOL), float(sum(vals)))
    return counts


def build_model(data):
    """The model of `data` as solve_case.py builds it (the library's build_fleet), and the configuration."""
    from fleet_management.config import load_config
    from fleet_management.degradation_model import base

    cfg = load_config(data)
    t0 = time.perf_counter()
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    print(f"model built in {time.perf_counter() - t0:.1f} s: rows {ctx.model.NumConstrs}, "
          f"columns {ctx.model.NumVars}, integer columns {ctx.model.NumIntVars}", flush=True)
    return cfg, ctx


def solve_lp(model, time_limit, threads):
    """Relax `model`, solve the LP by the barrier method with crossover, return the solved relaxed model."""
    relaxed = model.relax()
    relaxed.Params.OutputFlag = 1
    relaxed.Params.TimeLimit = float(time_limit)
    relaxed.Params.Threads = int(threads)
    relaxed.Params.Method = 2
    relaxed.Params.Crossover = -1
    relaxed.update()
    start = time.perf_counter()
    relaxed.optimize()
    print(f"LP: status {relaxed.Status} (2 is optimal), {time.perf_counter() - start:.1f} s", flush=True)
    if relaxed.Status != 2:
        raise SystemExit(f"the LP is not solved to optimality (status {relaxed.Status})")
    return relaxed


def fix_schedule(ctx, source):
    """Map `source` onto the model, fix every binary that gets a value, return (fixed, unfixed integer count)."""
    from gurobipy import GRB
    from fleet_management.degradation_model import base

    report = base.apply_binary_warm_start(ctx, source, "start")
    print(f"schedule mapped: {report}", flush=True)
    if not report["applied"]:
        raise SystemExit("the schedule file gives no value to any variable (no x in it?)")
    model = ctx.model
    model.update()
    fixed = unfixed = 0
    for var in model.getVars():
        if var.VType not in (GRB.BINARY, GRB.INTEGER):
            continue
        value = float(var.Start)
        if abs(value) >= GRB.INFINITY:
            unfixed += 1
            continue
        value = float(round(value))
        var.LB = value
        var.UB = value
        fixed += 1
    model.update()
    print(f"binaries fixed: {fixed}; integer variables left free (no value in the schedule): {unfixed}",
          flush=True)
    return fixed, unfixed


def solve_fixed(model, time_limit, threads):
    """Solve the model with the binaries fixed (MIPGap 0), return it solved."""
    model.Params.OutputFlag = 1
    model.Params.TimeLimit = float(time_limit)
    model.Params.Threads = int(threads)
    model.Params.MIPGap = 0.0
    start = time.perf_counter()
    model.optimize()
    print(f"schedule: status {model.Status} (2 is optimal), solutions {model.SolCount}, "
          f"{time.perf_counter() - start:.1f} s", flush=True)
    if model.Status != 2 or model.SolCount == 0:
        raise SystemExit(f"the model with the schedule fixed is not solved to optimality (status {model.Status})")
    return model


def expected_cost(schedule_path, given):
    """The true cost of the schedule: the given value, else the attribute "objective" of the result file."""
    if given is not None:
        return float(given), "--expected-cost"
    import h5py
    with h5py.File(schedule_path, "r") as f:
        if "objective" not in f.attrs:
            raise SystemExit("the result file has no attribute 'objective': give --expected-cost")
        return float(f.attrs["objective"]), "attribute 'objective' of the result file"


def label(key, names):
    """Row label of the key (term, component)."""
    term, l = key
    if l is None:
        return term
    return f"{term}, {names[l] if l < len(names) else l}"


def window_lines(args, stats, lp_slack, sc_slack):
    """The section "Window rows" of the report as Markdown lines: options, cells used and skipped, and per length the
    rows, the nonzeros, the rows tight at the LP solution and at the schedule, and the largest violations."""
    out = ["", "# Window rows", "",
           f"- options: --window-rows {','.join(str(h) for h in stats['lengths'])}, --window-components "
           f"{'all' if stats['components'] is None else ','.join(stats['components'])}",
           f"- cells used {stats['cells_used']}, not selected {stats['cells_not_selected']}, skipped "
           f"{sum(stats['cells_skipped'].values())}"]
    for reason, n in sorted(stats["cells_skipped"].items()):
        out.append(f"  - skipped ({reason}): {n}")
    out += ["", "A row is tight when its slack is below 1e-7.", "",
            "| length | rows | nonzeros | tight at the LP solution | tight at the schedule | largest violation LP / schedule |",
            "|---:|---:|---:|---:|---:|---|"]
    for h in stats["lengths"]:
        lp, sc = lp_slack.get(h), sc_slack.get(h)
        out.append(f"| {h} | {stats['rows'][h]} | {stats['nonzeros'][h]} | {'-' if lp is None else lp['tight']} | "
                   f"{'-' if sc is None else sc['tight']} | "
                   f"{'-' if lp is None else format(lp['max_violation'], '.3g')} / "
                   f"{'-' if sc is None else format(sc['max_violation'], '.3g')} |")
    return out


def yearly_lines(stats, lp_slack, sc_slack):
    """The section "Yearly rows" of the report as Markdown lines: the statistics of add_yearly_rows, then per kind the
    rows, the nonzeros, the rows tight at the LP solution and at the schedule, and the largest violations."""
    out = ["", "# Yearly rows", ""] + [f"- {line.strip()}" for line in yearly_stats_lines(stats)]
    out += ["", "A row is tight when its activity is within 1e-7 of its right-hand side.", "",
            "| kind | rows | nonzeros | tight at the LP solution | tight at the schedule | largest violation LP / schedule |",
            "|---|---:|---:|---:|---:|---|"]
    for kind in ("balance", "smir"):
        if not stats["rows"][kind]:
            continue
        lp, sc = lp_slack.get(kind), sc_slack.get(kind)
        out.append(f"| {kind} | {stats['rows'][kind]} | {stats['nonzeros'][kind]} | {'-' if lp is None else lp['tight']} | "
                   f"{'-' if sc is None else sc['tight']} | "
                   f"{'-' if lp is None else format(lp['max_violation'], '.3g')} / "
                   f"{'-' if sc is None else format(sc['max_violation'], '.3g')} |")
    cells = cell_lines(stats)
    return out + (["", "Rounding cut of each cell:", ""] + cells if cells else [])


def report_lines(args, names, lp_obj, sc_obj, lp_split, sc_split, lp_counts, sc_counts, expected, source_of_expected):
    """The report as a list of Markdown lines."""
    keys = sorted(set(lp_split) | set(sc_split))
    diff = {key: sc_split.get(key, 0.0) - lp_split.get(key, 0.0) for key in keys}
    total = sum(diff.values())
    rows = sorted(keys, key=lambda key: -(diff[key] / total if total else 0.0))
    gap = sc_obj - lp_obj
    out = [f"# Gap split by cost term and component",
           "",
           f"- input: `{args.input}`; schedule: `{args.schedule}`",
           f"- run options: relaxation_rows {args.relaxation_rows}, relaxation_set {args.relaxation_set}, "
           f"symmetry_breaking {args.symmetry_breaking}, v3_offmission {args.v3_offmission}, "
           f"v3_form {args.v3_form}, mean_dynamics {args.mean_dynamics}, gurobi_param {args.gurobi_param}",
           f"- LP objective: {lp_obj:.10g}",
           f"- schedule objective (binaries fixed): {sc_obj:.10g}; true cost expected {expected:.10g} "
           f"({source_of_expected}); relative difference {abs(sc_obj - expected) / max(abs(expected), 1.0):.3g}",
           f"- gap, schedule minus LP: {gap:.10g}; relative to the schedule: {100 * gap / sc_obj:.3f} %",
           "",
           "| term | LP value | schedule value | difference | share of the gap |",
           "|---|---:|---:|---:|---:|"]
    for key in rows:
        share = 100 * diff[key] / total if total else float("nan")
        out.append(f"| {label(key, names)} | {lp_split.get(key, 0.0):.6g} | {sc_split.get(key, 0.0):.6g} | "
                   f"{diff[key]:.6g} | {share:.2f} % |")
    out.append(f"| total | {sum(lp_split.values()):.6g} | {sum(sc_split.values()):.6g} | {total:.6g} | 100 % |")
    out += ["",
            "Counts of the binaries (count, fractional in 1e-6..1-1e-6, at 1, sum): LP / schedule.",
            "",
            "| binaries | LP | schedule |",
            "|---|---|---|"]
    for key in sorted(set(lp_counts) | set(sc_counts), key=lambda k: (k[0], -1 if k[1] is None else k[1])):
        fam, l = key
        text = {"r": "replacement r", "m": "repair m", "depot": "depot x[i,0,k]"}[fam]
        name = text if l is None else f"{text}, {names[l] if l < len(names) else l}"

        def cell(counts):
            if key not in counts:
                return "-"
            n, fr, one, s = counts[key]
            return f"{n}, {fr}, {one}, {s:.6g}"
        out.append(f"| {name} | {cell(lp_counts)} | {cell(sc_counts)} |")
    return out


class Values:
    """Values of the variables and rows of one solved model, looked up by name."""

    def __init__(self, model):
        self.model = model
        self.cache = {}

    def x(self, name):
        """Value X of the variable `name`."""
        return float(self.model.getVarByName(name).X)

    def row(self, name):
        """The linear row `name` as a dict (terms name -> coefficient, lhs, rhs, sense, slack), or None.

        lhs is the value of the left-hand side; slack is rhs - lhs for <=, lhs - rhs for >=, minus the
        absolute difference for =; all are computed from the coefficients and the values X."""
        if name not in self.cache:
            constr = self.model.getConstrByName(name)
            if constr is None:
                self.cache[name] = None
            else:
                expr = self.model.getRow(constr)
                terms, lhs = {}, 0.0
                for t in range(expr.size()):
                    var = expr.getVar(t)
                    terms[var.VarName] = expr.getCoeff(t)
                    lhs += expr.getCoeff(t) * var.X
                rhs, sense = float(constr.RHS), constr.Sense
                slack = (rhs - lhs if sense == "<" else lhs - rhs if sense == ">" else -abs(lhs - rhs))
                self.cache[name] = {"terms": terms, "lhs": lhs, "rhs": rhs, "sense": sense, "slack": slack}
        return self.cache[name]


ROW_KINDS = (("carry", "{q}_carry"), ("v1", "v1_{q}"), ("v2", "v2_{q}"), ("repair", "{q}_repair"),
             ("repl_lb", "{q}_repl_lb"), ("repl_ub", "{q}_repl_ub"))   # row names of a tracked quantity q
ROW_LOWER = ("carry", "v1", "repair", "v2", "repl_lb")                # the rows that bound the state from below
CAP_ROWS = ("rel", "v_max_user")                                      # name prefixes of the linear cap rows
PROFILE_KEY = {"mu": "mu", "v": "v"}                                  # tracked quantity -> increment profile
TIGHT = 1e-7


def replacement_sums(model):
    """Sum of the replacement binaries r[i,l,k] per cell (i, l) at the solution of `model`."""
    sums = defaultdict(float)
    for var in model.getVars():
        m = VAR_KEY.match(var.VarName)
        if m and m.group(1) == "r":
            sums[int(m.group(2)), int(m.group(3))] += var.X
    return sums


def pick_cells(args, ctx, names, lp_model, sc_model):
    """The cells (i, l) to trace: those of --trace, then the --trace-auto cells.

    --trace-auto N: among the tire components (name with "tire", else all components) the N cells with the
    largest difference between the sum of r in the schedule and in the LP."""
    cells = []
    for text in args.trace:
        try:
            i, l = (int(t) for t in text.split(","))
        except ValueError:
            raise SystemExit(f"--trace {text!r}: expected BUS,COMP (two integers)")
        if not (0 <= i < ctx.F and 0 <= l < ctx.L):
            raise SystemExit(f"--trace {text}: bus must be in 0..{ctx.F - 1} and component in 0..{ctx.L - 1}")
        if (i, l) not in cells:
            cells.append((i, l))
    if args.trace_auto:
        tires = [l for l, name in enumerate(names) if "tire" in name.lower()]
        if not tires:
            print("--trace-auto: no component name contains 'tire'; all components are candidates", flush=True)
            tires = list(range(ctx.L))
        lp_sums, sc_sums = replacement_sums(lp_model), replacement_sums(sc_model)
        cand = [(sc_sums.get((i, l), 0.0) - lp_sums.get((i, l), 0.0), i, l)
                for i in range(ctx.F) for l in tires if ctx.allow_replacement[i, l]]
        cand.sort(key=lambda t: (-t[0], t[1], t[2]))
        for diff, i, l in cand[:args.trace_auto]:
            print(f"--trace-auto: cell (bus {i}, component {l}): sum r schedule minus LP = {diff:.6g}", flush=True)
            if (i, l) not in cells:
                cells.append((i, l))
    return cells


def state_prev(ctx, vals, i, l, q, k):
    """The previous state that the rows of week k read: the initial value, the start of the repetition y, or the
    state of week k - 1 (as add_quantity_rows does)."""
    if k == 0:
        return float(ctx.initial[q][i, l])
    if k == ctx.H1:
        return vals.x(ctx.start_vars[q][i, l].VarName)
    return vals.x(ctx.state_vars[q][i, l, k - 1].VarName)


def week_increment(ctx, vals, i, l, q, k):
    """Increment of the tracked quantity q in week k as the model uses it (base.day_increment): the mission
    increments weighted by x plus the off-mission value times one minus the number of missions; None if q has
    no increment profile here."""
    key = PROFILE_KEY.get(q)
    if key is None or key not in ctx.profiles:
        return None
    rk = ctx.vday(k)
    total, count = 0.0, 0.0
    for j in range(1, ctx.M + 1):
        xv = vals.x(f"x[{i},{j},{rk}]")
        total += ctx.increment(key, i, j, l, k) * xv
        count += xv
    return total + ctx.off_increment(key, i, l, k) * (1.0 - count)


def row_increments(ctx, vals, i, l, q, k):
    """The increments of the missions in week k read from the coefficients of the model's rows: dict j -> value.

    The first of the carry row, V1 (if it has no removed-degradation variable), the removal-form state row and
    the definition row of the removed degradation holds the term -(value_j - off) x_j; None if no row is found."""
    key = PROFILE_KEY.get(q)
    if key is None or key not in ctx.profiles:
        return None
    rk = ctx.vday(k)
    for prefix in (f"{q}_carry", f"v1_{q}", "rm_state", "rdef"):
        row = vals.row(f"{prefix}_{i}_{l}_{k}")
        if row is None or any(name.startswith("rdeg[") for name in row["terms"]) and prefix != "rdef":
            continue
        off = ctx.off_increment(key, i, l, k)
        return {j: off - row["terms"].get(f"x[{i},{j},{rk}]", 0.0) for j in range(1, ctx.M + 1)}
    return None


def tight_rows(vals, i, l, k, quantities):
    """The rows of week k of the cell with slack below TIGHT: list of (label, slack)."""
    found = []
    for q in quantities:
        for kind, pattern in ROW_KINDS:
            row = vals.row(f"{pattern.format(q=q)}_{i}_{l}_{k}")
            if row is not None and abs(row["slack"]) < TIGHT:
                found.append((f"{q}.{kind}", row["slack"]))
    for kind in ("z", "v3", "rm_z"):
        row = vals.row(f"{kind}_{i}_{l}_{k}")
        if row is not None and abs(row["slack"]) < TIGHT:
            found.append((kind, row["slack"]))
    return found


def trace_solution(ctx, vals, i, l, quantities):
    """The weeks of the cell (i, l) at the solution held by `vals`: (records, summary dict)."""
    records = []
    for k in range(ctx.Tv(i, l)):
        rk = ctx.vday(k)
        weights = [(vals.x(f"x[{i},{j},{rk}]"), j) for j in range(1, ctx.M + 1)]
        xj, jstar = max(weights)
        m_var, r_var = ctx.xm(i, l, k), ctx.xr(i, l, k)
        rec = {"k": k, "j": jstar if xj > TOL else None, "xj": xj, "x0": vals.x(f"x[{i},0,{rk}]"),
               "m": None if isinstance(m_var, float) else vals.x(m_var.VarName),
               "r": None if isinstance(r_var, float) else vals.x(r_var.VarName),
               "z": vals.x(ctx.z_var[i, l, k].VarName) if (i, l, k) in ctx.z_var else None,
               "state": {}, "caps": [], "tight": tight_rows(vals, i, l, k, quantities)}
        for q in quantities:
            rec["state"][q] = (vals.x(ctx.state_vars[q][i, l, k].VarName), week_increment(ctx, vals, i, l, q, k),
                               state_prev(ctx, vals, i, l, q, k))
        for prefix in CAP_ROWS:
            row = vals.row(f"{prefix}_{i}_{l}_{k}")
            if row is not None:
                rec["caps"].append((prefix, row["lhs"], row["rhs"]))
        records.append(rec)
    fr = lambda v: v is not None and TOL < v < 1.0 - TOL
    r_all = [vals.x(var.VarName) for key, var in (ctx.r_rep or {}).items() if key[0] == i and key[1] == l]
    m_all = [vals.x(var.VarName) for key, var in ctx.m_rep.items() if key[0] == i and key[1] == l]
    summary = {"frac_r": sum(1 for v in r_all if fr(v)), "n_r": len(r_all), "sum_r": sum(r_all),
               "frac_m": sum(1 for v in m_all if fr(v)), "n_m": len(m_all), "sum_m": sum(m_all), "drops": {}}
    for q in quantities:
        best = max(records, key=lambda rec: rec["state"][q][2] - rec["state"][q][0])
        drop = best["state"][q][2] - best["state"][q][0]
        lower = [f"{label} ({slack:.3g})" for label, slack in best["tight"]
                 if label.startswith(f"{q}.") and label.split(".")[1] in ROW_LOWER]
        summary["drops"][q] = (drop, best["k"], ", ".join(lower) if lower else "no lower row is tight")
    return records, summary


def fmt(v):
    """A number for a table cell, or - for None."""
    return "-" if v is None else f"{v:.6g}"


def render_constants(ctx, vals, i, l, quantities, names):
    """Lines with the constants that the rows use for the cell, read from the model's coefficients."""
    Tv = ctx.Tv(i, l)
    k1 = next((k for k in range(1, Tv) if k != ctx.H1), None)
    r_name = None if k1 is None or isinstance(ctx.xr(i, l, k1), float) else ctx.xr(i, l, k1).VarName
    m_name = None if k1 is None or isinstance(ctx.xm(i, l, k1), float) else ctx.xm(i, l, k1).VarName
    out = [f"Constants of the rows of cell (bus {i}, component {l}, {names[l] if l < len(names) else l}), read from "
           f"the coefficients of the rows of week {k1}:", ""]
    for q in quantities:
        def row(kind, k=k1):
            return vals.row(f"{dict(ROW_KINDS)[kind].format(q=q)}_{i}_{l}_{k}") if k is not None else None

        def coef(rw, name):
            return None if rw is None or name is None or name not in rw["terms"] else rw["terms"][name]
        carry = row("carry") or row("v1")
        m_big = coef(carry, r_name)
        if m_big is None:
            m_big = coef(carry, m_name)                      # a cell without replacement
        m_big = None if m_big is None else abs(m_big)
        m_rep = coef(row("v1"), m_name)
        rep = row("repair")
        a = None if rep is None or k1 is None else coef(rep, ctx.state_vars[q][i, l, k1 - 1].VarName)
        lb = row("repl_lb")
        s_new = None if lb is None or m_big is None else lb["rhs"] + m_big
        caps = [(p, vals.row(f"{p}_{i}_{l}_{k1}")) for p in CAP_ROWS if k1 is not None]
        caps = [f"{p}: rhs {rw['rhs']:.6g}, coefficients " + ", ".join(f"{c:.6g} {n}" for n, c in rw["terms"].items())
                for p, rw in caps if rw is not None]
        key = PROFILE_KEY.get(q)
        peak = peak_rows = None
        if key in ctx.profiles:
            peak = max([ctx.increment(key, i, j, l, k) for k in range(Tv) for j in range(1, ctx.M + 1)
                        if ctx.eligible[i, j - 1]] or [0.0])
            per_week = [row_increments(ctx, vals, i, l, q, k) for k in range(Tv)]
            if all(w is not None for w in per_week):
                peak_rows = max([w[j] for w in per_week for j in range(1, ctx.M + 1) if ctx.eligible[i, j - 1]]
                                or [0.0])
        out.append(f"- quantity `{q}`: M_s (r coefficient of the carry or V1 row) = {fmt(m_big)}; "
                   f"M^m_s (m coefficient of V1) = {fmt(None if m_rep is None else abs(m_rep))}; "
                   f"repair factor a (minus the coefficient of the previous state in the repair row) = "
                   f"{fmt(None if a is None else -a)}; s_new (rhs of the replacement row plus M_s) = {fmt(s_new)}; "
                   f"largest weekly increment over the eligible lines: from the rows {fmt(peak_rows)}, from the "
                   f"profiles {fmt(peak)}; cap row(s): {'; '.join(caps) if caps else '-'}")
        if m_rep is None:
            out[-1] += " (no V1 row: M^m_s is not used)"
    return out


def render_table(ctx, records, quantities, title):
    """The week table of one solution as Markdown lines."""
    head = ["k", "phase", "mission j", "x[i,j,k]", "x[i,0,k]", "m", "r"]
    for q in quantities:
        head += [q, f"inc {q}"]
    head += ["cap qty", "cap", "z", "tight rows (slack)"]
    out = [title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rec in records:
        k = rec["k"]
        if k < ctx.H1:
            phase = "trans"
        else:
            c, d = divmod(k - ctx.H1, ctx.H2)
            phase = f"c{c + 1} start" if d == 0 else f"c{c + 1}"
            if k == ctx.H1 and k > 0:
                phase += " (reads y)"
        cells = [str(k), phase, "-" if rec["j"] is None else str(rec["j"]), fmt(rec["xj"]), fmt(rec["x0"]),
                 fmt(rec["m"]), fmt(rec["r"])]
        for q in quantities:
            cells += [fmt(rec["state"][q][0]), fmt(rec["state"][q][1])]
        cells += ["; ".join(f"{fmt(lhs)}" for p, lhs, rhs in rec["caps"]) or "-",
                  "; ".join(f"{fmt(rhs)}" for p, lhs, rhs in rec["caps"]) or "-", fmt(rec["z"]),
                  ", ".join(f"{label} ({slack:.3g})" for label, slack in rec["tight"]) or "-"]
        out.append("| " + " | ".join(cells) + " |")
    return out


def trace_cells(ctx, names, cells, lp_model, sc_model):
    """Trace each cell in the LP and in the schedule: returns (report lines, console summary lines)."""
    lp_vals, sc_vals = Values(lp_model), Values(sc_model)
    out = ["", "# Trace of cells", "",
           "Week k = 0, 1, ... of the model's time line: the transitory weeks, then each cycle's operating weeks. "
           "Week H1 reads the start of the repetition y (its value is printed below each table). "
           "mission j is the one with the largest x[i,j,k]; inc q is the increment of the week as the model uses it "
           "(missions weighted by x plus the off-mission value); cap qty and cap are the left-hand side and the "
           "right-hand side of the reliability row; a row is tight when its slack is below 1e-7.", ""]
    console = []
    for i, l in cells:
        name = names[l] if l < len(names) else str(l)
        quantities = [q for q in ("mu", "v", "R", "K") if (i, l, 0) in ctx.state_vars[q]]
        out += [f"## Cell (bus {i}, component {l}, {name})", ""]
        out += render_constants(ctx, lp_vals, i, l, quantities, names) + [""]
        for label, vals in (("LP", lp_vals), ("schedule", sc_vals)):
            records, summ = trace_solution(ctx, vals, i, l, quantities)
            ys = ", ".join(f"y_{q} = {fmt(vals.x(ctx.start_vars[q][i, l].VarName))}" for q in quantities)
            out += render_table(ctx, records, quantities, f"### {label}") + ["", f"Start of the repetition: {ys}", ""]
            drops = "; ".join(f"{q}: {fmt(d)} in week {k} ({cause})" for q, (d, k, cause) in summ["drops"].items())
            line = (f"{label}: weeks with fractional r {summ['frac_r']} of {summ['n_r']}, fractional m {summ['frac_m']} "
                    f"of {summ['n_m']}, sum r {summ['sum_r']:.6g}, sum m {summ['sum_m']:.6g}; largest drop of the "
                    f"state in one week: {drops}")
            out += [f"Summary {label}: {line[len(label) + 2:]}", ""]
            console.append(f"cell (bus {i}, component {l}, {name}) {line}")
            for q in quantities:                              # the carry check: rows against the profiles
                diffs = []
                for rec in records:
                    inc_rows = row_increments(ctx, vals, i, l, q, rec["k"])
                    if inc_rows is not None and rec["state"][q][1] is not None:
                        rk = ctx.vday(rec["k"])
                        off = ctx.off_increment(PROFILE_KEY[q], i, l, rec["k"])
                        total = off + sum((inc_rows[j] - off) * vals.x(f"x[{i},{j},{rk}]") for j in range(1, ctx.M + 1))
                        diffs.append(abs(total - rec["state"][q][1]))
                if diffs:
                    out.append(f"Check {label}, {q}: largest difference between the increment read from the rows and "
                               f"the increment of the table, over the weeks: {max(diffs):.3g}.")
                    out.append("")
    return out, console


def main():
    parser = argparse.ArgumentParser(description="Split the gap between the LP relaxation and a schedule by cost term.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--schedule", required=True, metavar="RESULT.h5", help="result file (.h5) of the schedule")
    parser.add_argument("--expected-cost", type=float, default=None, metavar="EUR",
                        help="true cost of the schedule (default: the attribute objective of the result file)")
    parser.add_argument("--time-limit", type=float, default=3600.0, help="Gurobi time limit of each solve, in seconds")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--symmetry-breaking", action="store_true", help="run option symmetry_breaking = true")
    parser.add_argument("--relaxation-rows", action="store_true", help="run option relaxation_rows = true")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES", help="run option relaxation_row_set")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None, help="run option v3_offmission")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="run option v3_form")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None, help="run option mean_dynamics")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="Gurobi parameter NAME to VALUE; repeatable")
    parser.add_argument("--trace", action="append", default=[], metavar="BUS,COMP",
                        help="trace the cell (bus, component), 0-based as in the variable names, week by week in the "
                             "LP and in the schedule; repeatable")
    parser.add_argument("--trace-auto", type=int, default=0, metavar="N",
                        help="trace the N tire cells with the largest difference between the schedule's and the LP's "
                             "sum of replacement binaries")
    parser.add_argument("--window-rows", metavar="LENGTHS", default=None,
                        help="add the window rows of window_rows.py with these lengths (comma list, for example "
                             "1,2,4,8,13) after the build, before the relaxation; the report gets a section Window rows")
    parser.add_argument("--window-components", metavar="SUBSTRINGS", default=None,
                        help="with --window-rows: only the components whose name contains one of these substrings "
                             "(comma list, case-insensitive; default all)")
    add_yearly_arguments(parser)
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_gap_split.md beside the input)")
    args = parser.parse_args()
    yearly_kind, yearly_components = check_yearly_arguments(parser, args)
    window_lengths = parse_window_lengths(args.window_rows)
    window_components = parse_window_components(args.window_components)
    if window_lengths is None and window_components is not None:
        parser.error("--window-components needs --window-rows")

    from fleet_management.config import read_input

    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_gap_split.md")
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    extra_params = dict(parse_gurobi_param(t) for t in args.gurobi_param)

    data = read_input(input_path)
    data["time_limit"] = float(args.time_limit)
    data["verbose"] = 0
    gurobi_params = dict(data.get("gurobi_params") or {})
    gurobi_params["Threads"] = threads
    gurobi_params.update(extra_params)
    data["gurobi_params"] = gurobi_params
    for key, value, on in (("symmetry_breaking", True, args.symmetry_breaking),
                           ("relaxation_rows", True, args.relaxation_rows),
                           ("relaxation_row_set", args.relaxation_set, args.relaxation_set is not None),
                           ("v3_offmission", args.v3_offmission, args.v3_offmission is not None),
                           ("v3_form", args.v3_form, args.v3_form is not None),
                           ("mean_dynamics", args.mean_dynamics, args.mean_dynamics is not None)):
        if on:
            data[key] = value
    print(f"input={input_path} schedule={args.schedule} time_limit={args.time_limit} threads={threads}", flush=True)

    expected, source_of_expected = expected_cost(args.schedule, args.expected_cost)
    cfg, ctx = build_model(data)
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    window_stats = None
    if window_lengths is not None:
        window_stats = add_window_rows(ctx, window_lengths, window_components, names)
        for line in stats_lines(window_stats):
            print(line, flush=True)
    yearly_stats = None
    if yearly_kind is not None:
        yearly_stats = add_yearly_rows(ctx, yearly_kind, yearly_components, names)
        for line in yearly_stats_lines(yearly_stats):
            print(line, flush=True)

    print("---- step 1: LP ----", flush=True)
    relaxed = solve_lp(ctx.model, args.time_limit, threads)
    lp_obj = float(relaxed.ObjVal)
    lp_split = objective_split(relaxed)
    lp_counts = binary_counts(relaxed, cfg.L)
    lp_slack = window_row_slack(relaxed) if window_stats is not None else None
    lp_yearly = yearly_row_slack(relaxed) if yearly_stats is not None else None
    tracing = bool(args.trace or args.trace_auto)
    if not tracing:
        relaxed.dispose()

    print("---- step 2: schedule ----", flush=True)
    raw = load_source(args.schedule)
    source, dropped, filled = prepare_start(raw, cfg.H1, cfg.H2)
    print(f"schedule keys {sorted(raw)}; dropped {dropped}; filled {filled}", flush=True)
    fix_schedule(ctx, source)
    model = solve_fixed(ctx.model, args.time_limit, threads)
    sc_obj = float(model.ObjVal)
    sc_split = objective_split(model)
    sc_counts = binary_counts(model, cfg.L)
    sc_slack = window_row_slack(model) if window_stats is not None else None
    sc_yearly = yearly_row_slack(model) if yearly_stats is not None else None
    trace_lines = trace_console = []
    if tracing:
        print("---- step 3: trace ----", flush=True)
        cells = pick_cells(args, ctx, names, relaxed, model)
        trace_lines, trace_console = trace_cells(ctx, names, cells, relaxed, model)
        relaxed.dispose()
    model.dispose()

    print(f"LP objective            : {lp_obj:.10g}")
    print(f"schedule objective      : {sc_obj:.10g}")
    print(f"expected true cost      : {expected:.10g} ({source_of_expected})")
    if abs(sc_obj - expected) > 1e-6 * max(abs(expected), 1.0):
        raise SystemExit("ERROR: the objective with the schedule fixed differs from its true cost by more than a "
                         "relative 1e-6 (the schedule does not map onto this model, or the run options differ)")
    lines = report_lines(args, names, lp_obj, sc_obj, lp_split, sc_split, lp_counts, sc_counts, expected,
                         source_of_expected)
    if window_stats is not None:
        lines += window_lines(args, window_stats, lp_slack, sc_slack)
        worst = max([v["max_violation"] for v in list(lp_slack.values()) + list(sc_slack.values())] or [0.0])
        if worst > 1e-6:
            print(f"WARNING: a window row is violated by {worst:.3g} (limit 1e-6): the rows are not valid here",
                  flush=True)
    if yearly_stats is not None:
        lines += yearly_lines(yearly_stats, lp_yearly, sc_yearly)
        worst = max([v["max_violation"] for v in list(lp_yearly.values()) + list(sc_yearly.values())] or [0.0])
        if worst > 1e-6:
            print(f"WARNING: a yearly row is violated by {worst:.3g} (limit 1e-6): the rows are not valid here",
                  flush=True)
    text = "\n".join(lines + trace_lines) + "\n"
    print("\n".join(lines))
    print("\n".join(trace_console))
    out_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"report file  : {out_path}")


if __name__ == "__main__":
    main()
