"""Split the gap between the LP relaxation and a schedule by cost term and component.

Usage: python gap_split.py INPUT --schedule RESULT.h5 [--relaxation-rows] [--symmetry-breaking]
       [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}] [--v3-form {plus,drop}]
       [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE] [--expected-cost EUR]
       [--threads N] [--time-limit SECONDS] [--out REPORT.md]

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
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_gap_split.md beside the input)")
    args = parser.parse_args()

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

    print("---- step 1: LP ----", flush=True)
    relaxed = solve_lp(ctx.model, args.time_limit, threads)
    lp_obj = float(relaxed.ObjVal)
    lp_split = objective_split(relaxed)
    lp_counts = binary_counts(relaxed, cfg.L)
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
    model.dispose()

    print(f"LP objective            : {lp_obj:.10g}")
    print(f"schedule objective      : {sc_obj:.10g}")
    print(f"expected true cost      : {expected:.10g} ({source_of_expected})")
    if abs(sc_obj - expected) > 1e-6 * max(abs(expected), 1.0):
        raise SystemExit("ERROR: the objective with the schedule fixed differs from its true cost by more than a "
                         "relative 1e-6 (the schedule does not map onto this model, or the run options differ)")
    lines = report_lines(args, names, lp_obj, sc_obj, lp_split, sc_split, lp_counts, sc_counts, expected,
                         source_of_expected)
    text = "\n".join(lines) + "\n"
    print(text)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"report file  : {out_path}")


if __name__ == "__main__":
    main()
