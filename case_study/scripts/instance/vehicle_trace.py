"""Week-by-week trace of the LP and the MIP solution of ONE vehicle problem at the LP prices of the coverage rows.

Usage: python vehicle_trace.py INPUT --vehicle I [--components SUBSTRINGS] [--mip-time-limit S] [--mip-gap G]
       [--lp-time-limit S] [--relaxation-rows] [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}]
       [--v3-form {plus,drop}] [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE] [--threads N]
       [--yearly-rows {balance,smir,both}] [--yearly-components SUBSTRINGS] [--out REPORT.md]

With --yearly-rows the yearly wear rows of yearly_rows.py are added after the build, before the split, so the vehicle
problem contains them; the report lists the statistics.

The model is built as lagrange_bound.py builds it and split by vehicle (dw_core.py). Step 1: the LP of the whole model
is solved (barrier with crossover) and lambda* is the attribute Pi of the coverage rows demand_{j}_{k}. Step 2: the
vehicle problem of vehicle I (with --components, only the vehicle-level variables x, zeta and those components) at the
objective c_i - A_i^T lambda* is solved as an LP and as a MIP (gap --mip-gap, default 1e-6, time limit --mip-time-limit).
For each of the two solutions the report gives: (1) a summary: the objective and its split (revenue -sum lambda* x, the
depot cost, per component the replacement cost of r and the repair cost of z, the other terms by variable family),
the sums over the weeks of x per line, of the depot x[i,0,k] and of the idle share, per component the sums of r and m,
the number of weeks with a fractional depot value; (2) the week table of the real days k = 0..T-1 (for cells with
cycles, the first cycle only): the lambda*-revenue of the week, the line with the largest x, the depot x0, the idle
share, and per kept component m, r, the state mu at the end of the week, its increment of the week as the model uses
it (missions weighted by x plus the off-mission value times one minus the number of missions) and its cap (the right-
hand side of the row rel_{i}_{l}_{k} when it holds one variable, divided by that variable's coefficient). Then
(3) the depot weeks of the LP (x0 above 1e-6): the sum and the largest value of r + m over the kept components, the
number of components with r + m above 1e-6, and whether the week also has a mission share; and (4) the difference
LP minus MIP of the summary quantities. The script writes no model or solution file.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gap_split import VAR_KEY, build_model, solve_lp                           # noqa: E402
from lagrange_bound import component_indices, model_data                       # noqa: E402
from yearly_rows import (add_arguments as add_yearly_arguments, add_yearly_rows,   # noqa: E402
                         check_arguments as check_yearly_arguments, stats_lines as yearly_stats_lines)

TOL = 1e-6
FAMILY = re.compile(r"^[A-Za-z]+")


def build_parser():
    """The parser of the script (no Gurobi needed)."""
    parser = argparse.ArgumentParser(description="Week-by-week trace of the LP and MIP solution of one vehicle problem.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--vehicle", type=int, required=True, metavar="I", help="the vehicle to trace (0-based)")
    parser.add_argument("--components", default=None, metavar="SUBSTRINGS",
                        help="keep only these components in the vehicle problem (a comma list of substrings of the "
                             "component names, case-insensitive), for example tire; default all")
    parser.add_argument("--mip-time-limit", type=float, default=600.0, metavar="S",
                        help="Gurobi time limit of the vehicle MIP, in seconds")
    parser.add_argument("--mip-gap", type=float, default=1e-6, metavar="G", help="relative MIP gap of the vehicle MIP")
    parser.add_argument("--lp-time-limit", type=float, default=3600.0, metavar="S",
                        help="time limit of the LP of the whole model and of the vehicle LP, in seconds")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--relaxation-rows", action="store_true", help="run option relaxation_rows = true")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES", help="run option relaxation_row_set")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None, help="run option v3_offmission")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="run option v3_form")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None, help="run option mean_dynamics")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="Gurobi parameter NAME to VALUE for the model; repeatable")
    add_yearly_arguments(parser)
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_vtrace.md beside the input)")
    return parser


def fmt(v):
    """A number for a table cell, or - for None."""
    return "-" if v is None else f"{v:.6g}"


def cost_terms(problem, vec):
    """The objective of the vehicle problem at `vec` split by term: dict label -> value.

    revenue is minus the sum of lambda x over the coverage variables; the original costs c are split into the depot cost
    (x[i,0,k]), per component the replacement cost (r) and the repair cost (z), and every other family by its name
    (and the component). The values add up to objective = obj . vec."""
    from dw_core import variable_component
    names = problem.names
    link = set(problem.link_local.values())
    terms = {}
    revenue = 0.0
    for loc in link:
        revenue += (problem.obj[loc] - problem.c[loc]) * vec[loc]
    for p, name in enumerate(names):
        cost = problem.c[p] * vec[p]
        if problem.c[p] == 0.0:
            continue
        mt = VAR_KEY.match(name)
        family = FAMILY.match(name).group(0)
        try:
            comp = variable_component(name)
        except ValueError:                                  # a family that dw_core does not map: no component
            comp = None
        if mt and family == "x" and int(mt.group(3)) == 0:
            label = "depot cost"
        elif mt and family == "z":
            label = f"repair cost (z), component {comp}"
        elif mt and family == "r":
            label = f"replacement cost (r), component {comp}"
        else:
            label = f"other: {family}" + ("" if comp is None else f", component {comp}")
        terms[label] = terms.get(label, 0.0) + cost
    out = {"objective": float(problem.obj @ vec), "revenue": revenue}
    out.update(dict(sorted(terms.items())))
    return out


def solution_summary(problem, vec, kept):
    """The summary quantities of one solution: dict label -> value (the cost split, then the sums).

    Sums over the weeks of the vehicle's variables x per line (x line j), the depot x[i,0,k], the idle share
    (1 minus the sum over the depot and the lines of x, per week), and per kept component the sums of r and m; and the
    number of weeks with a fractional depot value."""
    i = problem.i
    out = cost_terms(problem, vec)
    week, lines, depot, frac = {}, {}, 0.0, 0
    sums = {}
    for p, name in enumerate(problem.names):
        mt = VAR_KEY.match(name)
        if not mt or int(mt.group(2)) != i:
            continue
        family, b, k = mt.group(1), int(mt.group(3)), int(mt.group(4))
        if family == "x":
            week[k] = week.get(k, 0.0) + vec[p]
            if b == 0:
                depot += vec[p]
                frac += int(TOL < vec[p] < 1.0 - TOL)
            else:
                lines[b] = lines.get(b, 0.0) + vec[p]
        elif family in ("m", "r"):
            sums[family, b] = sums.get((family, b), 0.0) + vec[p]
    for j in sorted(lines):
        out[f"sum x line {j}"] = lines[j]
    out["sum x depot"] = depot
    out["sum idle"] = sum(1.0 - v for v in week.values())
    for l in kept:
        out[f"sum r, component {l}"] = sums.get(("r", l), 0.0)
        out[f"sum m, component {l}"] = sums.get(("m", l), 0.0)
    out["weeks with a fractional depot value"] = float(frac)
    return out


def week_records(ctx, problem, vec, kept, split):
    """One record per real day k = 0..T-1 (the first cycle): a list of dicts.

    Keys: k, phase, revenue (sum_j lambda_jk x_ijk), line (the mission with the largest x, None below 1e-6), xline,
    x0, idle, share (the mission share sum_{j>=1} x), and comp: {l: (m, r, mu, increment, cap)} for the kept components
    (None for a quantity the problem does not hold)."""
    i = problem.i
    pos = {name: p for p, name in enumerate(problem.names)}
    price = {key: problem.c[loc] - problem.obj[loc] for key, loc in problem.link_local.items()}
    row_pos = {split.row_names[r]: a for a, r in enumerate(problem.row_idx)}

    def value(name):
        return float(vec[pos[name]]) if name in pos else None

    def cap(l, k):
        a = row_pos.get(f"rel_{i}_{l}_{k}")
        if a is None:
            return None
        row = problem.A.getrow(a)
        if row.nnz != 1:
            return None
        return float(problem.rhs[a] / row.data[0])

    records = []
    for k in range(ctx.T):
        xs = {j: (value(f"x[{i},{j},{k}]") or 0.0) for j in range(0, ctx.M + 1)}
        weights = [(xs[j], j) for j in range(1, ctx.M + 1)]
        xj, jstar = max(weights) if weights else (0.0, None)
        share = sum(xs[j] for j in range(1, ctx.M + 1))
        rec = {"k": k, "phase": "transitory" if k < ctx.H1 else "operating",
               "revenue": sum(price.get((j, k), 0.0) * xs[j] for j in range(1, ctx.M + 1)),
               "line": jstar if xj > TOL else None, "xline": xj, "x0": xs[0], "idle": 1.0 - sum(xs.values()),
               "share": share, "comp": {}}
        for l in kept:
            mu = value(f"mu[{i},{l},{k}]")
            inc = None
            if "mu" in ctx.profiles:
                inc = sum(ctx.increment("mu", i, j, l, k) * xs[j] for j in range(1, ctx.M + 1)) \
                    + ctx.off_increment("mu", i, l, k) * (1.0 - share)
            rec["comp"][l] = (value(f"m[{i},{l},{k}]"), value(f"r[{i},{l},{k}]"), mu, inc, cap(l, k))
        records.append(rec)
    return records


def week_table(records, kept, names, title):
    """The week table as Markdown lines."""
    head = ["k", "phase", "lambda-revenue", "line", "x line", "x0", "idle"]
    for l in kept:
        n = names[l]
        head += [f"m {n}", f"r {n}", f"mu {n}", f"inc {n}", f"cap {n}"]
    out = [title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rec in records:
        cells = [str(rec["k"]), rec["phase"], fmt(rec["revenue"]), "-" if rec["line"] is None else str(rec["line"]),
                 fmt(rec["xline"]), fmt(rec["x0"]), fmt(rec["idle"])]
        for l in kept:
            cells += [fmt(v) for v in rec["comp"][l]]
        out.append("| " + " | ".join(cells) + " |")
    return out


def depot_weeks(records, kept):
    """The weeks with x0 above 1e-6: list of (k, x0, sum of r + m over the kept components, the largest r + m, the
    number of components with r + m above 1e-6, whether the mission share is above 1e-6)."""
    found = []
    for rec in records:
        if rec["x0"] <= TOL:
            continue
        rm = [(c[0] or 0.0) + (c[1] or 0.0) for c in (rec["comp"][l] for l in kept)]
        found.append((rec["k"], rec["x0"], sum(rm), max(rm or [0.0]), sum(1 for v in rm if v > TOL),
                      rec["share"] > TOL))
    return found


def depot_table(found):
    out = ["| k | x0 | sum r + m | largest r + m | components with r + m > 1e-6 | mission share > 1e-6 |",
           "|---:|---:|---:|---:|---:|---|"]
    for k, x0, total, largest, count, mission in found:
        out.append(f"| {k} | {fmt(x0)} | {fmt(total)} | {fmt(largest)} | {count} | {'yes' if mission else 'no'} |")
    if not found:
        out.append("| - | - | - | - | - | - |")
    return out


def summary_table(summary, title):
    out = [title, "", "| quantity | value |", "|---|---:|"]
    out += [f"| {label} | {fmt(v)} |" for label, v in summary.items()]
    return out


def difference_table(lp, mip):
    labels = list(lp) + [k for k in mip if k not in lp]
    out = ["| quantity | LP | MIP | LP - MIP |", "|---|---:|---:|---:|"]
    for label in labels:
        a, b = lp.get(label), mip.get(label)
        out.append(f"| {label} | {fmt(a)} | {fmt(b)} | {fmt(None if a is None or b is None else a - b)} |")
    return out


def report_lines(args, ctx, names, kept, problem, lp_value, lp_summary, lp_records, mip, mip_summary, mip_records,
                 yearly=None):
    """The whole report as Markdown lines. mip: the dict of solve_mip; mip_summary and mip_records are None when the
    MIP has no solution. yearly: the statistics of add_yearly_rows, or None."""
    comps = ", ".join(f"{l} ({names[l]})" for l in kept)
    out = ["# Trace of one vehicle problem at the LP prices", "",
           f"- input: `{args.input}`; vehicle {problem.i}; components kept: {comps}; vehicle problem "
           + ", ".join(f"{key} {value}" for key, value in problem.size().items()),
           f"- run options: relaxation_rows {args.relaxation_rows}, relaxation_set {args.relaxation_set}, "
           f"v3_offmission {args.v3_offmission}, v3_form {args.v3_form}, mean_dynamics {args.mean_dynamics}, "
           f"gurobi_param {args.gurobi_param}",
           f"- vehicle LP {lp_value:.10g}; vehicle MIP: "
           + ("no solution" if mip["ObjVal"] is None else f"{mip['ObjVal']:.10g}")
           + f", bound {mip['ObjBound']:.10g}, status {mip['status']}, {mip['runtime']:.1f} s, nodes "
             f"{mip['node_count']:.0f}",
           f"- weeks: the real days k = 0..{ctx.T - 1} (transitory k < {ctx.H1}); for cells with cycles the first cycle "
           f"only; line: the mission with the largest x; idle = 1 - sum of x over the depot and the lines; "
           f"inc: the increment of mu in the week as the model uses it; cap: rhs of rel_i_l_k divided by the "
           f"coefficient of its one variable (- if the row has none or more)", ""]
    if yearly is not None:
        out[-1:] = [f"- {line.strip()}" for line in yearly_stats_lines(yearly)] + [""]
    for label, summary in (("LP", lp_summary), ("MIP", mip_summary)):
        out += ["", f"# Summary {label}", ""]
        out += summary_table(summary, f"Quantities of the {label} solution.") if summary else ["No solution."]
    for label, records in (("LP", lp_records), ("MIP", mip_records)):
        out += ["", f"# Week table {label}", ""]
        out += week_table(records, kept, names, f"One row per week, {label} solution.") if records else ["No solution."]
    out += ["", "# Depot weeks of the LP", "", "Weeks with x0 above 1e-6.", ""]
    out += depot_table(depot_weeks(lp_records, kept))
    out += ["", "# Difference LP minus MIP", ""]
    out += difference_table(lp_summary, mip_summary) if mip_summary else ["No MIP solution."]
    return out


def trace_vehicle(args, cfg, ctx, split, lmbda, names, kept, threads, yearly=None):
    """Solve the vehicle problem of args.vehicle at lmbda as an LP and as a MIP, return the report lines."""
    from dw_core import VehicleProblem
    problem = VehicleProblem(split, args.vehicle, threads, components=kept if args.components else None)
    problem.set_prices(lmbda)
    vlp = problem.solve_lp(args.lp_time_limit)
    lp_vec = problem.lp_vector
    print(f"vehicle {args.vehicle} LP {vlp:.10g}", flush=True)
    mip = problem.solve_mip(args.mip_time_limit, args.mip_gap)
    print(f"vehicle {args.vehicle} MIP {mip['ObjVal']}, bound {mip['ObjBound']:.10g}, status {mip['status']}, "
          f"{mip['runtime']:.1f} s", flush=True)
    lp_summary = solution_summary(problem, lp_vec, kept)
    lp_records = week_records(ctx, problem, lp_vec, kept, split)
    mip_summary = mip_records = None
    if mip["solutions"]:
        mip_summary = solution_summary(problem, mip["solutions"][0], kept)
        mip_records = week_records(ctx, problem, mip["solutions"][0], kept, split)
    lines = report_lines(args, ctx, names, kept, problem, vlp, lp_summary, lp_records, mip, mip_summary, mip_records,
                         yearly)
    problem.dispose()
    return lines


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    yearly_kind, yearly_components = check_yearly_arguments(parser, args)

    from fleet_management.config import read_input

    data, threads = model_data(args, read_input)
    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_vtrace.md")
    print(f"input={input_path} vehicle={args.vehicle} components={args.components} threads={threads}", flush=True)

    cfg, ctx = build_model(data)
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    if not 0 <= args.vehicle < cfg.F:
        raise SystemExit(f"--vehicle: {args.vehicle} must be in 0..{cfg.F - 1}")
    yearly = None
    if yearly_kind is not None:
        yearly = add_yearly_rows(ctx, yearly_kind, yearly_components, names)
        for line in yearly_stats_lines(yearly):
            print(line, flush=True)
    kept = list(range(cfg.L)) if args.components is None else component_indices(args.components, names)
    from dw_core import split_by_vehicle
    split = split_by_vehicle(ctx.model, cfg.F)

    print("---- step 1: LP ----", flush=True)
    relaxed = solve_lp(ctx.model, args.lp_time_limit, threads)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    ctx.model.dispose()

    print("---- step 2: vehicle problem ----", flush=True)
    lines = trace_vehicle(args, cfg, ctx, split, lmbda, names, kept, threads, yearly)
    print("\n".join(lines))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"report file  : {out_path}")


if __name__ == "__main__":
    main()
