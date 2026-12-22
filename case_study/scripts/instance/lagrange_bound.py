"""Lagrangian bound of the coverage rows, per vehicle, at the optimal duals of the LP relaxation.

Usage: python lagrange_bound.py INPUT [--relaxation-rows] [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}]
       [--v3-form {plus,drop}] [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE]
       [--vehicles LIST|all] [--components SUBSTRINGS] [--vehicle-time-limit S] [--vehicle-mip-gap G]
       [--lp-time-limit S] [--best-cost EUR] [--yearly-rows {balance,smir,both}] [--yearly-components SUBSTRINGS]
       [--yearly-after-lp] [--presolve-check] [--threads N] [--out REPORT.md]

With --yearly-rows KIND (and --yearly-components SUBSTRINGS) the yearly wear rows of yearly_rows.py are added to the
model after the build, before the split: the vehicle problems and the LP contain them. With --yearly-after-lp the full LP is solved and lambda* read from the model without the yearly rows; the rows are added
afterwards, before the split, so the vehicle problems carry them and are priced at the same lambda*. With a rounding cut
(kind smir or both) the identity and L(lambda*) are then skipped; the report says "rows added after the LP".
With --presolve-check each
selected vehicle problem is presolved on a copy (Model.presolve), with the yearly rows and, if they were added, without
them; the log and the report give rows and columns before and after, and how many of the rows yb_* and ys_* are still
present by name (a name that is missing means removed or rewritten, not proven removed).

Notation of results/notes/gap_blending_2026-12-22.tex. The model is built as solve_case.py builds it (as gap_split.py
does) and split by vehicle (dw_core.py). Step 1: the LP relaxation is solved by the barrier method with crossover; z_LP
is its value and lambda* the attribute Pi of the coverage rows demand_{j}_{k}. Step 2: for each class of identical
vehicles (dw_core.vehicle_classes, from cfg.symmetry_classes, verified on the blocks) one vehicle problem with the
objective c_i - A_i^T lambda* is solved as an LP (v_i^LP). With --vehicles all the identity
z_LP = lambda*.d + ObjCon + sum_i v_i^LP must hold within a relative 1e-6, else the script stops with an error before
step 3. Step 3: the same vehicle problem is solved as a MIP (v_i) with the time limit and the gap; its ObjBound is a
valid lower bound on v_i(lambda*). With --vehicles all, L(lambda*) = lambda*.d + ObjCon + sum_i bound_i is a lower
bound on the optimum of the model, and, with --best-cost EUR, the report gives the share of the gap between z_LP and
that cost that L(lambda*) closes. With a subset of vehicles the report gives the sum of Delta = bound - v^LP over the
selected vehicles. A class counts once per selected member. From the best MIP solution of each class the report counts
the weeks per line, the depot weeks, the idle weeks and, per component, the repair and replacement binaries (over the
model's weeks, cycles included). The script writes no model or solution file; it refuses --symmetry-breaking, whose
rows link vehicles.

With --components SUBSTRINGS (a comma list of case-insensitive substrings of the component names, as
--window-components of window_rows.py) each vehicle problem keeps only the vehicle-level variables (x, zeta) and the
variables of the selected components, and the rows that hold no other variable (dw_core.VehicleProblem, components):
a relaxation of the vehicle problem, to find which components make it hard. The LP of the whole model and the prices
lambda* are those of the whole model. The identity and L(lambda*) are skipped (they need the whole vehicle) and
--best-cost is refused. The report states the kept components and the counts of variables, binaries and rows of the
reduced problem, and lists the repair and replacement sums of the kept components only.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solve_case import parse_gurobi_param                                      # noqa: E402
from gap_split import VAR_KEY, build_model, solve_lp                           # noqa: E402
from window_rows import parse_window_components                                # noqa: E402
from yearly_rows import (add_arguments as add_yearly_arguments, add_yearly_rows, cell_lines,   # noqa: E402
                         check_arguments as check_yearly_arguments, presolve_counts, presolve_lines,
                         stats_lines as yearly_stats_lines)

IDENTITY_TOL = 1e-6


def build_parser():
    """The parser of the script (no Gurobi needed)."""
    parser = argparse.ArgumentParser(description="Lagrangian bound of the coverage rows, per vehicle.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--vehicles", default="all", metavar="LIST|all",
                        help="vehicles to solve: all, or a comma list of indices and ranges, for example 0,3-5")
    parser.add_argument("--vehicle-time-limit", type=float, default=600.0, metavar="S",
                        help="Gurobi time limit of each vehicle problem, in seconds")
    parser.add_argument("--vehicle-mip-gap", type=float, default=1e-4, metavar="G",
                        help="relative MIP gap of each vehicle problem")
    parser.add_argument("--lp-time-limit", type=float, default=3600.0, metavar="S",
                        help="time limit of the LP of the whole model, in seconds")
    parser.add_argument("--best-cost", type=float, default=None, metavar="EUR",
                        help="cost of the best known schedule, for the share of the gap closed (needs --vehicles all)")
    parser.add_argument("--components", default=None, metavar="SUBSTRINGS",
                        help="solve the vehicle problems with only these components (a comma list of substrings of "
                             "the component names, case-insensitive), for example tire; the identity and L(lambda*) "
                             "are skipped")
    parser.add_argument("--presolve-check", action="store_true",
                        help="presolve a copy of each selected vehicle problem (with the yearly rows when given, and "
                             "without them) and report rows and columns before and after and how many of the rows "
                             "yb_* and ys_* are still present by name")
    add_yearly_arguments(parser)
    parser.add_argument("--yearly-after-lp", action="store_true",
                        help="with --yearly-rows: solve the full LP and read lambda* from the model without the yearly "
                             "rows, then add the rows and split, so the vehicle problems carry them; with a rounding "
                             "cut the identity and L(lambda*) are skipped")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--symmetry-breaking", action="store_true",
                        help="refused: its rows link the vehicles of a class")
    parser.add_argument("--relaxation-rows", action="store_true", help="run option relaxation_rows = true")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES", help="run option relaxation_row_set")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None, help="run option v3_offmission")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="run option v3_form")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None, help="run option mean_dynamics")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="Gurobi parameter NAME to VALUE for the model; repeatable")
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_lagrange.md beside the input)")
    return parser


def parse_vehicles(text, F):
    """The sorted list of the vehicles of --vehicles: "all", or a comma list of indices and ranges "a-b"."""
    if text.strip().lower() == "all":
        return list(range(F))
    chosen = set()
    try:
        for part in text.split(","):
            if not part.strip():
                continue
            lo, sep, hi = part.partition("-")
            chosen.update(range(int(lo), int(hi) + 1) if sep else [int(lo)])
    except ValueError:
        raise SystemExit(f"--vehicles: '{text}' is not 'all' or a comma list of indices and ranges")
    if not chosen or min(chosen) < 0 or max(chosen) >= F:
        raise SystemExit(f"--vehicles: '{text}' must name vehicles in 0..{F - 1}")
    return sorted(chosen)


def component_indices(text, names):
    """The sorted indices of the components of --components: those whose name holds one of the comma-separated
    substrings of `text` (lower case); SystemExit if a substring matches no component."""
    substrings = parse_window_components(text)
    chosen = set()
    for sub in substrings:
        found = [l for l, name in enumerate(names) if sub in name.lower()]
        if not found:
            raise SystemExit(f"--components: '{sub}' matches no component of {list(names)}")
        chosen.update(found)
    return sorted(chosen)


def model_data(args, read_input):
    """The input data with the run options of the arguments, as gap_split.py main sets them."""
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    data = read_input(Path(args.input).resolve())
    data["time_limit"] = float(args.lp_time_limit)
    data["verbose"] = 0
    gurobi_params = dict(data.get("gurobi_params") or {})
    gurobi_params["Threads"] = threads
    gurobi_params.update(dict(parse_gurobi_param(t) for t in args.gurobi_param))
    data["gurobi_params"] = gurobi_params
    for key, value, on in (("relaxation_rows", True, args.relaxation_rows),
                           ("relaxation_row_set", args.relaxation_set, args.relaxation_set is not None),
                           ("v3_offmission", args.v3_offmission, args.v3_offmission is not None),
                           ("v3_form", args.v3_form, args.v3_form is not None),
                           ("mean_dynamics", args.mean_dynamics, args.mean_dynamics is not None)):
        if on:
            data[key] = value
    return data, threads


def features(split, i, vector, L, var_idx=None):
    """Counts of the vehicle's solution: dict with lines (j -> weeks on line j, j >= 1), depot, idle, and
    repair[l], replace[l] (sums of the binaries m and r of component l). var_idx: the indices in the full model of the
    variables of `vector` (default: all those of the vehicle; a problem with components has fewer)."""
    if var_idx is None:
        var_idx = split.blocks[i].var_idx
    week, lines, depot = {}, {}, 0.0
    repair, replace = [0.0] * L, [0.0] * L
    for pos, v in enumerate(var_idx):
        mt = VAR_KEY.match(split.names[v])
        if not mt:
            continue
        family, a, b, k = mt.group(1), int(mt.group(2)), int(mt.group(3)), int(mt.group(4))
        if family == "x" and a == i:
            week[k] = week.get(k, 0.0) + vector[pos]
            if b == 0:
                depot += vector[pos]
            else:
                lines[b] = lines.get(b, 0.0) + vector[pos]
        elif family == "m" and a == i and b < L:
            repair[b] += vector[pos]
        elif family == "r" and a == i and b < L:
            replace[b] += vector[pos]
    idle = sum(1 for k in week if week[k] < 0.5)
    return {"lines": lines, "depot": depot, "idle": idle, "repair": repair, "replace": replace}


def members_text(members):
    """The members of a class as a short text: the first six, then the count."""
    shown = ",".join(str(i) for i in members[:6])
    return shown + (f",... ({len(members)})" if len(members) > 6 else "")


def report_lines(args, z_lp, lam_d, obj_const, records, names, all_selected, best_cost, kept=None, yearly=None):
    """The report as Markdown lines. records: list of dicts per class (members, mult, vlp, mip, time, features, and
    sizes, the counts of the vehicle problem of the class; with --presolve-check also presolve: (with, without) counts).
    kept: the indices of the components of the vehicle problems (None: all); with it the identity and L(lambda*) are
    left out and the counts are reported. yearly: the statistics of add_yearly_rows, or None."""
    if kept is not None:
        all_selected = False
    sum_vlp = sum(r["mult"] * r["vlp"] for r in records)
    out = ["# Lagrangian bound of the coverage rows", "",
           f"- input: `{args.input}`; vehicles: {args.vehicles}; vehicle time limit {args.vehicle_time_limit:g} s, "
           f"gap {args.vehicle_mip_gap:g}"]
    if kept is not None:
        out.append(f"- components kept: {', '.join(names[l] for l in kept)} (indices {list(kept)}); the vehicle "
                   f"problems are relaxations of the whole vehicle problem; the identity and L(lambda*) are skipped")
        for r in records:
            if r.get("sizes"):
                out.append(f"- reduced vehicle problem of class {members_text(r['members'])}: "
                           + ", ".join(f"{key} {value}" for key, value in r["sizes"].items()))
    out += [f"- run options: relaxation_rows {args.relaxation_rows}, relaxation_set {args.relaxation_set}, "
            f"v3_offmission {args.v3_offmission}, v3_form {args.v3_form}, mean_dynamics {args.mean_dynamics}, "
            f"gurobi_param {args.gurobi_param}"]
    if yearly is not None:
        out += [f"- {line.strip()}" for line in yearly_stats_lines(yearly)]
        if getattr(args, "yearly_after_lp", False):
            out.append("- rows added after the LP: lambda* and z_LP are those of the model without the yearly rows; the "
                       "vehicle problems carry the rows" + ("" if all_selected or kept is not None else
                       "; the identity and L(lambda*) are skipped (the rounding cut changes the vehicle sets)"))
    out.append(f"- z_LP: {z_lp:.10g}")
    if all_selected:
        rhs = lam_d + obj_const + sum_vlp
        out.append(f"- identity z_LP = lambda*.d + ObjCon + sum_i v_i^LP: left {z_lp:.10g}, right {rhs:.10g} "
                   f"(lambda*.d {lam_d:.10g}, ObjCon {obj_const:.10g}, sum v^LP {sum_vlp:.10g}); relative "
                   f"difference {abs(z_lp - rhs) / max(abs(z_lp), 1.0):.3g}")
    out += ["", "| class (members) | n | v^LP | v (best) | v (bound) | Delta per member | Delta x n | time (s) | status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    delta_total = 0.0
    for r in records:
        mip = r["mip"]
        bound = mip["ObjBound"]
        delta = bound - r["vlp"]
        delta_total += r["mult"] * delta
        best = "-" if mip["ObjVal"] is None else f"{mip['ObjVal']:.8g}"
        out.append(f"| {members_text(r['members'])} | {r['mult']} | {r['vlp']:.8g} | {best} | {bound:.8g} | "
                   f"{delta:.6g} | {r['mult'] * delta:.6g} | {mip['runtime']:.1f} | "
                   f"{'optimal' if mip['optimal'] else 'status ' + str(mip['status'])} |")
    out.append(f"| total | {sum(r['mult'] for r in records)} | {sum_vlp:.8g} | | | | {delta_total:.8g} | | |")
    out += ["", f"- sum of Delta = bound - v^LP over the selected vehicles: {delta_total:.8g}"]
    if all_selected:
        lagr = lam_d + obj_const + sum(r["mult"] * r["mip"]["ObjBound"] for r in records)
        out.append(f"- L(lambda*) = lambda*.d + ObjCon + sum_i bound_i = {lagr:.10g}, a lower bound on the optimum; "
                   f"L(lambda*) - z_LP = {lagr - z_lp:.8g}")
        if best_cost is not None and best_cost > z_lp:
            out.append(f"- gap between z_LP and the best cost {best_cost:.10g}: {best_cost - z_lp:.8g}; share closed "
                       f"by L(lambda*): {100 * (lagr - z_lp) / (best_cost - z_lp):.2f} %")
    shown = list(range(len(names))) if kept is None else list(kept)
    out += ["", "Best MIP solution of each class: weeks per line, depot weeks, idle weeks, and per component the sums of "
            "the repair binaries m and the replacement binaries r (over the model's weeks).", ""]
    lines_all = sorted({j for r in records if r["features"] for j in r["features"]["lines"]})
    head = ["class (members)"] + [f"line {j}" for j in lines_all] + ["depot", "idle"]
    for l in shown:
        head += [f"m {names[l]}", f"r {names[l]}"]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in records:
        f = r["features"]
        if f is None:
            out.append(f"| {members_text(r['members'])} |" + " - |" * (len(head) - 1))
            continue
        cells = [members_text(r["members"])] + [f"{f['lines'].get(j, 0.0):.4g}" for j in lines_all]
        cells += [f"{f['depot']:.4g}", str(f["idle"])]
        for l in shown:
            cells += [f"{f['repair'][l]:.4g}", f"{f['replace'][l]:.4g}"]
        out.append("| " + " | ".join(cells) + " |")
    if yearly is not None and cell_lines(yearly):
        out += ["", "# Rounding cut of each cell", ""] + cell_lines(yearly)
    checked = [(f"class {members_text(r['members'])}",) + tuple(r["presolve"]) for r in records if r.get("presolve")]
    if checked:
        out += ["", "# Presolve check", ""] + presolve_lines(checked)
    return out


def presolve_check(split, problem, kept, threads, lmbda, with_yearly):
    """Presolve counts (yearly_rows.presolve_counts) of the vehicle problem as built, and, if the model has the yearly
    rows (`with_yearly`), of the same problem without them (rows yb_*, ys_* dropped); a pair (with, without or None).
    The rows of the problem carry the names of the full model's rows."""
    from dw_core import VehicleProblem
    with_rows = presolve_counts(problem._model(True)[0])
    if not with_yearly:
        return with_rows, None
    other = VehicleProblem(split, problem.i, threads, components=kept, name_rows=True, drop_rows=("yb_", "ys_"))
    other.set_prices(lmbda)
    without = presolve_counts(other._model(True)[0])
    other.dispose()
    return with_rows, without


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.symmetry_breaking:
        parser.error("--symmetry-breaking is refused: its rows link the vehicles of a class")
    if args.best_cost is not None and args.vehicles.strip().lower() != "all":
        parser.error("--best-cost needs --vehicles all")
    if args.best_cost is not None and args.components is not None:
        parser.error("--best-cost does not go with --components (L(lambda*) is skipped)")
    yearly_kind, yearly_components = check_yearly_arguments(parser, args)
    if args.yearly_after_lp and yearly_kind is None:
        parser.error("--yearly-after-lp needs --yearly-rows")

    from fleet_management.config import read_input
    from dw_core import VehicleProblem, split_by_vehicle, vehicle_classes

    data, threads = model_data(args, read_input)
    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_lagrange.md")
    print(f"input={input_path} vehicles={args.vehicles} threads={threads}", flush=True)

    cfg, ctx = build_model(data)
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    yearly = None
    after_lp = args.yearly_after_lp
    if yearly_kind is not None and not after_lp:
        yearly = add_yearly_rows(ctx, yearly_kind, yearly_components, names)
        for line in yearly_stats_lines(yearly):
            print(line, flush=True)
    kept = None if args.components is None else component_indices(args.components, names)
    selected = parse_vehicles(args.vehicles, cfg.F)
    all_selected = len(selected) == cfg.F and kept is None
    if after_lp and yearly_kind in ("smir", "both"):
        all_selected = False                 # the rounding cut changes the vehicle sets: no identity, no L(lambda*)
        if args.best_cost is not None:
            parser.error("--best-cost does not go with --yearly-after-lp and a rounding cut (L(lambda*) is skipped)")
    split = split_by_vehicle(ctx.model, cfg.F)
    classes = vehicle_classes(split, cfg.symmetry_classes)
    print(f"split: {cfg.F} vehicles, {len(classes)} classes, {len(split.link_rows)} coverage rows, "
          f"{len(split.orphan_rows)} rows without a variable", flush=True)

    print("---- step 1: LP ----", flush=True)
    relaxed = solve_lp(ctx.model, args.lp_time_limit, threads)
    z_lp = float(relaxed.ObjVal)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    if yearly_kind is not None and after_lp:
        yearly = add_yearly_rows(ctx, yearly_kind, yearly_components, names)
        for line in yearly_stats_lines(yearly):
            print(line, flush=True)
        print("yearly rows added after the LP: the vehicle problems carry them, priced at lambda* of the model "
              "without them", flush=True)
        split = split_by_vehicle(ctx.model, cfg.F)
        classes = vehicle_classes(split, cfg.symmetry_classes)
    ctx.model.dispose()
    lam_d = sum(lmbda[key] * split.d[key] for key in lmbda)

    print("---- step 2: vehicle LPs ----", flush=True)
    chosen = set(selected)
    records = []
    for members in classes:
        mine = [i for i in members if i in chosen]
        if not mine:
            continue
        problem = VehicleProblem(split, mine[0], threads, components=kept, name_rows=args.presolve_check)
        sizes = problem.size()
        if kept is not None:
            print(f"class {members_text(members)}: components {[names[l] for l in kept]}, reduced problem {sizes}",
                  flush=True)
        problem.set_prices(lmbda)
        start = time.perf_counter()
        vlp = problem.solve_lp(args.vehicle_time_limit)
        print(f"class {members_text(members)}: selected {len(mine)}, v^LP {vlp:.8g}, "
              f"{time.perf_counter() - start:.1f} s", flush=True)
        record = {"members": mine, "mult": len(mine), "problem": problem, "vlp": vlp, "sizes": sizes}
        if args.presolve_check:
            record["presolve"] = presolve_check(split, problem, kept, threads, lmbda, yearly is not None)
            for version, c in zip(("with", "without"), record["presolve"]):
                if c is not None:
                    print(f"class {members_text(members)}: presolve ({version} the yearly rows): rows {c['rows_before']} -> "
                          f"{c['rows_after']}, columns {c['cols_before']} -> {c['cols_after']}, yb "
                          f"{c['balance']} -> {c['balance_kept']}, ys {c['smir']} -> {c['smir_kept']} (by name)", flush=True)
        records.append(record)
    if all_selected:
        rhs = lam_d + split.obj_const + sum(r["mult"] * r["vlp"] for r in records)
        print(f"identity: z_LP {z_lp:.10g}; lambda*.d + ObjCon + sum v^LP {rhs:.10g}", flush=True)
        if abs(z_lp - rhs) > IDENTITY_TOL * max(abs(z_lp), 1.0):
            raise SystemExit(f"ERROR: z_LP = {z_lp:.10g} differs from lambda*.d + ObjCon + sum v^LP = {rhs:.10g} by "
                             f"more than a relative {IDENTITY_TOL:g} (the split or the prices are wrong)")

    print("---- step 3: vehicle MIPs ----", flush=True)
    for r in records:
        mip = r["problem"].solve_mip(args.vehicle_time_limit, args.vehicle_mip_gap)
        r["mip"], r["time"] = mip, mip["runtime"]
        r["features"] = (features(split, r["problem"].i, mip["solutions"][0], cfg.L, r["problem"].var_idx)
                         if mip["solutions"] else None)
        print(f"class {members_text(r['members'])}: v {mip['ObjVal']}, bound {mip['ObjBound']:.8g}, status "
              f"{mip['status']}, {mip['runtime']:.1f} s, nodes {mip['node_count']:.0f}", flush=True)
        r["problem"].dispose()

    lines = report_lines(args, z_lp, lam_d, split.obj_const, records, names, all_selected, args.best_cost, kept, yearly)
    print("\n".join(lines))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"report file  : {out_path}")


if __name__ == "__main__":
    main()
