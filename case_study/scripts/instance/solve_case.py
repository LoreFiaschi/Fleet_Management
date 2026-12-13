"""Solve one case-study input with fleet_management and check the result.

Usage: python solve_case.py INPUT [--time-limit SECONDS] [--threads N] [--iis] [--fast] [--greedy-start] [--start PATH]
       [--symmetry-breaking] [--gurobi-symmetry N]

The result file is written beside the input, with the suffix _result.h5. The script runs
the structural validator on it and prints the summary. It needs Gurobi to solve.

With --iis, if the solve status is infeasible, the script builds the model again, computes an
irreducible infeasible subsystem (IIS) with Gurobi (time limit of the run), writes it to
<input stem>_iis.ilp beside the input and prints a summary: the members of the IIS grouped by
the name prefix of the row, and the cells (i, l) and the days that the names carry.
"""
import argparse
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

MAX_SUMMARY_LINES = 40
PREFIX = re.compile(r"^(.*?)(?:\[|_\d)")
INT = re.compile(r"\d+")


def name_prefix(name):
    """The part of a row name before the first "[" or the first "_" followed by a digit."""
    m = PREFIX.match(name)
    return m.group(1) if m else name


def name_indices(name):
    """(kind, bus or mission, component, day) read from a row name; None where the name does not carry it.

    Names of base.py: assign_{i}_{k}, u_{i}_{k}_c{c} (bus, day); demand_{j}_{k} (mission, day);
    x[i,j,k] (bus, day); every other row {prefix}_{i}_{l}_{k} or {prefix}_{i}_{l} (cell, day).
    """
    prefix = name_prefix(name)
    nums = [int(s) for s in INT.findall(name[len(prefix):])]
    if prefix in ("assign", "u") and len(nums) >= 2:
        return "bus", nums[0], None, nums[1]
    if prefix == "demand" and len(nums) >= 2:
        return "mission", nums[0], None, nums[1]
    if prefix == "x" and len(nums) >= 3:
        return "bus", nums[0], None, nums[2]
    if len(nums) >= 3:
        return "cell", nums[0], nums[1], nums[2]
    if len(nums) == 2:
        return "cell", nums[0], nums[1], None
    return None, None, None, None


def ranges(values):
    """Sorted integers as a text of ranges: [1, 2, 3, 7] -> "1-3, 7"."""
    values = sorted(values)
    parts, start, prev = [], None, None
    for v in values:
        if start is None:
            start = prev = v
        elif v == prev + 1:
            prev = v
        else:
            parts.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = v
    if start is not None:
        parts.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(parts)


def wrap(label, items, width=110):
    """The text label + items cut into lines of at most `width` characters."""
    lines, current = [], label
    for item in items:
        if len(current) + len(item) + 2 > width:
            lines.append(current.rstrip(", "))
            current = "    "
        current += item + ", "
    lines.append(current.rstrip(", "))
    return lines


def iis_summary(model):
    """Lines of text that summarise the IIS stored in the model (after computeIIS)."""
    groups = defaultdict(Counter)            # prefix -> Counter of kinds
    cells, buses, missions, days = set(), set(), set(), set()

    def take(kind, name):
        groups[name_prefix(name)][kind] += 1
        what, a, b, k = name_indices(name)
        if what == "cell":
            cells.add((a, b))
        elif what == "bus":
            buses.add(a)
        elif what == "mission":
            missions.add(a)
        if k is not None:
            days.add(k)

    counts = Counter()
    for c in model.getConstrs():
        if c.IISConstr:
            counts["constraints"] += 1
            take("linear", c.ConstrName)
    for q in model.getQConstrs():
        if q.IISQConstr:
            counts["quadratic constraints"] += 1
            take("quadratic", q.QCName)
    for g in model.getGenConstrs():
        if g.IISGenConstr:
            counts["general constraints"] += 1
            take("general", g.GenConstrName)
    for v in model.getVars():
        for flag, side in ((v.IISLB, "lower"), (v.IISUB, "upper")):
            if flag:
                counts["variable bounds"] += 1
                take(f"{side} bound", v.VarName)

    out = [f"IIS ({'minimal' if model.IISMinimal else 'not proved minimal'}): "
           + ", ".join(f"{counts[k]} {k}" for k in
                       ("constraints", "quadratic constraints", "general constraints", "variable bounds"))]
    out.append("by name prefix (kind: count):")
    for prefix, kinds in sorted(groups.items(), key=lambda kv: -sum(kv[1].values())):
        out.append(f"  {prefix}: " + ", ".join(f"{kind} {n}" for kind, n in sorted(kinds.items())))
    out += wrap(f"cells (i, l), {len(cells)}: ", [f"({i},{l})" for i, l in sorted(cells)])
    if buses:
        out += wrap(f"buses i of the assignment rows, {len(buses)}: ", [str(i) for i in sorted(buses)])
    if missions:
        out += wrap(f"missions j of the demand rows, {len(missions)}: ", [str(j) for j in sorted(missions)])
    out.append(f"days k, {len(days)}: " + (ranges(days) if days else "none in the names"))
    if len(out) > MAX_SUMMARY_LINES:
        out = out[:MAX_SUMMARY_LINES - 1] + [f"... ({len(out) - MAX_SUMMARY_LINES + 1} more lines cut)"]
    return out


def compute_iis(data, time_limit, threads, ilp_path):
    """Build the model of `data` (no solve), compute the IIS, write it to ilp_path, print the summary."""
    from fleet_management.config import load_config
    from fleet_management.degradation_model import base

    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    model = ctx.model
    model.update()
    model.Params.TimeLimit = float(time_limit)
    model.Params.Threads = int(threads)
    model.Params.DualReductions = 0
    print(f"---- IIS ---- computing (time limit {time_limit} s)", flush=True)
    start = time.perf_counter()
    try:
        model.computeIIS()
    except Exception as e:                   # for example: the model turns out to be feasible, or the time limit
        print(f"computeIIS failed: {type(e).__name__}: {e}")
        model.dispose()
        return
    print(f"computeIIS: {time.perf_counter() - start:.1f} s")
    model.write(str(ilp_path))
    print(f"IIS file     : {ilp_path}")
    for line in iis_summary(model):
        print(line)
    model.dispose()


def load_source(path):
    """A warm-start source (spec, Warm Starts) from a .npz or .h5 file: the keys H1, H2, x, m, r, r_cycles, ..."""
    import numpy as np

    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as f:
            raw = {key: f[key] for key in f.files}
    elif path.suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            raw = {key: f[key][()] for key in f.keys() if isinstance(f[key], h5py.Dataset)}
    else:
        raise ValueError(f"the start file must be .npz or .h5: {path}")
    source = {}
    for key, value in raw.items():
        value = np.asarray(value)
        if key in ("H1", "H2"):
            source[key] = int(value)
        elif key == "complete_binary_start":
            source[key] = bool(value)
        elif key == "completion_time_limit":
            source[key] = float(value)
        else:
            source[key] = value
    return source


def main():
    parser = argparse.ArgumentParser(description="Solve one case-study input and validate the result.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--time-limit", type=float, default=3600.0, help="Gurobi time limit in seconds")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--iis", action="store_true",
                        help="if the status is infeasible, compute an IIS and write <input stem>_iis.ilp beside the input")
    parser.add_argument("--fast", action="store_true",
                        help="set the run option fast = true (MIPFocus 1, Heuristics 0.5, ImproveStartGap 0.5, NoRelHeurTime)")
    parser.add_argument("--greedy-start", action="store_true",
                        help="build the greedy warm start from the input and pass it as a start (warm_start_mode start)")
    parser.add_argument("--start", metavar="PATH", default=None,
                        help="load a warm-start source (.npz or .h5, for example the output of rotation_start.py) "
                             "and pass it as a start (warm_start_mode start)")
    parser.add_argument("--symmetry-breaking", action="store_true",
                        help="set the run option symmetry_breaking = true (ordering rows of the classes of identical trains)")
    parser.add_argument("--gurobi-symmetry", type=int, default=None, metavar="N",
                        help="set the Gurobi parameter Symmetry to N (-1 automatic, 0 off, 1 conservative, 2 aggressive)")
    args = parser.parse_args()
    if args.start and args.greedy_start:
        parser.error("--start and --greedy-start are exclusive")

    from fleet_management.config import read_input
    from fleet_management.solver import solve_mapping
    from fleet_management.validation.validator import validate

    input_path = Path(args.input).resolve()
    result_path = input_path.with_name(input_path.stem + "_result.h5")
    report_path = input_path.with_name(input_path.stem + "_validation.yaml")
    ilp_path = input_path.with_name(input_path.stem + "_iis.ilp")
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    def settings(data):
        data["time_limit"] = float(args.time_limit)
        data["mip_gap"] = 0.05
        data["verbose"] = 1
        gurobi_params = dict(data.get("gurobi_params") or {})
        gurobi_params["Threads"] = threads
        if args.gurobi_symmetry is not None:
            gurobi_params["Symmetry"] = args.gurobi_symmetry
        data["gurobi_params"] = gurobi_params
        if args.fast:
            data["fast"] = True
        if args.symmetry_breaking:
            data["symmetry_breaking"] = True
        return data

    data = settings(read_input(input_path))

    print(f"input={input_path} time_limit={args.time_limit} threads={threads} "
          f"fast={args.fast} greedy_start={args.greedy_start} "
          f"symmetry_breaking={args.symmetry_breaking} gurobi_symmetry={args.gurobi_symmetry}", flush=True)
    warm_start, greedy = None, None
    if args.start:
        warm_start = load_source(args.start)
        print(f"start source {args.start}: keys {sorted(warm_start)}", flush=True)
    if args.greedy_start:
        from fleet_management.config import load_config
        from fleet_management.greedy_warm_start import build_greedy_warm_start
        t0 = time.perf_counter()
        warm_start, greedy = build_greedy_warm_start(load_config(data))
        print(f"greedy start built in {time.perf_counter() - t0:.1f} s", flush=True)
    start = time.perf_counter()
    if warm_start is not None:
        result = solve_mapping(data, result_path, warm_start=warm_start, warm_start_mode="start")
    else:
        result = solve_mapping(data, result_path)
    elapsed = time.perf_counter() - start

    performance = result.get("performance") or {}
    print("---- summary ----")
    print(f"symmetry     : symmetry_breaking {args.symmetry_breaking}, Gurobi Symmetry {args.gurobi_symmetry}")
    print(f"status       : {result.get('status')}")
    print(f"objective    : {result.get('objective')}")
    print(f"mip_gap      : {result.get('mip_gap')}")
    print(f"bound        : {result.get('bound')}")
    print(f"solve time   : {elapsed:.1f} s (wall, with model construction); "
          f"Gurobi runtime {performance.get('gurobi_runtime_seconds')} s")
    for key in ("variables", "binary_variables", "linear_constraints", "quadratic_constraints",
                "indicator_constraints", "nonzeros", "solutions_found", "branch_and_bound_nodes"):
        print(f"{key:24s}: {performance.get(key)}")
    if greedy is not None:
        print(f"greedy       : repairs {greedy.repairs}, replacements {greedy.replacements}, "
              f"repeatability feasible {greedy.repeatability_feasible} "
              f"(failures {greedy.repeatability_failures}, "
              f"maximum excess {greedy.maximum_repeatability_excess})")
        print(f"warm start   : {result.get('warm_start')}")
    elif args.start:
        print(f"warm start   : {result.get('warm_start')}")
    print(f"result file  : {result_path}")

    if args.iis and str(result.get("status")) in ("infeasible", "inf_or_unbounded", "infeasible_or_unbounded"):
        compute_iis(settings(read_input(input_path)), args.time_limit, threads, ilp_path)

    report = validate(str(input_path), str(result_path), str(report_path))
    failing = [c for c in report["checks"] if not c["passed"]]
    print("---- validation ----")
    print(f"passed       : {report['passed']}")
    print(f"max_violation: {report['max_violation']}")
    for c in failing:
        print(f"FAILED {c['name']}: violation {c['violation']} > tolerance {c['tolerance']}")
    print(f"report file  : {report_path}")


if __name__ == "__main__":
    main()
