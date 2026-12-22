"""Solve one case-study input with fleet_management and check the result.

Usage: python solve_case.py INPUT [--time-limit SECONDS] [--threads N] [--iis] [--fast] [--greedy-start] [--rotation-start] [--start PATH]
       [--symmetry-breaking] [--gurobi-symmetry N] [--relaxation-rows] [--relaxation-set v1,v2,v3] [--lp-only]
       [--branch-priority "replacement=30,repair=20,depot=10,mission=0"] [--partition {none,vehicles,days}]
       [--partition-parts N] [--partition-place N] [--vehicle-groups-by-type] [--tag NAME] [--tie-break EPS[,SEED]]
       [--window-rows LENGTHS] [--window-components SUBSTRINGS] [--yearly-rows {balance,smir,both}]
       [--yearly-components SUBSTRINGS]

With --tie-break EPS[,SEED] (SEED default 0) every nonzero objective coefficient c_j of the built model is
replaced by c_j (1 + EPS u_j), u_j drawn uniformly in [0, 1) from numpy.random.default_rng(SEED) in the order of
model.getVars(). The input file and the matrix are not changed. This breaks the ties between identical buses.
It needs c_j >= 0, a lower bound >= 0 for these variables, a minimisation and an objective constant K >= 0,
so that c(S) <= c_pert(S) <= (1 + EPS) c(S) for every schedule S. At the end of the run the script prints the
exact true cost of the best schedule, K + sum c_j X_j with the original c_j, the bound of the perturbed problem
and the valid true bound K + (B_pert - K) / (1 + EPS). The result file keeps the perturbed objective and bound;
the true values are in the log (lines "true cost of the best schedule", "valid true bound", "true gap").
Not with --lp-only.

With --window-rows LENGTHS (a comma list, for example 1,2,4,8,13) the script adds the window rows of window_rows.py to the
model after the build and before the solve (also with --lp-only), and prints the number of rows and nonzeros per
length and the cells used and skipped. --window-components SUBSTRINGS (a comma list of substrings of the component
names, case-insensitive; default all) limits the rows to those components. Without the options nothing changes.

With --yearly-rows {balance,smir,both} the script adds the yearly wear rows of yearly_rows.py (the balance row yb_{i}_{l}
and the rounding cut ys_{i}_{l} of each cell) after the build and before the solve (also with --lp-only), and prints the
rows, nonzeros, cells used and skipped, and b and f of the cuts. --yearly-components SUBSTRINGS limits them to those
components. Without the options nothing changes.

With --rotation-start the script builds the depot-rotation warm start from the input (build_rotation_warm_start of
fleet_management.rotation_warm_start: lanes, missions, interventions, then the cost-aware improvement step) and passes it
as a start; it needs no file. The greedy start (--greedy-start) stays as the other built-in start.

With --start PATH the source may be a result file of an earlier run (.h5). Only the keys that the warm-start
spec defines are kept (x, m, r, r_cycles, H1, H2, complete_binary_start, completion_time_limit); the dropped keys
are printed. A source without H1 or H2 (a result file stores them as attributes) gets them from the instance.

With --lp-only the script builds the model (every other option honoured), relaxes it, solves the LP
with the time limit and threads, and prints the LP objective, the LP solve time, the number of rows
and columns and the parts of the objective at the LP solution (depot term versus repair and
replacement terms). It writes no file and does not run the validator.

The result file is written beside the input, as <input stem>_<tag>_result.h5, and the validation report as
<input stem>_<tag>_validation.yaml, so that parallel runs on one input never overwrite each other. The tag is
--tag NAME if given, else the Slurm job id (SLURM_JOB_ID), else a local time stamp YYYYmmdd-HHMMSS. Both paths are
printed at the start and at the end of the run. The script runs the structural validator on the result and prints
the summary. It needs Gurobi to solve.

With --iis, if the solve status is infeasible, the script builds the model again, computes an
irreducible infeasible subsystem (IIS) with Gurobi (time limit of the run), writes it to
<input stem>_iis.ilp beside the input and prints a summary: the members of the IIS grouped by
the name prefix of the row, and the cells (i, l) and the days that the names carry.
"""
import argparse
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

MAX_SUMMARY_LINES = 40
PREFIX = re.compile(r"^(.*?)(?:\[|_\d)")
INT = re.compile(r"\d+")


def run_paths(input_path, tag=None, environ=None):
    """The result file and the report file of one run, beside the input: <stem>_<tag>_result.h5 and
    <stem>_<tag>_validation.yaml. The tag is the given one, else SLURM_JOB_ID, else a time stamp."""
    environ = os.environ if environ is None else environ
    input_path = Path(input_path)
    if not tag:
        tag = environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")
    return (input_path.with_name(f"{input_path.stem}_{tag}_result.h5"),
            input_path.with_name(f"{input_path.stem}_{tag}_validation.yaml"))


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


def objective_parts(relaxed):
    """Value of the objective of the relaxed model at its solution, split by the kind of variable.

    Read from the coefficients of the model's objective (Model.getObjective) and the values of the
    variables, by the variable name: x[i,0,k] is the depot term C_M x_{i0k}, r[...] the replacement
    term, z[...] the repair term, any other variable (the damage u) is "other". Returns a dict
    kind -> value; the objective constant (ObjCon) is added to "other".
    """
    expr = relaxed.getObjective()
    parts = {"depot": 0.0, "repair": 0.0, "replacement": 0.0, "other": float(relaxed.ObjCon)}
    for t in range(expr.size()):
        var = expr.getVar(t)
        name = var.VarName
        if name.startswith("x[") and name.split(",")[1] == "0":
            kind = "depot"
        elif name.startswith("z["):
            kind = "repair"
        elif name.startswith("r["):
            kind = "replacement"
        else:
            kind = "other"
        parts[kind] += expr.getCoeff(t) * var.X
    return parts


VAR_KEY = re.compile(r"^([A-Za-z]+)\[(\d+),(\d+),(\d+)\]$")
CAP_ROW = re.compile(r"^(?:rel|v_max_user)_(\d+)_(\d+)_(\d+)$")


def _binary_stats(values, tol=1e-6):
    """(count, fractional, at one, sum, median of the fractional) of the values of binaries."""
    values = list(values)
    frac = sorted(v for v in values if tol < v < 1.0 - tol)
    if frac:
        mid = len(frac) // 2
        median = frac[mid] if len(frac) % 2 else 0.5 * (frac[mid - 1] + frac[mid])
    else:
        median = float("nan")
    return len(values), len(frac), sum(1 for v in values if v >= 1.0 - tol), float(sum(values)), median


def component_table(names, r_val, r_obj, m_val, z_val, z_obj, mu, caps, state, tol=1e-6):
    """Per-component diagnostics of the LP solution, from plain dicts (no Gurobi).

    names: component names (index l). r_val, m_val, z_val: value of x^r, x^m, z keyed (i, l, k);
    r_obj, z_obj: their objective coefficients, same keys. mu: values of the mean keyed (i, l, k).
    caps: (i, l) -> (state quantity, cap). state: quantity -> {(i, l, k): value}.
    Returns one dict per component, summed over buses i, days k and cycles.
    Damage with a replacement: the drop s_(k-1) - s_k of the mean (when positive) at the days
    k >= 1 where x^r > tol (the day increment is not available as data).
    """
    rows = []
    for l, name in enumerate(names):
        rk = {key: v for key, v in r_val.items() if key[1] == l}
        mk = {key: v for key, v in m_val.items() if key[1] == l}
        zk = {key: v for key, v in z_val.items() if key[1] == l}
        drop = 0.0
        for (i, _, k), v in rk.items():
            if v > tol and k >= 1 and (i, l, k - 1) in mu and (i, l, k) in mu:
                drop += max(0.0, mu[i, l, k - 1] - mu[i, l, k])
        ratios = []
        for (i, ll), (q, cap) in caps.items():
            if ll == l and cap > 0 and q in state:
                peak = [v for (a, b, _), v in state[q].items() if a == i and b == l]
                if peak:
                    ratios.append(max(peak) / cap)
        rows.append({
            "name": name,
            "repair_cost": sum(z_obj[key] * v for key, v in zk.items() if key in z_obj),
            "repl_cost": sum(r_obj[key] * v for key, v in rk.items() if key in r_obj),
            "repl": _binary_stats(rk.values(), tol),
            "rep": _binary_stats(mk.values(), tol),
            "z_sum": float(sum(zk.values())),
            "drop_repl": drop,
            "peak_ratio": max(ratios) if ratios else float("nan"),
        })
    return rows


def format_component_table(rows):
    """Lines of the fixed-width table of component_table."""
    head = ("per component (sums over buses, days, cycles). cost_R: C_R z; cost_rep: C_rep x^r (EUR as the "
            "objective counts); x^r and x^m: n=count, fr=fractional (1e-6..1-1e-6), one=at 1, sum, med=median "
            "of fractional; sum_z: damage removed by repairs; drop@r: sum of max(0, s_(k-1) - s_k) of the mean "
            "at days k>=1 with x^r>1e-6 (the day increment is not available, so the plain drop is used); "
            "peak/cap: largest state over the horizon / cap of its row")
    cols = (f"{'component':12s} {'cost_R':>11s} {'cost_rep':>11s} | "
            f"{'r.n':>5s} {'r.fr':>5s} {'r.one':>5s} {'r.sum':>8s} {'r.med':>6s} | "
            f"{'m.n':>5s} {'m.fr':>5s} {'m.one':>5s} {'m.sum':>8s} {'m.med':>6s} | "
            f"{'sum_z':>10s} {'drop@r':>10s} {'peak/cap':>8s}")
    lines = [head, cols]
    for row in rows:
        r, m = row["repl"], row["rep"]
        lines.append(f"{str(row['name'])[:12]:12s} {row['repair_cost']:11.5g} {row['repl_cost']:11.5g} | "
                     f"{r[0]:5d} {r[1]:5d} {r[2]:5d} {r[3]:8.4g} {r[4]:6.3f} | "
                     f"{m[0]:5d} {m[1]:5d} {m[2]:5d} {m[3]:8.4g} {m[4]:6.3f} | "
                     f"{row['z_sum']:10.5g} {row['drop_repl']:10.5g} {row['peak_ratio']:8.3f}")
    return lines


def lp_component_table(relaxed, names):
    """Read the variables of the solved relaxed model and return component_table's rows."""
    vals = {}
    objs = {}
    for var in relaxed.getVars():
        m = VAR_KEY.match(var.VarName)
        if m:
            key = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
            vals.setdefault(m.group(1), {})[key] = var.X
            objs.setdefault(m.group(1), {})[key] = var.Obj
    caps = {}
    constrs = relaxed.getConstrs()
    for c, cname in zip(constrs, relaxed.getAttr("ConstrName", constrs)):
        m = CAP_ROW.match(cname)
        if m and c.Sense == "<":
            row = relaxed.getRow(c)
            if row.size() == 1:
                vm = VAR_KEY.match(row.getVar(0).VarName)
                if vm and row.getCoeff(0) > 0:
                    caps[int(m.group(1)), int(m.group(2))] = (vm.group(1), c.RHS / row.getCoeff(0))
    state = {q: vals[q] for q in ("mu", "v", "R", "K") if q in vals}
    return component_table(names, vals.get("r", {}), objs.get("r", {}), vals.get("m", {}),
                           vals.get("z", {}), objs.get("z", {}), vals.get("mu", {}), caps, state)


def lp_only(data, time_limit, threads, presolve_first=False, window=None, yearly=None):
    """Build the model of `data`, relax it, solve the LP and print the LP summary. Writes no file.

    With `presolve_first` the MIP is presolved first (Model.presolve) and the presolved model is
    relaxed, so the LP is the root LP of the MIP; the component table needs the original names and is
    then left out. `window` is None or (lengths, components): the window rows are added after the build.
    `yearly` is None or (kind, components): the yearly rows of yearly_rows.py are added after the build."""
    from fleet_management.config import load_config
    from fleet_management.degradation_model import base

    cfg = load_config(data)
    t0 = time.perf_counter()
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    print(f"model built in {time.perf_counter() - t0:.1f} s", flush=True)
    if window is not None:
        from window_rows import add_window_rows, stats_lines
        names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
        for line in stats_lines(add_window_rows(ctx, window[0], window[1], names)):
            print(line, flush=True)
    if yearly is not None:
        from yearly_rows import add_yearly_rows, stats_lines as yearly_stats_lines
        names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
        for line in yearly_stats_lines(add_yearly_rows(ctx, yearly[0], yearly[1], names)):
            print(line, flush=True)
    source = ctx.model
    if presolve_first:
        t1 = time.perf_counter()
        presolved = ctx.model.presolve()
        presolved.update()
        print(f"MIP rows {ctx.model.NumConstrs}, columns {ctx.model.NumVars}; presolved rows "
              f"{presolved.NumConstrs}, columns {presolved.NumVars}, integer columns "
              f"{presolved.NumIntVars} (presolve {time.perf_counter() - t1:.1f} s)", flush=True)
        source = presolved
    relaxed = source.relax()
    relaxed.Params.TimeLimit = float(time_limit)
    relaxed.Params.Threads = int(threads)
    relaxed.update()
    start = time.perf_counter()
    relaxed.optimize()
    elapsed = time.perf_counter() - start
    print("---- LP summary ----")
    print(f"status       : {relaxed.Status} (Gurobi code; 2 is optimal)")
    print(f"rows         : {relaxed.NumConstrs}")
    print(f"columns      : {relaxed.NumVars}")
    print(f"LP solve time: {elapsed:.1f} s")
    print(f"run time     : {relaxed.Runtime:.1f} s")
    print(f"iterations   : IterCount {relaxed.IterCount}, BarIterCount {relaxed.BarIterCount}")
    try:
        print(f"Kappa        : {relaxed.Kappa:.6g} (estimated condition number of the optimal basis)")
    except Exception:      # GurobiError or AttributeError when no basis exists
        print("Kappa        : not available (no basis)")
    if relaxed.SolCount == 0:
        print("LP objective : none (no solution)")
        return
    value = relaxed.ObjVal
    print(f"LP objective : {value}")
    parts = objective_parts(relaxed)
    total = sum(parts.values())
    print("objective parts at the LP solution (coefficients of the model's objective times the values of "
          "the variables):")
    for kind, label in (("depot", "depot term C_M sum x_i0k"), ("repair", "repair terms C_R z"),
                        ("replacement", "replacement terms C_rep x^r"), ("other", "other (damage penalty)")):
        share = parts[kind] / total if total else float("nan")
        print(f"  {label:30s}: {parts[kind]:.6g}  ({100 * share:.1f} % of {total:.6g})")
    print(f"  depot share vs repair and replacement: depot {parts['depot']:.6g}, "
          f"repair + replacement {parts['repair'] + parts['replacement']:.6g}")
    if presolve_first:
        print("component table: not printed for the presolved model (its variables are not the named ones)")
        return
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    print("---- component table ----")
    for line in format_component_table(lp_component_table(relaxed, names)):
        print(line)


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


START_KEYS = ("x", "m", "r", "r_cycles", "H1", "H2", "complete_binary_start", "completion_time_limit")


def prepare_start(source, H1, H2):
    """A warm-start source restricted to the keys of the spec (spec, Warm Starts), with H1 and H2 filled in.

    Returns (new source, dropped keys, filled): `dropped` is the sorted list of keys that are not in
    START_KEYS, `filled` the list of H1, H2 taken from the arguments (the instance) because the source lacks
    them. complete_binary_start is never set: a result file is not a request for the completion."""
    kept = {key: value for key, value in source.items() if key in START_KEYS}
    dropped = sorted(key for key in source if key not in START_KEYS)
    filled = []
    for key, value in (("H1", H1), ("H2", H2)):
        if kept.get(key) is None:
            kept[key] = int(value)
            filled.append(key)
    return kept, dropped, filled


def parse_tie_break(text):
    """Parse "EPS" or "EPS,SEED" into (float EPS > 0, int SEED); SEED defaults to 0."""
    eps_text, _, seed_text = text.partition(",")
    try:
        eps = float(eps_text)
        seed = int(seed_text) if seed_text.strip() else 0
    except ValueError:
        raise SystemExit(f"--tie-break: '{text}' is not of the form EPS or EPS,SEED (a number and an integer)")
    if not eps > 0.0:
        raise SystemExit(f"--tie-break: EPS must be > 0 (got {eps_text})")
    return eps, seed


def tiebreak_factors(n, eps, seed):
    """The n factors 1 + eps u_j, u_j uniform in [0, 1), from numpy.random.default_rng(seed)."""
    import numpy as np

    return 1.0 + eps * np.random.default_rng(seed).random(n)


def true_bound(b_pert, constant, eps):
    """Valid bound of the true problem from a bound of the perturbed one: K + (B_pert - K) / (1 + EPS).

    For a schedule S with K >= 0 and c >= 0: c(S) <= c_pert(S) <= (1 + EPS) c(S), so every bound B_pert of
    the perturbed minimisation gives (B_pert - K) / (1 + EPS) + K as a bound of the true one."""
    return constant + (b_pert - constant) / (1.0 + eps)


def true_cost(c_orig, values, constant):
    """Exact cost K + sum_j c_j X_j with the original coefficients."""
    return float(constant) + float(sum(c * x for c, x in zip(c_orig, values)))


def install_tie_break(base, eps, seed):
    """Perturb the objective of the model that base.solve_mixed builds, and report the true values after the solve.

    Wraps base.apply_search_controls (called after the build, before the warm start and the solve) and
    base._append_final_progress (called right after the optimisation, before the model is disposed).
    Returns the dict `state`, filled with the report values."""
    state = {}
    original_controls = base.apply_search_controls
    original_final = base._append_final_progress

    def controls(ctx):
        result = original_controls(ctx)
        model = ctx.model
        model.update()
        if model.ModelSense != 1:
            raise SystemExit("--tie-break: the model must be a minimisation")
        constant = float(model.ObjCon)
        if constant < 0:
            raise SystemExit(f"--tie-break: the objective constant must be >= 0 (got {constant})")
        variables = model.getVars()
        c = model.getAttr("Obj", variables)
        lb = model.getAttr("LB", variables)
        for var, cj, lj in zip(variables, c, lb):
            if cj != 0.0 and (cj < 0.0 or lj < 0.0):
                raise SystemExit(f"--tie-break: variable {var.VarName} has objective coefficient {cj} and "
                                 f"lower bound {lj}; both must be >= 0")
        factors = tiebreak_factors(len(variables), eps, seed)
        used = [f for f, cj in zip(factors, c) if cj != 0.0]
        model.setAttr("Obj", variables, [cj * f for cj, f in zip(c, factors)])
        model.update()
        state.update({"c_orig": list(c), "constant": constant, "eps": eps})
        print(f"tie-break: {len(used)} objective coefficients perturbed, EPS {eps}, SEED {seed}, "
              f"largest factor {max(used) if used else 1.0:.8f}", flush=True)
        return result

    def final(model):
        original_final(model)
        if "c_orig" not in state:
            return
        k, e = state["constant"], state["eps"]
        if model.SolCount == 0:
            print("tie-break: no solution, no true cost")
            return
        variables = model.getVars()
        cost = true_cost(state["c_orig"], model.getAttr("X", variables), k)
        b_pert = float(model.ObjBound)
        b_true = true_bound(b_pert, k, e)
        gap = (cost - b_true) / cost if cost else float("nan")
        state.update({"cost": cost, "bound_perturbed": b_pert, "bound_true": b_true, "gap": gap})
        print("---- tie-break: true values (the objective of the run is the perturbed one) ----")
        print(f"true cost of the best schedule : {cost:.10g}")
        print(f"bound (perturbed)              : {b_pert:.10g}")
        print(f"valid true bound               : {b_true:.10g}")
        print(f"true gap                       : {gap:.6g}", flush=True)

    base.apply_search_controls = controls
    base._append_final_progress = final
    return state


def parse_branch_priority(text):
    """Parse "replacement=30,repair=20" into {"replacement": 30, "repair": 20} (integer values)."""
    result = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--branch-priority: '{item}' is not of the form key=value")
        try:
            result[key.strip()] = int(value)
        except ValueError:
            raise SystemExit(f"--branch-priority: the value of '{key.strip()}' must be an integer (got '{value}')")
    return result


def groups_by_type(data):
    """The bus types as lists of bus indices.

    The input stores no bus type, so the groups are the classes of buses equal in every bus-indexed
    input except the initial states and their anchors (symmetry_classes.py, second report): the buses
    of one type have equal data apart from the initial states, and the types differ.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from symmetry_classes import classes_ignoring_initial_states
    from fleet_management.config import load_config
    return classes_ignoring_initial_states(load_config(dict(data)))


def groups_by_class(data):
    """The classes of identical vehicles (cfg.symmetry_classes), plus one one-vehicle group per vehicle in no class."""
    from fleet_management.config import load_config
    cfg = load_config(dict(data))
    groups = [list(c) for c in cfg.symmetry_classes]
    in_class = {i for g in groups for i in g}
    groups += [[i] for i in range(cfg.F) if i not in in_class]
    return groups


def parse_gurobi_param(text):
    """Parse "NAME=VALUE" into (NAME, VALUE); VALUE is an int if it looks like one, else a float, else a string."""
    name, sep, value = text.partition("=")
    if not sep or not name.strip():
        raise SystemExit(f"--gurobi-param: '{text}' is not of the form NAME=VALUE")
    value = value.strip()
    for kind in (int, float):
        try:
            return name.strip(), kind(value)
        except ValueError:
            pass
    return name.strip(), value


def main():
    parser =argparse.ArgumentParser(description="Solve one case-study input and validate the result.")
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
    parser.add_argument("--rotation-start", action="store_true",
                        help="build the depot-rotation warm start (fleet_management.rotation_warm_start, with the "
                             "improvement step) from the input and pass it as a start (warm_start_mode start)")
    parser.add_argument("--start", metavar="PATH", default=None,
                        help="load a warm-start source (.npz or .h5, for example the output of rotation_start.py) "
                             "and pass it as a start (warm_start_mode start)")
    parser.add_argument("--symmetry-breaking", action="store_true",
                        help="set the run option symmetry_breaking = true (ordering rows of the classes of identical vehicles)")
    parser.add_argument("--gurobi-symmetry", type=int, default=None, metavar="N",
                        help="set the Gurobi parameter Symmetry to N (-1 automatic, 0 off, 1 conservative, 2 aggressive)")
    parser.add_argument("--relaxation-rows", action="store_true",
                        help="set the run option relaxation_rows = true (rows V1, V2, V3 that tighten the relaxation)")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES",
                        help="set the run option relaxation_row_set, a comma-separated subset of v1,v2,v3 "
                             "(default: all three); needs --relaxation-rows")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None,
                        help="set the run option v3_offmission: the off-mission term of row V3 is the daily increment "
                             "(default) or the largest one of the cell, a constant (spec Eq. a_v3max)")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None,
                        help="set the run option v3_form: row V3 against the day increment (default) or against "
                             "the net drop of the mean only (spec Eq. a_v3drop; not with --mean-dynamics removal)")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None,
                        help="set the run option mean_dynamics: the rows of the mean with the relaxation rows "
                             "(default) or the removal form (spec, section Removal form of the mean)")
    parser.add_argument("--presolve-first", action="store_true",
                        help="with --lp-only: presolve the MIP first (Model.presolve), then relax the presolved model "
                             "and solve it, so the LP is the root LP of the MIP; print the presolved sizes")
    parser.add_argument("--lp-only", action="store_true",
                        help="build the model, relax it (Model.relax), solve the LP with the time limit and threads, "
                             "print the LP objective, solve time, rows, columns and the objective parts; "
                             "write no file and do not run the validator")
    parser.add_argument("--branch-priority", metavar="SPEC", default=None,
                        help='set the run option branch_priority, for example "replacement=30,repair=20,depot=10,mission=0" '
                             "(keys replacement, repair, depot, mission, other; integer values; a missing key is 0)")
    parser.add_argument("--partition", choices=("none", "vehicles", "days"), default=None,
                        help="set the run option partition (parts of Gurobi's partition heuristic; it needs an incumbent, "
                             "so use it with --start or --greedy-start)")
    parser.add_argument("--partition-parts", type=int, default=None, metavar="N",
                        help="set the run option partition_parts (number of parts for days, or for vehicles without groups)")
    parser.add_argument("--partition-place", type=int, default=None, metavar="N",
                        help="set the run option partition_place (Gurobi PartitionPlace, bit vector, default 15)")
    parser.add_argument("--vehicle-groups-by-type", action="store_true",
                        help="set the run option vehicle_groups to the three bus types of the case study (HESS, MAN 12 E, "
                             "MAN 18 E); the input stores no type, so the groups are the classes of identical buses "
                             "equal in every per-bus input except the initial states and their anchors")
    parser.add_argument("--vehicle-groups-by-class", action="store_true",
                        help="set the run option vehicle_groups to the classes of identical vehicles (cfg.symmetry_classes) "
                             "plus one one-vehicle group for every vehicle in no class; exclusive with --vehicle-groups-by-type")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="set the Gurobi parameter NAME to VALUE (int if it looks like an int, else float, else "
                             "string); repeatable; merged with Threads and Symmetry")
    parser.add_argument("--tag", metavar="NAME", default=None,
                        help="run tag in the names of the result and report files; default: the Slurm job id "
                             "(SLURM_JOB_ID), else a time stamp YYYYmmdd-HHMMSS")
    parser.add_argument("--tie-break", metavar="EPS[,SEED]", default=None,
                        help="multiply every nonzero objective coefficient of the built model by 1 + EPS u, u uniform "
                             "in [0, 1) (numpy default_rng(SEED), SEED default 0); print the exact true cost and a "
                             "valid true bound at the end; not with --lp-only")
    parser.add_argument("--window-rows", metavar="LENGTHS", default=None,
                        help="add the window rows of window_rows.py with these lengths (comma list, for example "
                             "1,2,4,8,13) after the build, before the solve")
    parser.add_argument("--window-components", metavar="SUBSTRINGS", default=None,
                        help="with --window-rows: only the components whose name contains one of these substrings "
                             "(comma list, case-insensitive; default all)")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from yearly_rows import add_arguments as add_yearly_arguments, check_arguments as check_yearly_arguments
    add_yearly_arguments(parser)
    args = parser.parse_args()
    yearly_kind, yearly_components = check_yearly_arguments(parser, args)
    from window_rows import parse_window_components, parse_window_lengths
    window_lengths = parse_window_lengths(args.window_rows)
    window_components = parse_window_components(args.window_components)
    if window_lengths is None and window_components is not None:
        parser.error("--window-components needs --window-rows")
    if args.tie_break is not None and args.lp_only:
        parser.error("--tie-break is exclusive with --lp-only")
    tie_break = parse_tie_break(args.tie_break) if args.tie_break is not None else None
    if args.vehicle_groups_by_class and args.vehicle_groups_by_type:
        parser.error("--vehicle-groups-by-class and --vehicle-groups-by-type are exclusive")
    extra_params = dict(parse_gurobi_param(t) for t in args.gurobi_param)
    if sum(bool(v) for v in (args.start, args.greedy_start, args.rotation_start)) > 1:
        parser.error("--start, --greedy-start and --rotation-start are exclusive")
    if args.presolve_first and not args.lp_only:
        parser.error("--presolve-first needs --lp-only")
    if args.lp_only and (args.start or args.greedy_start or args.rotation_start or args.iis):
        parser.error("--lp-only is exclusive with --start, --greedy-start, --rotation-start and --iis")

    from fleet_management.config import read_input
    from fleet_management.solver import solve_mapping
    from fleet_management.validation.validator import validate

    input_path = Path(args.input).resolve()
    result_path, report_path = run_paths(input_path, args.tag, os.environ)
    print(f"result file  : {result_path}")
    print(f"report file  : {report_path}")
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
        gurobi_params.update(extra_params)
        data["gurobi_params"] = gurobi_params
        if args.fast:
            data["fast"] = True
        if args.symmetry_breaking:
            data["symmetry_breaking"] = True
        if args.relaxation_rows:
            data["relaxation_rows"] = True
        if args.relaxation_set is not None:
            data["relaxation_row_set"] = args.relaxation_set
        if args.v3_offmission is not None:
            data["v3_offmission"] = args.v3_offmission
        if args.v3_form is not None:
            data["v3_form"] = args.v3_form
        if args.mean_dynamics is not None:
            data["mean_dynamics"] = args.mean_dynamics
        if args.branch_priority is not None:
            data["branch_priority"] = branch_priority
        if args.partition is not None:
            data["partition"] = args.partition
        if args.partition_parts is not None:
            data["partition_parts"] = args.partition_parts
        if args.partition_place is not None:
            data["partition_place"] = args.partition_place
        if args.vehicle_groups_by_type or args.vehicle_groups_by_class:
            data["vehicle_groups"] = vehicle_groups
        return data

    branch_priority = parse_branch_priority(args.branch_priority) if args.branch_priority is not None else None
    vehicle_groups = None
    if args.vehicle_groups_by_type:
        vehicle_groups = groups_by_type(read_input(input_path))
        print(f"vehicle groups ({len(vehicle_groups)} bus types, sizes {[len(g) for g in vehicle_groups]}): "
              + ", ".join(f"{len(g)} buses {g[0]}..{g[-1]}" for g in vehicle_groups), flush=True)
    if args.vehicle_groups_by_class:
        vehicle_groups = groups_by_class(read_input(input_path))
        print(f"vehicle groups ({len(vehicle_groups)} groups by class, sizes {[len(g) for g in vehicle_groups]})", flush=True)
    data = settings(read_input(input_path))

    print(f"input={input_path} time_limit={args.time_limit} threads={threads} "
          f"fast={args.fast} greedy_start={args.greedy_start} rotation_start={args.rotation_start} "
          f"symmetry_breaking={args.symmetry_breaking} gurobi_symmetry={args.gurobi_symmetry} "
          f"relaxation_rows={args.relaxation_rows} v3_offmission={args.v3_offmission} "
          f"lp_only={args.lp_only} presolve_first={args.presolve_first}", flush=True)
    print(f"search controls: branch_priority={branch_priority} partition={args.partition} "
          f"partition_parts={args.partition_parts} partition_place={args.partition_place} "
          f"vehicle_groups_by_type={args.vehicle_groups_by_type} vehicle_groups_by_class={args.vehicle_groups_by_class}",
          flush=True)
    print(f"gurobi_params: {data['gurobi_params']}", flush=True)
    print(f"tie_break (EPS, SEED): {tie_break}", flush=True)
    if window_lengths is not None:
        print(f"window rows: lengths {window_lengths}, components {window_components}", flush=True)
    if yearly_kind is not None:
        print(f"yearly rows: kind {yearly_kind}, components {yearly_components}", flush=True)
    if args.lp_only:
        lp_only(data, args.time_limit, threads, presolve_first=args.presolve_first,
                window=None if window_lengths is None else (window_lengths, window_components),
                yearly=None if yearly_kind is None else (yearly_kind, yearly_components))
        return
    warm_start, greedy = None, None
    if args.start:
        from fleet_management.config import load_config
        raw_start = load_source(args.start)
        print(f"start source {args.start}: keys {sorted(raw_start)}", flush=True)
        instance = load_config(data)
        warm_start, dropped, filled = prepare_start(raw_start, instance.H1, instance.H2)
        if dropped:
            print(f"start: keys dropped (not in the warm-start spec): {dropped}", flush=True)
        if filled:
            print("start: H1 and H2 taken from the instance" if len(filled) == 2
                  else f"start: {filled[0]} taken from the instance", flush=True)
    if tie_break is not None:
        from fleet_management.degradation_model import base
        install_tie_break(base, *tie_break)
    if window_lengths is not None:
        from fleet_management.config import load_config
        from fleet_management.degradation_model import base
        from window_rows import install_window_rows
        cfg_names = list(load_config(data).component_names)
        install_window_rows(base, window_lengths, window_components, cfg_names)
    if yearly_kind is not None:
        from fleet_management.config import load_config
        from fleet_management.degradation_model import base
        from yearly_rows import install_yearly_rows
        cfg_names = list(load_config(data).component_names)
        install_yearly_rows(base, yearly_kind, yearly_components, cfg_names)
    if args.greedy_start:
        from fleet_management.config import load_config
        from fleet_management.greedy_warm_start import build_greedy_warm_start
        t0 = time.perf_counter()
        warm_start, greedy = build_greedy_warm_start(load_config(data))
        print(f"greedy start built in {time.perf_counter() - t0:.1f} s", flush=True)
    rotation = None
    if args.rotation_start:
        from fleet_management.config import load_config
        from fleet_management.rotation_warm_start import build_rotation_warm_start
        t0 = time.perf_counter()
        warm_start, rotation = build_rotation_warm_start(load_config(data))
        print(f"rotation start built in {time.perf_counter() - t0:.1f} s", flush=True)
    # SIGINT (sent by `scancel --signal=INT`, see EULER.md) stops Gurobi, which returns with status INTERRUPTED and keeps its
    # best solution; the result is then written and validated as after the time limit. This handler does not raise, so a
    # SIGINT that arrives after optimize() returns cannot cancel the writing of the result; a second SIGINT raises.
    import signal
    sigints = []

    def on_sigint(signum, frame):
        sigints.append(time.perf_counter())
        if len(sigints) > 1:
            raise KeyboardInterrupt
        print("SIGINT received: Gurobi stops the search; the best solution found is written", flush=True)

    signal.signal(signal.SIGINT, on_sigint)
    start = time.perf_counter()
    if warm_start is not None:
        result = solve_mapping(data, result_path, warm_start=warm_start, warm_start_mode="start")
    else:
        result = solve_mapping(data, result_path)
    elapsed = time.perf_counter() - start

    performance = result.get("performance") or {}
    print("---- summary ----")
    print(f"symmetry     : symmetry_breaking {args.symmetry_breaking}, Gurobi Symmetry {args.gurobi_symmetry}")
    print(f"search       : branch_priority {branch_priority}, partition {args.partition}, "
          f"partition_parts {args.partition_parts}, partition_place {args.partition_place}, "
          f"vehicle_groups_by_type {args.vehicle_groups_by_type}, vehicle_groups_by_class {args.vehicle_groups_by_class}")
    print(f"gurobi_params: {data['gurobi_params']}")
    print(f"status      : {result.get('status')}")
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
    elif rotation is not None:
        print(f"rotation     : repairs {rotation.repairs}, replacements {rotation.replacements}, "
              f"feasible {rotation.feasible}, objective {rotation.objective:.2f} "
              f"(construction {rotation.objective_before_improvement:.2f}, improvement step "
              f"{rotation.improvement_gain:.2f} in {rotation.improvement_seconds:.1f} s)")
        print(f"warm start   : {result.get('warm_start')}")
    elif args.start:
        print(f"warm start   : {result.get('warm_start')}")
    print(f"result file  : {result_path}")
    if sigints or str(result.get("status")) == "interrupted":
        print(f"interrupted  : status {result.get('status')}, SIGINT received {len(sigints)} time(s); "
              f"objective {result.get('objective')}")
    if str(result.get("status")) in ("interrupted", "time_limit") and result.get("objective") is None:
        print("no solution was found before the end of the run: the result file holds no schedule, no validation")
        return

    if args.iis and str(result.get("status")) in ("infeasible", "inf_or_unbounded", "infeasible_or_unbounded"):
        compute_iis(settings(read_input(input_path)), args.time_limit, threads, ilp_path)

    report = validate(str(input_path), str(result_path), str(report_path))
    failing = [c for c in report["checks"] if not c["passed"]]
    print("---- validation ----")
    print(f"passed       : {report['passed']}")
    print(f"max_violation: {report['max_violation']}")
    for c in failing:
        print(f"FAILED {c['name']}: violation {c['violation']} > tolerance {c['tolerance']}")
    print(f"result file  : {result_path}")
    print(f"report file  : {report_path}")


if __name__ == "__main__":
    main()
