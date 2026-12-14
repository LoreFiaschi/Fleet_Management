"""Consistency plot (spec, "Consistency plot"): the simulated state of one component of one bus beside the state that
the scheduling model tracks for the same schedule.

    python -m simulator plot --schedule S.npz --instance I.h5 --bus i --component C [--runs N] [--tag NAME] [--out ...]
    python -m simulator plot --from-csv FILE.csv [--out FILE.png]       (draw again from a CSV; needs matplotlib only)

Simulated: the state at the end of every day of the time line of step 8, in percent of tau (a tire: the most worn tire
of the axle), for the first run and the 10, 50 and 90 percent quantiles over N runs. The runs are those of step 9
(``montecarlo.simulate``, seed ``mc_seed``): the daily states come from ``failures.run_realisations`` through a
``failures.Trace``, which draws nothing, so the first run is the first run of ``validate``.
Model: the weekly mean mu_k of the library's reference trajectory of the cell, as the rotation start's report uses it
(``rotation_start.run_cell``: the transitory phase from the initial state, the operating phase from the fixed point y
of the loop row, the cycles chained; a cell with C cycles reads cycle ((c - 1) mod C) + 1 in repetition c). If the
reliability row uses another quantity (K of the Chernoff row, v of a quadratic row) its trajectory and its cap are
given too, in the units of that quantity.

The CSV has the columns ``COLUMNS``, preceded by comment lines ``# key: value`` (schedule, bus, type, component, row
quantity, marks); ``read_csv`` returns the table and these entries. The bus index is 1-based, as in failures.csv.
"""
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

from simulator import failures as fl
from simulator import montecarlo as mc
try:                                    # the model side needs the library; drawing from a CSV does not
    from fleet_management.greedy_warm_start import _cell_quantities, _cell_rows, _profiles, _row_cap
except ImportError:                     # pragma: no cover
    _cell_quantities = _cell_rows = _profiles = _row_cap = None

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROTATION_START = os.path.join(REPO, "case_study", "scripts", "instance", "rotation_start.py")
COLUMNS = ("day", "week", "repetition", "sim_run1", "sim_p10", "sim_p50", "sim_p90", "model_mean", "model_row", "cap")
DAYS_PER_WEEK = fl.DAYS
RUNS = 200


def _rotation_start():
    """The module of the rotation start (its ``run_cell`` is the model's trajectory), loaded by its path."""
    name = "fleet_rotation_start"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROTATION_START)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def find_component(names, component):
    """Index of a component by its name in the instance (case and punctuation do not matter)."""
    for l, nm in enumerate(names):
        if str(nm) == component:
            return l
    hits = [l for l, nm in enumerate(names) if slug(nm) == slug(component)]
    if len(hits) != 1:
        raise ValueError("component %r is not one of %s" % (component, ", ".join(repr(str(n)) for n in names)))
    return hits[0]


# ---------------------------------------------------------------------------
# The model's state
# ---------------------------------------------------------------------------
def model_series(model, cfg, sched, f, l):
    """The model's trajectory of cell (f, l) on the weeks of the time line.

    Returns a dict: ``mean`` (weekly mu, instance units), ``q`` and ``row`` (the row quantity, instance units),
    ``cap`` (array over the weeks, NaN if none), ``converged``. ``cfg`` is the library's config of the instance,
    ``sched`` a dict with x, m, r, r_cycles."""
    from types import SimpleNamespace
    rs = _rotation_start()
    s = SimpleNamespace(x=np.asarray(sched["x"], dtype=float), m=np.asarray(sched["m"], dtype=float),
                        r=np.asarray(sched["r"], dtype=float), rc=np.nan_to_num(np.asarray(sched["r_cycles"], dtype=float)))
    profiles = _profiles(cfg)
    quantities = _cell_quantities(cfg, f, l, profiles)
    rows = _cell_rows(cfg, f, l, profiles)
    run = rs.run_cell(cfg, s, f, l, quantities, rows)
    rep, wk, _, _ = fl.timeline(model)
    H2, C = int(cfg.H2), int(cfg.cycles[f, l])

    def weeks(q):
        trace, op = run["trans"][q], run["op"][q]
        return np.array([trace[wk[n]] if rep[n] == 0 else op[((rep[n] - 1) % C) * H2 + wk[n]]
                         for n in range(model.n_total)])

    mean = weeks("mu")
    q = rows["q"]
    row = weeks(q)
    if rows["kind"] == "cap":
        cap = np.full(len(mean), float(rows["cap"]))
    else:
        cap = _row_cap(mean, float(cfg.tau[f, l]), rows["c2"], rows["c1"], rows["form"], rows["tangent_ref"],
                       cfg.pwl_points)
    return dict(mean=mean, q=q, row=row, cap=cap, converged=bool(run["converged"]))


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
def build_series(model, cfg, sched, f, l, n_runs=RUNS, mc_seed=1):
    """The plotted series of bus ``f`` (0-based) and cell ``l`` as ``(DataFrame, meta)``, the simulation and the model.

    One row per day of the time line (``7 * n_total`` rows); ``meta`` holds the entries of the comment lines."""
    if not model.unit_valid[f, fl.UNIT_CELL == l].any():
        raise ValueError("bus %d has no component %s" % (f + 1, fl.KINDS[l]))
    tau = float(cfg.tau[f, l])
    trace = fl.Trace(f, l)
    _, first = mc.simulate(model, n_runs, mc_seed, trace=trace)
    states = trace.states().reshape(n_runs, -1) * 100.0 / tau              # (R, 7 n_total), percent of tau
    q10, q50, q90 = np.percentile(states, [10, 50, 90], axis=0)
    mdl = model_series(model, cfg, sched, f, l)
    rep, wk, _, _ = fl.timeline(model)
    days = np.arange(model.n_total * DAYS_PER_WEEK)
    mean = np.repeat(mdl["mean"], DAYS_PER_WEEK) * 100.0 / tau
    if mdl["q"] == "mu":                                                      # the row bounds the mean itself
        row, cap = mean, np.repeat(mdl["cap"], DAYS_PER_WEEK) * 100.0 / tau
    else:
        row, cap = np.repeat(mdl["row"], DAYS_PER_WEEK), np.repeat(mdl["cap"], DAYS_PER_WEEK)
    df = pd.DataFrame({"day": days + 1, "week": np.repeat(wk + 1, DAYS_PER_WEEK),
                       "repetition": np.repeat(rep, DAYS_PER_WEEK), "sim_run1": states[0], "sim_p10": q10,
                       "sim_p50": q50, "sim_p90": q90, "model_mean": mean, "model_row": row, "cap": cap},
                      columns=list(COLUMNS))
    acts = sorted({(n, a) for n, fb, u, a, _ in first.actions if fb == f and fl.UNIT_CELL[u] == l})
    meta = dict(bus=f + 1, type=model.type_name[f], component=fl.KINDS[l], row_quantity=mdl["q"], runs=n_runs,
                mc_seed=mc_seed, tau=100, weeks_per_year=model.W, converged=mdl["converged"],
                repairs=";".join(str(7 * n) for n, a in acts if a == "repair"),
                replacements=";".join(str(7 * n) for n, a in acts if a == "replacement"),
                failures=";".join(str(7 * n + d + 1) for n, d in sorted(set(trace.events))))
    return df, meta


def write_csv(df, meta, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for k, v in meta.items():
            fh.write("# %s: %s\n" % (k, v))
        fh.write(df.to_csv(index=False, float_format="%.6g").replace("\r\n", "\n"))


def read_csv(path):
    """The table and the entries of the comment lines (strings) of a CSV of ``write_csv``."""
    meta = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            k, _, v = line[1:].strip().partition(":")
            meta[k.strip()] = v.strip()
    return pd.read_csv(path, comment="#"), meta


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def _days(text):
    return [int(v) for v in str(text).split(";") if v.strip() != ""]


def draw(df, meta, png, title=None):
    """Draw the figure of a table to ``png`` (matplotlib, Agg backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    per_year = 7.0 * float(meta.get("weeks_per_year", 52))
    x = df["day"].to_numpy() / per_year                                      # end of each day, years
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.fill_between(x, df["sim_p10"], df["sim_p90"], color="tab:blue", alpha=0.2, linewidth=0,
                    label="simulated, 10 to 90 %")
    ax.plot(x, df["sim_p50"], color="tab:blue", linewidth=1.4, label="simulated, median")
    ax.plot(x, df["sim_run1"], color="0.25", linewidth=0.5, label="simulated, first run")
    ax.step(x, df["model_mean"], where="pre", color="tab:orange", linewidth=1.4, label="model, mean")
    ax.axhline(100.0, color="tab:red", linewidth=1.0, label="limit tau (100)")
    q = str(meta.get("row_quantity", "mu"))
    cap = df["cap"].to_numpy()
    if q == "mu":
        if np.isfinite(cap).any():
            ax.step(x, cap, where="pre", color="tab:orange", linewidth=1.0, linestyle="--", label="model, cap of the row")
    ax2 = None
    if q != "mu" and np.isfinite(df["model_row"].to_numpy()).any():
        ax2 = ax.twinx()
        ax2.step(x, df["model_row"], where="pre", color="tab:green", linewidth=1.0, label="model, row quantity %s" % q)
        if np.isfinite(cap).any():
            ax2.step(x, cap, where="pre", color="tab:green", linewidth=1.0, linestyle="--", label="model, cap of the row")
        ax2.set_ylabel("row quantity %s (its own units)" % q)
    mark = ax.get_xaxis_transform()
    for key, color, lo, hi, label in (("repairs", "tab:green", 0.0, 0.05, "planned repair"),
                                      ("replacements", "tab:purple", 0.05, 0.12, "planned replacement")):
        xs = [d / per_year for d in _days(meta.get(key, ""))]
        if xs:
            ax.vlines(xs, lo, hi, transform=mark, colors=color, linewidth=0.8, label=label)
    fails = _days(meta.get("failures", ""))
    if fails:
        fx = [d / per_year for d in fails]
        fy = [float(df["sim_run1"].iloc[d - 1]) for d in fails]
        ax.plot(fx, fy, linestyle="none", marker="x", color="tab:red", markersize=7, label="failure, first run")
    ax.set_xlabel("Years from the start of the transitory phase")
    ax.set_ylabel("State, percent of tau")
    ax.set_xlim(0, float(x.max()))
    ax.set_ylim(bottom=0)
    ax.set_title(title or "%s, bus %s (%s), %s" % (meta.get("schedule", ""), meta.get("bus", ""), meta.get("type", ""),
                                                  meta.get("component", "")), fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=4)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------
def run(cfg, schedule_path, instance_path, bus, component, n_runs=RUNS, out=None, name=None, tag=None):
    """The step plot. Returns the paths ``(png, csv)``.

    Writes ``<out_dir>/validation/<name>[_<tag>]/plots/bus<i>_<component>.png`` and ``.csv``; ``out`` (a path ending
    in .png, or a folder) replaces that location."""
    if n_runs < 1:
        raise ValueError("the number of runs must be at least 1, got %d" % n_runs)
    out_dir = cfg["out_dir"]
    stem = os.path.splitext(os.path.basename(str(schedule_path)))[0]
    name = name or stem + ("_" + tag if tag else "")
    model, icfg, sched, lines = mc.load_model(cfg, schedule_path, instance_path, out_dir)
    f = int(bus) - 1
    if not 0 <= f < model.F:
        raise ValueError("bus %d: the schedule has %d buses (1-based)" % (bus, model.F))
    l = find_component(icfg.component_names, component)
    df, meta = build_series(model, icfg, sched, f, l, n_runs, int(cfg.get("mc_seed", 1)))
    meta = dict(schedule=name, instance=os.path.basename(str(instance_path)), **meta)
    base = "bus%d_%s" % (bus, slug(component))
    if out and str(out).lower().endswith(".png"):
        png = str(out)
        folder = os.path.dirname(png) or "."
    else:
        folder = str(out) if out else os.path.join(out_dir, "validation", name, "plots")
        png = os.path.join(folder, base + ".png")
    os.makedirs(folder, exist_ok=True)
    csv_path = os.path.splitext(png)[0] + ".csv"
    write_csv(df, meta, csv_path)
    draw(df, meta, png)
    return png, csv_path


def run_from_csv(csv_path, out=None):
    """Draw the figure of a CSV written by ``run``; ``out`` is the PNG (default: beside the CSV)."""
    df, meta = read_csv(csv_path)
    png = out or os.path.splitext(csv_path)[0] + ".png"
    draw(df, meta, png)
    return png
