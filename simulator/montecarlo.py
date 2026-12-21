"""Step 9: Monte Carlo repetitions of step 8, shares of failed units per week, comparison with the risk levels.

`run(cfg, schedule_path, instance_path, n_runs, out_dir)` reads the schedule (.npz of the warm-start format) and its
instance (.h5), the damage.csv of every line of the schedule (<out_dir>/line<L>/damage.csv; ``cfg["damage_csv"]``
may map a line to another path), and writes <out_dir>/validation/<schedule name>/ with failures.csv (first run),
montecarlo.csv, montecarlo.md and report.md. The random generator is numpy's default_rng(mc_seed).
"""
import csv
import math
import os
import sys
import time

import numpy as np
import pandas as pd

from simulator import failures as fl

Z95 = 1.959963984540054
DELTA_INVERTER = 0.01                       # the inverter's own risk level delta, added to epsilon
CHUNK = 100                                 # runs processed at once


def wilson(k, n, z=Z95):
    """Wilson score interval (low, high) of a share k / n; (0, 1) for n = 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return (0.0 if k <= 0 else max(0.0, centre - half)), (1.0 if k >= n else min(1.0, centre + half))


def levels(model, epsilon=None):
    """Risk level of each kind: epsilon (battery), delta + epsilon (inverter), epsilon (one tire). epsilon is the
    validator's own value when given, else the mean epsilon of the cell in the instance."""
    out = []
    for cell in range(5):
        if epsilon is not None:
            eps = float(epsilon)
        else:
            valid_bus = model.unit_valid[:, fl.UNIT_CELL == cell].any(axis=1)
            eps = float(np.mean(model.epsilon[valid_bus, cell])) if valid_bus.any() else float("nan")
        if cell == fl.INV:
            eps += DELTA_INVERTER
        out.append(eps)
    return out


def simulate(model, n_runs, mc_seed=1, chunk=CHUNK, record_first=True, trace=None):
    """Step 8 repeated n_runs times in chunks; returns (summed Result, Result of the first chunk).

    ``trace`` (a ``failures.Trace``) collects the daily states of one cell of one bus; it draws nothing."""
    rng = np.random.default_rng(mc_seed)
    total, first = None, None
    done = 0
    while done < n_runs:
        r = min(chunk, n_runs - done)
        res = fl.run_realisations(model, rng, r, record_first=record_first and first is None, trace=trace)
        if first is None:
            first = res
            total = fl.Result(counts=res.counts.copy(), n_units=res.n_units, n_runs=r, ever=res.ever.copy(),
                              first_n=res.first_n, first_day=res.first_day, max_ratio=res.max_ratio,
                              actions=res.actions)
        else:
            total.counts += res.counts
            total.ever += res.ever
            total.n_runs += r
        done += r
    return total, first


def share_rows(model, res, epsilon=None):
    """Rows (kind, repetition, week, p, low, high, level) of every kind and week of the time line."""
    rep_of, wk_of, _, _ = fl.timeline(model)
    lev = levels(model, epsilon)
    rows = []
    for cell in range(5):
        n = int(res.n_units[cell]) * res.n_runs
        if n == 0:
            continue
        for k in range(model.n_total):
            c = int(res.counts[cell, k])
            lo, hi = wilson(c, n)
            rows.append((fl.KINDS[cell], int(rep_of[k]), int(wk_of[k]) + 1, c / n, lo, hi, lev[cell]))
    return rows


def write_montecarlo_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("kind", "repetition", "week", "p", "ci_low", "ci_high", "level"))
        for r in rows:
            w.writerow((r[0], r[1], r[2]) + tuple("%.6g" % v for v in r[3:]))


def summary(model, res, rows, epsilon=None):
    """Per kind: the largest p_k (and its week), per repetition the largest p_k, the share with a failure."""
    out = {}
    lev = levels(model, epsilon)
    for cell, kind in enumerate(fl.KINDS):
        mine = [r for r in rows if r[0] == kind]
        if not mine:
            continue
        best = max(mine, key=lambda r: r[3])
        per_rep = {}
        for r in mine:
            if r[1] not in per_rep or r[3] > per_rep[r[1]][3]:
                per_rep[r[1]] = r
        n = int(res.n_units[cell]) * res.n_runs
        ever = int(res.ever[cell])
        out[kind] = dict(level=lev[cell], best=best, per_rep=per_rep, ever=ever, n=n, ever_ci=wilson(ever, n),
                         exceeds=best[3] > lev[cell], exceeds_ci=best[4] > lev[cell])
    return out


def write_md(model, summ, path, n_runs, mc_seed):
    lines = ["# Monte Carlo of the failures", "",
             "Runs: %d; seed of the generator: %d; buses: %d; time line: %d transitory weeks and %d operating years of "
             "%d weeks." % (n_runs, mc_seed, model.F, model.H1, model.C_max, model.H2), "",
             "`p` is the share of units failed at the end of a week, over buses and runs, with its 95 % Wilson "
             "interval. `exceeds` compares the point estimate with the level; `lower bound` compares the lower end of "
             "the interval.", ""]
    for kind, s in summ.items():
        b = s["best"]
        lines += ["## %s" % kind, "",
                  "- level %.4g; largest p = %.4g (repetition %d, week %d); exceeds: %s; lower bound exceeds: %s" %
                  (s["level"], b[3], b[1], b[2], "yes" if s["exceeds"] else "no", "yes" if s["exceeds_ci"] else "no"),
                  "- share of units with at least one failure over the time line: %.4g (95 %% interval %.4g to %.4g)" %
                  (s["ever"] / s["n"], s["ever_ci"][0], s["ever_ci"][1]), "",
                  "| repetition | largest p | week | exceeds the level |", "|---|---|---|---|"]
        for rep in sorted(s["per_rep"]):
            r = s["per_rep"][rep]
            lines.append("| %d | %.4g | %d | %s |" % (rep, r[3], r[2], "yes" if r[3] > s["level"] else "no"))
        lines.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def infer_lines(cfg, M):
    """Line codes of the instance's missions: cfg["schedule_lines"]; the line of cfg for one mission; all lines."""
    from simulator import laws
    given = cfg.get("schedule_lines")
    if given:
        lines = [str(x) for x in given]
    elif M == 1:
        lines = [str(cfg["line"])]
    elif M == len(laws.LINES):
        lines = list(laws.LINES)
    else:
        raise ValueError("cannot tell the lines of an instance with %d missions: set schedule_lines" % M)
    if len(lines) != M:
        raise ValueError("schedule_lines has %d entries, the instance %d missions" % (len(lines), M))
    return lines


def load_model(cfg, schedule_path, instance_path, out_dir):
    """The step 8 model of a schedule and its instance: returns ``(model, icfg, sched, lines)``.

    ``icfg`` is the library's config of the instance, ``sched`` the dict of the schedule (H1, H2, x, m, r, r_cycles),
    ``lines`` the line codes of the missions. Shared by ``run`` and by plot.py."""
    from fleet_management.config import load_config, read_input
    from simulator import laws
    icfg = load_config(read_input(instance_path))
    with np.load(schedule_path, allow_pickle=True) as z:
        sched = {k: z[k] for k in ("H1", "H2", "x", "m", "r", "r_cycles")}
    if int(sched["H1"]) != icfg.H1 or int(sched["H2"]) != icfg.H2:
        raise ValueError("the schedule (H1 = %s, H2 = %s) does not belong to the instance (H1 = %d, H2 = %d)"
                         % (sched["H1"], sched["H2"], icfg.H1, icfg.H2))
    lines = infer_lines(cfg, icfg.M)
    paths = cfg.get("damage_csv") or {}
    dfs = {}
    for ln in lines:
        p = paths.get(ln)
        if not p:
            p = os.path.join(out_dir, "line" + ln, "damage.csv")
            tag = cfg.get("tag")
            if tag:
                q = os.path.join(out_dir, "line%s_%s" % (ln, tag), "damage.csv")
                if os.path.isfile(q):
                    p = q
        if os.path.isfile(p):
            dfs[ln] = pd.read_csv(p, dtype={"block": str, "type": str})
    used = sorted({lines[j] for j in range(icfg.M) if (sched["x"][:, j + 1, :] > 0.5).any()})
    missing = [ln for ln in used if ln not in dfs]
    if missing:
        raise FileNotFoundError("no damage.csv for the lines %s (run step 7 first)" % ", ".join(missing))
    temps = laws.read_weekly_temperature()
    shapes = cfg.get("inverter_weibull_shape")
    model = fl.model_from_instance(icfg, sched, dfs, temps, lines,
                                   battery_cv=float(cfg.get("battery_factor_cv", 0.29)),
                                   tire_cv=float(cfg.get("tire_factor_cv", 0.30)),
                                   shapes=shapes if isinstance(shapes, dict) else None)
    return model, icfg, sched, lines


def run(cfg, schedule_path, instance_path, n_runs=None, out_dir=None, epsilon=None):
    """Steps 8 and 9 for a schedule and its instance. Returns the summary dict (see ``summary``). epsilon: the
    validator's own risk level (None: the instance's epsilon of each cell); cfg["epsilon"] is read when it is None."""
    t0 = time.time()
    n_runs = int(n_runs if n_runs is not None else cfg.get("n_runs", 1000))
    mc_seed = int(cfg.get("mc_seed", 1))
    out_dir = out_dir or cfg["out_dir"]
    name = str(cfg.get("validation_name") or os.path.splitext(os.path.basename(str(schedule_path)))[0])
    folder = os.path.join(out_dir, "validation", name)
    os.makedirs(folder, exist_ok=True)
    model, icfg, sched, lines = load_model(cfg, schedule_path, instance_path, out_dir)
    res, first = simulate(model, n_runs, mc_seed)
    fl.write_failures_csv(model, first, os.path.join(folder, "failures.csv"))
    if epsilon is None and cfg.get("epsilon") is not None:
        epsilon = float(cfg["epsilon"])
    rows = share_rows(model, res, epsilon)
    write_montecarlo_csv(rows, os.path.join(folder, "montecarlo.csv"))
    summ = summary(model, res, rows, epsilon)
    write_md(model, summ, os.path.join(folder, "montecarlo.md"), n_runs, mc_seed)
    counts = {}
    for nm in model.type_name:
        counts[nm] = counts.get(nm, 0) + 1
    rep = ["# Report of steps 8 and 9", "",
           "- schedule: %s; instance: %s" % (os.path.basename(str(schedule_path)), os.path.basename(str(instance_path))),
           "- buses: %d (%s); lines: %s" % (model.F, ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())),
                                          ", ".join(lines)),
           "- H1 = %d, H2 = %d, C_max = %d; runs %d; mc_seed %d; chunk %d" % (model.H1, model.H2, model.C_max, n_runs,
                                                                          mc_seed, CHUNK),
           "- damage tables: %s" % ", ".join("line %s type %s: %d blocks x %d seeds" % (lines[j], t, v.shape[0], v.shape[1])
                                           for (j, t), v in sorted(model.tables.items())),
           "- units per bus: battery 1, inverter 1, steer tires 2, drive tires 4 per drive axle",
           "- planned actions at the start of a week; the week's 7 days follow (a depot week adds the battery's "
           "off-mission law)",
           "- epsilon of the validator: %s" % ("%.4g (every kind; the inverter adds delta = %.2g)" % (epsilon, DELTA_INVERTER)
                                               if epsilon is not None else "the instance's epsilon of each cell"),
           "- time: %.1f s" % (time.time() - t0), ""]
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rep))
    return summ
