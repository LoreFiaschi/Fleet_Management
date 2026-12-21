"""Step 10: degradation calibration (spec, Section "Step 10: degradation calibration").

Reads damage.csv and tire_scale.csv of step 7 for each line, sets the tire constant on the fleet, takes the statistics of
the daily damage per type, line, week and component, and writes calibration.csv, eta.csv, tire_fleet_scale.csv and
report.md into <out_dir>/calibration/<name>/. The functions are pure (tables in, tables out); `run` reads and writes.
"""
import math
import os

import numpy as np
import pandas as pd

from simulator.damage import AXLES, laws, tire_rates

QUANTILE = 0.9
DAYS = 7                                    # days of a mission week
COMPONENTS = ("battery", "inverter", "tire_steer", "tire_drive1", "tire_drive2")
WEAR_COLUMN = {"tire_steer": "wear_steer_mm", "tire_drive1": "wear_drive1_mm", "tire_drive2": "wear_drive2_mm"}
AGGREGATIONS = ("mean", "quantile", "max")
CALIBRATION_COLUMNS = ["type", "line", "week", "component", "n", "m", "s2", "q", "dmax", "dmin",
                       "mu_mean", "mu_quantile", "mu_max", "V", "beta_mean", "beta_quantile", "beta_max", "b", "k_parts"]


def read_line_table(cfg, line, name, dtype=None):
    """The table `name` of the line: from line<L>_<tag> if the tag is set and the file is there, else from line<L>."""
    base = os.path.join(cfg["out_dir"], "line" + str(line))
    tag = cfg.get("tag")
    paths = ([base + "_" + str(tag)] if tag else []) + [base]
    for d in paths:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return pd.read_csv(p, dtype=dtype)
    raise FileNotFoundError("Step 10 needs %s of line %s (step 7); not found in %s." % (name, line, " or ".join(paths)))


def has_axle(t, axle):
    """False for the second drive axle of a type with two axles only (the type lacks it)."""
    return not (axle == "drive2" and t["axles"] == 1)


def component_values(df, key, t):
    """Use-dependent daily damage of each row of df (type `key`) of one part, per component: the battery's cycle
    fade (the calendar fade is added once per bus-day), the inverter's D and the wear of each axle that the type
    has (mm)."""
    out = {"battery": df["dmu_cyc"], "inverter": df["inv_D"]}
    for axle in AXLES:
        if has_axle(t, axle):
            out["tire_" + axle] = df[WEAR_COLUMN["tire_" + axle]]
    return out


def fleet_scale(scales, rates):
    """The fleet tire constant k_{v,a} = r_{v,a} sum_j L_{j,v,a} / sum_j R_{j,v,a}, and the factor k_{v,a} / k^(j)_{v,a}.

    scales: {line: tire_scale table (type, axle, k, R, L)}; rates: {(type, axle): r_{v,a}}.
    Returns (k, factor): k[(type, axle)], factor[(line, type, axle)]. A zero sum R gives k = 0; a factor is 1 where the
    constant of the line is 0 (its wear is 0)."""
    sums = {}
    for tab in scales.values():
        for r in tab.itertuples(index=False):
            s = sums.setdefault((r.type, r.axle), [0.0, 0.0])
            s[0] += float(r.R)
            s[1] += float(r.L)
    k = {key: (rates[key] * s[1] / s[0] if s[0] > 0 else 0.0) for key, s in sums.items()}
    factor = {}
    for line, tab in scales.items():
        for r in tab.itertuples(index=False):
            kj = float(r.k)
            factor[(line, r.type, r.axle)] = k[(r.type, r.axle)] / kj if kj > 0 else 1.0
    return k, factor


def sample_stats(x, quantile=QUANTILE):
    """n, mean, unbiased variance (0 for n = 1), quantile (linear interpolation), largest and smallest value."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    return dict(n=n, m=float(x.mean()), s2=float(x.var(ddof=1)) if n > 1 else 0.0,
                q=float(np.quantile(x, quantile)), dmax=float(x.max()), dmin=float(x.min()))


def battery_rate(beta_u, v, mu):
    """beta^A = 1 / (1 / beta_u + V / mu^A); beta_u where mu^A = 0."""
    return 1.0 / (1.0 / beta_u + v / mu) if mu > 0 else float(beta_u)


def bus_day_stats(st, k, cal=0.0):
    """Statistics of a bus-day from those of the use-dependent damage of one part (sample st), k parts per bus-day and
    the calendar fade cal per day. With f = k - floor(k): m = cal + k m_use; s2 = k s2_use + f (1 - f) m_use^2 (exact
    for floor(k) + Bernoulli(f) independent parts); q, dmax, dmin = cal + k times those of the part (the k parts of a
    day taken equally bad)."""
    f = k - math.floor(k)
    out = dict(st)
    out.update(m=cal + k * st["m"], s2=k * st["s2"] + f * (1.0 - f) * st["m"] ** 2, q=cal + k * st["q"],
               dmax=cal + k * st["dmax"], dmin=cal + k * st["dmin"])
    return out


def weekday_buses(lw, line):
    """n_j: the weekday buses (n_j_wd of the line table) of the line, at least 1."""
    return max(1, int(lw.read_lines()[str(line)]["n"][0]))


def calibration_row(key, line, week, comp, st, beta_u, k=1.0):
    """One row of calibration.csv from the statistics st of a sample of bus-days (seven days of a mission week) and
    the parts per bus-day k."""
    mu = {"mean": DAYS * st["m"], "quantile": DAYS * st["q"], "max": DAYS * st["dmax"]}
    v = DAYS * st["s2"]
    row = dict(type=key, line=line, week=week, component=comp, n=st["n"], m=st["m"], s2=st["s2"], q=st["q"],
               dmax=st["dmax"], dmin=st["dmin"], mu_mean=mu["mean"], mu_quantile=mu["quantile"], mu_max=mu["max"], V=v,
               k_parts=k)
    for a in AGGREGATIONS:
        row["beta_" + a] = battery_rate(beta_u, v, mu[a]) if comp == "battery" else np.nan
    row["b"] = DAYS * (st["dmax"] - st["dmin"]) if comp == "inverter" else np.nan
    return row


def eta_table(cal, types, eta_u, tau):
    """Rows (type, axle, eta_mean, eta_quantile, eta_max): eta^A = eta_u + max over lines and weeks with mu^A > 0 of
    V / (mu^A tau_a). tau(t, axle) is the tread limit of the axle (mm). eta_u where no week has mu^A > 0."""
    rows = []
    for key, t in types.items():
        for axle in AXLES:
            sub = cal[(cal["type"] == key) & (cal["component"] == "tire_" + axle)]
            if sub.empty:
                continue
            row = dict(type=key, axle=axle)
            for a in AGGREGATIONS:
                ok = sub[sub["mu_" + a] > 0]
                row["eta_" + a] = eta_u + float((ok["V"] / (ok["mu_" + a] * tau(t, axle))).max()) if len(ok) else eta_u
            rows.append(row)
    return pd.DataFrame(rows, columns=["type", "axle", "eta_mean", "eta_quantile", "eta_max"])


def generator_increment(lw, t, ln, comp, temp):
    """The instance generator's own weekly increment of the component for type t, line features ln, air temperature."""
    if comp == "battery":
        return lw.battery_increment_week(t, ln, temp)[0]
    if comp == "inverter":
        return lw.inverter_increment_week(t, ln, temp)
    return lw.tire_increment_week(t, ln, lw.STEER + AXLES.index(comp[len("tire_"):]))


def ratio_table(cal, types, lw, lines):
    """Rows (type, line, component, median, min, max, weeks): the ratio of mu^mean to the generator's own weekly
    increment over the weeks (those with a positive increment)."""
    feats = lw.read_lines()
    temps = lw.read_weekly_temperature()
    rows = []
    for (key, line, comp), sub in cal.groupby(["type", "line", "component"], sort=False):
        ln = feats.get(str(line))
        if ln is None:
            continue
        r = []
        for w, mu in zip(sub["week"], sub["mu_mean"]):
            g = generator_increment(lw, types[key], ln, comp, float(temps[int(w) - 1]))
            if g > 0:
                r.append(mu / g)
        if r:
            rows.append(dict(type=key, line=line, component=comp, median=float(np.median(r)), min=float(min(r)),
                             max=float(max(r)), weeks=len(r)))
    return pd.DataFrame(rows, columns=["type", "line", "component", "median", "min", "max", "weeks"])


def calibrate(damages, scales, lw, quantile=QUANTILE, buses=None):
    """The tables of step 10 from the damage tables {line: damage.csv} and the tire scales {line: tire_scale.csv}.

    ``buses``: {line: n_j}, the weekday buses of each line (default: n_j_wd of the generator's line table). The parts
    per bus-day of a type are k = P / n_j, P the distinct blocks of the type in the line's damage.csv.
    Returns dict(calibration, eta, fleet_scale, counts, types); counts: rows (type, line, n_rows, left_out, parts,
    buses, k_parts)."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("The quantile level must lie in [0, 1], got %r." % quantile)
    types = {lw.type_key(t): t for t in lw.TYPES}
    rates = {}
    for key, t in types.items():
        for a, r in enumerate(tire_rates(t, lw)):
            if has_axle(t, AXLES[a]):
                rates[(key, AXLES[a])] = float(r)
    k_fleet, factor = fleet_scale(scales, rates)

    rows, counts = [], []
    for line, df in damages.items():
        left = df["flagged"].astype(int) != 0
        n_j = int((buses or {}).get(line) or weekday_buses(lw, line))
        for key in dict.fromkeys(df["type"]):
            t = types[key]
            sel = df["type"] == key
            parts = int(df.loc[sel, "block"].astype(str).nunique())
            k = parts / n_j
            counts.append(dict(type=key, line=line, n_rows=int((sel & ~left).sum()), left_out=int((sel & left).sum()),
                               parts=parts, buses=n_j, k_parts=k))
            sub = df[sel & ~left]
            vals = component_values(sub, key, t)
            for comp in vals:
                x = vals[comp]
                if comp.startswith("tire_"):
                    x = x * factor.get((line, key, comp[len("tire_"):]), 1.0)
                for w in sorted(sub["week"].unique()):
                    cw = float(sub.loc[sub["week"] == w, "dmu_cal"].mean()) if comp == "battery" else 0.0
                    st = bus_day_stats(sample_stats(x[sub["week"] == w], quantile), k, cw)
                    rows.append(calibration_row(key, line, int(w), comp, st, float(lw.GAMMA_BETA), k))
    cal = pd.DataFrame(rows, columns=CALIBRATION_COLUMNS)
    eta = eta_table(cal, types, float(lw.TIRE_ETA), lambda t, axle: lw.TIRE_TAU[lw.tire_kind(t, lw.STEER + AXLES.index(axle))])
    fs = pd.DataFrame([dict(type=v, axle=a, k=k, **{"factor_line" + str(j): factor[(j, v, a)]
                                                    for j in scales if (j, v, a) in factor})
                       for (v, a), k in k_fleet.items()])
    return dict(calibration=cal, eta=eta, fleet_scale=fs, counts=pd.DataFrame(counts), types=types)


def fleet_scale_columns(lines):
    """Column names of tire_fleet_scale.csv: type, axle, k and the factor k / k^(j) of each line."""
    return ["type", "axle", "k"] + ["factor_line" + str(j) for j in lines]


def _fmt(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.4g" % x


def write_report(path, lines, tag, quantile, counts, ratios):
    out = ["# Step 10: degradation calibration", "",
           "Lines: %s. Tag: %s. Quantile level: %g (linear interpolation). Flagged rows of damage.csv are left out."
           % (", ".join(lines), tag or "-", quantile), "",
           "## Sample size", "", "| type | line | rows used | rows left out |", "|---|---|---|---|"]
    out += ["| %s | %s | %d | %d |" % (r.type, r.line, r.n_rows, r.left_out) for r in counts.itertuples(index=False)]
    out += ["", "## Parts per bus-day", "",
            "k = parts P of the type on the line / weekday buses n_j of the line; a bus-day sums K parts, "
            "K = floor(k) + Bernoulli(k - floor(k)).", "",
            "| type | line | parts P | buses n_j | k |", "|---|---|---|---|---|"]
    out += ["| %s | %s | %d | %d | %.4g |" % (r.type, r.line, r.parts, r.buses, r.k_parts)
            for r in counts.itertuples(index=False)]
    out += ["", "## Ratio of the weekly mean of the simulation to the generator's own increment", "",
            "Mu^mean over the generator's increment (battery_increment_week, inverter_increment_week, "
            "tire_increment_week), median and range over the weeks.", "",
            "| type | line | component | median | min | max | weeks |", "|---|---|---|---|---|---|---|"]
    out += ["| %s | %s | %s | %s | %s | %s | %d |" % (r.type, r.line, r.component, _fmt(r.median), _fmt(r.min),
                                                       _fmt(r.max), r.weeks) for r in ratios.itertuples(index=False)]
    out.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def run(cfg, lines, quantile=QUANTILE, name=None):
    """Step 10 for the lines `lines` (list of names); returns the folder <out_dir>/calibration/<name>.

    The tag is cfg["tag"]: damage.csv and tire_scale.csv are read from line<L>_<tag>, else from line<L>. The default
    name is the lines joined by '-', then '_' and the tag."""
    lw = laws()
    lines = [str(x) for x in lines]
    if not lines:
        raise SystemExit("Step calibrate needs --lines L1,L2,...")
    tag = cfg.get("tag")
    name = name or "-".join(lines) + ("_" + str(tag) if tag else "")
    damages = {j: read_line_table(cfg, j, "damage.csv", {"block": str, "type": str}) for j in lines}
    scales = {j: read_line_table(cfg, j, "tire_scale.csv", {"type": str, "axle": str}) for j in lines}
    res = calibrate(damages, scales, lw, quantile)
    folder = os.path.join(cfg["out_dir"], "calibration", name)
    os.makedirs(folder, exist_ok=True)
    res["calibration"].to_csv(os.path.join(folder, "calibration.csv"), index=False)
    res["eta"].to_csv(os.path.join(folder, "eta.csv"), index=False)
    res["fleet_scale"].reindex(columns=fleet_scale_columns(lines)).to_csv(
        os.path.join(folder, "tire_fleet_scale.csv"), index=False)
    ratios = ratio_table(res["calibration"], res["types"], lw, lines)
    write_report(os.path.join(folder, "report.md"), lines, tag, quantile, res["counts"], ratios)
    return folder
