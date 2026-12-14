"""Comparison of the simulation with the increments of the instance: check57.csv and check57.md.

check57.csv has a column seed: one set of rows per SUMO seed (quantiles over the blocks) and the set of the pooled
seeds (seed "all": quantiles over blocks and seeds). check57.md gives the pooled quantiles."""
import os

import numpy as np
import pandas as pd

QUANTITIES = [
    ("e_kwh_per_km", "energy per km (kWh/km)"),
    ("bat_cyc_per_km", "battery cycle fade per km"),
    ("bat_cal_per_day", "battery calendar fade per day"),
    ("wear_steer_mm_per_km", "wear per km, steer (mm/km)"),
    ("wear_drive1_mm_per_km", "wear per km, drive 1 (mm/km)"),
    ("wear_drive2_mm_per_km", "wear per km, drive 2 (mm/km)"),
    ("inv_damage_per_km", "inverter damage per km"),
    ("soc_min", "minimum SOC"),
    ("flagged_blocks", "flagged blocks (number)"),
    ("max_hourly_load", "largest hourly load (passengers)"),
    ("depot_returns", "depot returns (number)"),
    ("s_above_cap", "seconds above the traction cap"),
    ("inv_dTmax", "largest junction-temperature swing (K)"),
]


def _laws():
    from simulator.damage import laws
    return laws()


def instance_values(t, ln, temp, lw):
    """The instance's values for type t, line dict ln and air temperature temp, per quantity."""
    e = lw.energy_per_km_week(t, ln, temp)
    bat = lw.battery_increment_week(t, ln, temp)[0]
    cal7 = 7.0 * lw.C_CAL[t["chem"]]
    K = ln["K"]
    out = dict(e_kwh_per_km=e, bat_cyc_per_km=(bat - cal7) / K, bat_cal_per_day=cal7 / 7.0,
               inv_damage_per_km=lw.inverter_increment_week(t, ln, temp) / K)
    from simulator.damage import tire_rates          # the instance's tire_increment_week over K
    for rate, name in zip(tire_rates(t, lw), ("steer", "drive1", "drive2")):
        out["wear_%s_mm_per_km" % name] = float(rate)
    return out


def _per_block(df):
    """Per-km values of each row of damage.csv, by quantity name."""
    km = df["km"]
    return pd.DataFrame(dict(
        e_kwh_per_km=df["e_kwh_per_km"], bat_cyc_per_km=df["dmu_cyc"] / km, bat_cal_per_day=df["dmu_cal"],
        wear_steer_mm_per_km=df["wear_steer_mm"] / km, wear_drive1_mm_per_km=df["wear_drive1_mm"] / km,
        wear_drive2_mm_per_km=df["wear_drive2_mm"] / km, inv_damage_per_km=df["inv_D"] / km,
        soc_min=df["soc_min"], flagged_blocks=df["flagged"].astype(float),
        max_hourly_load=df["max_load"] if "max_load" in df else np.nan,
        depot_returns=df["depot_returns"] if "depot_returns" in df else np.nan,
        s_above_cap=df["s_above_cap"] if "s_above_cap" in df else np.nan,
        inv_dTmax=df["inv_dTmax"] if "inv_dTmax" in df else np.nan))


def max_hourly_load(ldir):
    p = os.path.join(ldir, "loads.csv")
    if not os.path.isfile(p):
        return np.nan
    d = pd.read_csv(p)
    return float(d["maximum"].max()) if "maximum" in d and len(d) else np.nan


def load_source(ldir):
    """Source of the loads of loads.csv: 'twin', 'vbz' or both joined by '+'; '-' without the file or the column."""
    p = os.path.join(ldir, "loads.csv")
    if not os.path.isfile(p):
        return "-"
    d = pd.read_csv(p)
    if "source" not in d or not len(d):
        return "-"
    return "+".join(sorted(set(d["source"].dropna().astype(str)))) or "-"


def check_table(df, line, loads_max=np.nan, lw=None, source="-"):
    """Rows (type, week, quantity, p10, median, p90, instance, note) for every type and week of df.

    The largest hourly load is a quantity per block (column max_load of df); without it, `loads_max` is the single
    value of the line. Its note is the source of the loads."""
    lw = lw or _laws()
    lines = lw.read_lines()
    ln = lines[str(line)]
    temps = lw.read_weekly_temperature()
    types = {lw.type_key(t): t for t in lw.types_for_line(str(line))}
    pb = _per_block(df)
    rows = []
    for (key, week), idx in df.groupby(["type", "week"]).groups.items():
        t = types[key]
        inst = instance_values(t, ln, float(temps[week - 1]), lw)
        sub = pb.loc[idx]
        for q, _ in QUANTITIES:
            if q == "flagged_blocks":
                v = float(sub[q].sum())
                rows.append((key, week, q, v, v, v, np.nan))
            elif q == "max_hourly_load" and "max_load" not in df:
                rows.append((key, week, q, np.nan, loads_max, np.nan, np.nan, source))
            else:
                x = sub[q].to_numpy(dtype=float)
                if np.isnan(x).all():
                    rows.append((key, week, q, np.nan, np.nan, np.nan, np.nan, source if q == "max_hourly_load" else ""))
                    continue
                rows.append((key, week, q, *np.nanquantile(x, [0.1, 0.5, 0.9]), inst.get(q, np.nan),
                             source if q == "max_hourly_load" else ""))
    return pd.DataFrame(rows, columns=["type", "week", "quantity", "p10", "median", "p90", "instance", "note"])


def _fmt(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.4g" % x


def write_md(tab, line, path, weeks):
    names = dict(QUANTITIES)
    out = ["# check57: simulation against the instance, line %s" % line, "",
           "Median and 10 %/90 % quantiles over the blocks and the seeds (pooled); instance = value of the instance "
           "for the line. Flagged blocks: number of flagged block-seeds.", ""]
    for key in tab["type"].unique():
        for w in weeks:
            sub = tab[(tab["type"] == key) & (tab["week"] == w)]
            if sub.empty:
                continue
            out += ["## %s, week %d" % (key, w), "", "| quantity | p10 | median | p90 | instance |",
                    "|---|---|---|---|---|"]
            for r in sub.itertuples(index=False):
                label = names[r.quantity] + (" (source: %s)" % r.note if r.quantity == "max_hourly_load" and r.note
                                             else "")
                out.append("| %s | %s | %s | %s | %s |" % (label, _fmt(r.p10), _fmt(r.median),
                                                          _fmt(r.p90), _fmt(r.instance)))
            out.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def check_table_seeds(df, line, loads_max=np.nan, lw=None, source="-"):
    """check_table for each seed of df (column seed; a table without it is seed 1) and for all seeds pooled.

    Rows (type, seed, week, quantity, p10, median, p90, instance, note); seed is the integer of the SUMO seed, or
    "all" for the pooled rows."""
    lw = lw or _laws()
    df = df if "seed" in df else df.assign(seed=1)
    parts = []
    for sd in sorted(df["seed"].unique()):
        t = check_table(df[df["seed"] == sd], line, loads_max, lw, source)
        t.insert(1, "seed", int(sd))
        parts.append(t)
    t = check_table(df, line, loads_max, lw, source)
    t.insert(1, "seed", "all")
    parts.append(t)
    return pd.concat(parts, ignore_index=True)


def run(cfg, line, out, df=None):
    """Write check57.csv (52 weeks, per seed and pooled) and check57.md (SAMPLE_WEEKS, pooled) in <out>/line<line>."""
    lw = _laws()
    ldir = (cfg or {}).get("line_dir") or os.path.join(out, "line" + str(line))
    if df is None:
        df = pd.read_csv(os.path.join(ldir, "damage.csv"), dtype={"block": str, "type": str})
    tab = check_table_seeds(df, line, max_hourly_load(ldir), lw, load_source(ldir))
    tab.to_csv(os.path.join(ldir, "check57.csv"), index=False)
    write_md(tab[tab["seed"].astype(str) == "all"], line, os.path.join(ldir, "check57.md"), lw.SAMPLE_WEEKS)
    return tab
