"""Plausibility check (B) of the simulator: energy per km by part, per line and bus type, by season.

The parts (step 5, columns of energy.csv) are set against the VBZ winter round trip of a MAN Lion's City 12 E
(case_study/bus_types_vbz.md, source B9, Table 1), the MAN efficiency run in Munich (B10) and the energy per km
of the instance generator. Seasons by the weekly mean air temperature T_w: winter T_w < 7 C (the diesel heater of
the MAN types is active), mild 7 <= T_w < 15 C, warm T_w >= 15 C. Prints and writes aggregates only.

Usage (on the cluster, in the repository folder):
    python case_study/scripts/plausibility/energy_split_report.py [TAG] [OUT_CSV]
TAG is the tag of the simulator runs (default calib2); OUT_CSV defaults to <out_dir>/plausibility/energy_split_<TAG>.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from simulator import config, laws  # noqa: E402

LINES = ("31", "89", "70", "67", "83", "99", "76", "42")
# B9, Table 1: one winter round trip of 44 km; drivetrain 57.07 kWh, heat pump 0.84 kWh, auxiliaries 11.98 kWh
B9 = {"drive_net": 57.07 / 44.0, "aux": 11.98 / 44.0, "hvac": 0.84 / 44.0, "total": (57.07 + 0.84 + 11.98) / 44.0}
B10_TOTAL = 0.66                                    # B10: MAN Lion's City 12 E, efficiency run, Munich, 18 May 2021


def season_of(temp):
    if temp < laws.HP_T_DIESEL:
        return "winter"
    return "mild" if temp < 15.0 else "warm"


def rows_of_line(line, tag, temps, feats, types):
    cfg = config.load(line, tag=tag, make_dirs=False)
    e = pd.read_csv(os.path.join(cfg["line_dir"], "energy.csv"))
    e = e[e["km"] > 0].copy()
    e["season"] = [season_of(temps[w - 1]) for w in e["week"].astype(int)]
    out = []
    for (tk, season), g in e.groupby(["type", "season"]):
        km = g["km"].sum()
        hours = g["h_moving"].sum() + g["h_standing"].sum()
        weeks = sorted(set(g["week"].astype(int)))
        inst = np.mean([laws.energy_per_km_week(types[tk], feats[line], temps[w - 1]) for w in weeks])
        total = g["E_kwh"].sum() / km
        out.append({
            "line": line, "type": tk, "season": season, "weeks": len(weeks), "blocks": len(g), "km": round(km, 1),
            "drive": g["e_drive_kwh"].sum() / km, "regen": g["e_regen_kwh"].sum() / km,
            "drive_net": (g["e_drive_kwh"].sum() - g["e_regen_kwh"].sum()) / km,
            "aux": g["e_aux_kwh"].sum() / km,
            "hvac": (g["e_hvac_moving_kwh"].sum() + g["e_hvac_standing_kwh"].sum()) / km,
            "total": total, "instance": inst, "ratio": total / inst,
            "standing_share": g["h_standing"].sum() / hours, "v_moving_kmh": km / g["h_moving"].sum(),
        })
    return out, cfg


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "calib2"
    temps = laws.read_weekly_temperature()
    feats = laws.read_lines()
    types = {laws.type_key(t): t for t in laws.TYPES}
    rows, cfg = [], None
    for line in LINES:
        r, cfg = rows_of_line(line, tag, temps, feats, types)
        rows += r
    df = pd.DataFrame(rows)
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(cfg["out_dir"], "plausibility", f"energy_split_{tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"references: B9 (VBZ MAN 12 E, winter trip, kWh/km) drive_net {B9['drive_net']:.3f}, aux {B9['aux']:.3f}, "
          f"hvac {B9['hvac']:.3f}, total {B9['total']:.3f}; B10 (Munich run, spring) total {B10_TOTAL:.2f}")
    cols = ["line", "type", "season", "weeks", "drive", "regen", "drive_net", "aux", "hvac", "total", "instance",
            "ratio", "standing_share", "v_moving_kmh"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for tk, g in df.groupby("type"):
        for season, h in g.groupby("season"):
            w = h["km"] / h["km"].sum()
            print(f"{tk} {season}: km-weighted over lines: drive_net {(w * h['drive_net']).sum():.3f}, aux "
                  f"{(w * h['aux']).sum():.3f}, hvac {(w * h['hvac']).sum():.3f}, total {(w * h['total']).sum():.3f}, "
                  f"instance {(w * h['instance']).sum():.3f}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
