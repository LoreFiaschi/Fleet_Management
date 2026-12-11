"""Spread of the degradation increments between the lines of each candidate depot.

Uses the component models of scoping.tex (section "Component models"):
  battery  mu = c_cal + k_EFC * L * e_j / E_nom,  e_j = e0 + k_theta*theta_j + P_HVAC / v_j
  tires    mu = r_drive * f_BEB * L * q_j,         q_j = 1
  inverter mu = delta_stop * G_j * s_j * L,        G_j grade factor (Semikron sinter model)
L = km per vehicle on a weekday (km_per_vehicle_wd). Inputs: the three line-feature CSV files.
Usage: python -I assess.py <case_study dir> <out csv>
"""
import csv
import math
import os
import statistics as st
import sys

sys.stdout.reconfigure(encoding="utf-8")
base, out = sys.argv[1], sys.argv[2]
FILES = {
    "Bassersdorf": "zurich_line_features.csv",
    "Hardau": "zurich_city_line_features.csv",
    "Hagenholz": "zurich_hagenholz_line_features.csv",
}

# battery (Table cs_parameters)
C_CAL, K_EFC, E0, K_TH, P_HVAC, E_NOM = 2.7e-5, 4.0e-5, 0.66, 0.065, 4.8, 264.0
# tires, drive axle
R_DRIVE, F_BEB = 0.16e-3, 1.35
# inverter
D_STOP, DT_REF, TJMIN, TON, A_STOP, G = 3.6e-7, 40.0, 60.0, 10.0, 1.0, 9.81
KB, K0 = 1.38e-23, 273.15


def nf(dtj):
    """Semikron power-cycling model, sintered chips without base plate (Wintrich 2024, Table 3)."""
    a0, a1, t0, lam, alpha, ea, c, gam = 2.05e11, 60, 38, 17, -4.3, 2.54e-20, 1.44, -1.21
    tjm = TJMIN + dtj / 2 + K0
    beta = math.exp(-(dtj - t0) / lam)
    ext = (a1 ** beta) * dtj ** (-beta)
    return a0 * ext * dtj ** alpha * math.exp(ea / (KB * tjm)) * (c + TON ** gam) / (c + 2 ** gam)


def fnum(x):
    return float(x) if x not in ("", None, "-") else 0.0


rows = []
for depot, fname in FILES.items():
    for r in csv.DictReader(open(os.path.join(base, fname), encoding="utf-8")):
        l0, l1 = fnum(r["length_km_d0"]), fnum(r["length_km_d1"])
        a0, a1 = fnum(r["ascent_m_d0"]), fnum(r["ascent_m_d1"])
        d0, d1 = fnum(r["descent_m_d0"]), fnum(r["descent_m_d1"])
        length = l0 + l1
        theta = (a0 + d0 + a1 + d1) / (length * 1000.0) * 100.0          # mean absolute grade, %
        theta_up = (a0 + a1) / (length * 1000.0 / 2.0)                    # mean uphill grade, fraction
        v = fnum(r["mean_speed_kmh"])
        s = fnum(r["stops_per_km"])
        km = fnum(r["km_per_vehicle_wd"])
        nj = fnum(r["n_j_wd"])
        e = E0 + K_TH * theta + P_HVAC / v
        x = G * theta_up / A_STOP
        gj = 0.5 * (nf(DT_REF) / nf((1 + x) * DT_REF) + nf(DT_REF) / nf((1 - x) * DT_REF))
        rows.append(dict(
            depot=depot, line=r["line"], n_j=nj, km_day=km, stops_km=s, speed=v, theta=theta,
            e_kwh_km=e, bat_cycle_per_1000km=K_EFC * e / E_NOM * 1000.0,
            bat_day=C_CAL + K_EFC * km * e / E_NOM,
            tire_day_mm=R_DRIVE * F_BEB * km,
            G=gj, inv_per_1000km=D_STOP * gj * s * 1000.0,
            inv_day=D_STOP * gj * s * km,
        ))

# check against the values stated in scoping.tex for lines 759 and 768
for r in rows:
    if r["depot"] == "Bassersdorf" and r["line"] in ("759", "768"):
        print(f"check {r['line']}: G={r['G']:.2f} inv/km={r['inv_per_1000km'] / 1000:.3g} "
              f"inv/day={r['inv_day']:.3g} tire/day={r['tire_day_mm']:.3f} mm")

keys = ["depot", "line", "n_j", "km_day", "stops_km", "speed", "theta", "e_kwh_km", "bat_cycle_per_1000km",
        "bat_day", "tire_day_mm", "G", "inv_per_1000km", "inv_day"]
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.4g}" if isinstance(r[k], float) else r[k]) for k in keys})


def spread(vals):
    vals = [v for v in vals if v > 0]
    return min(vals), max(vals), max(vals) / min(vals), st.pstdev(vals) / st.mean(vals)


print("\nPer depot: min | max | max/min | CV between lines (unweighted)")
metrics = [("e_kwh_km", "battery energy per km (kWh/km)"),
           ("bat_cycle_per_1000km", "battery cycle fade per 1000 km"),
           ("inv_per_1000km", "inverter damage per 1000 km"),
           ("km_day", "km per bus and weekday"),
           ("bat_day", "battery fade per bus-day"),
           ("tire_day_mm", "tire wear per bus-day (mm, drive)"),
           ("inv_day", "inverter damage per bus-day")]
for depot in FILES:
    sub = [r for r in rows if r["depot"] == depot]
    print(f"\n{depot} ({len(sub)} lines, {sum(r['n_j'] for r in sub):.0f} buses on a weekday)")
    for k, name in metrics:
        lo, hi, ratio, cv = spread([r[k] for r in sub])
        print(f"  {name:38s} {lo:.3g} | {hi:.3g} | {ratio:.2f} | {cv:.2f}")
    # main lines only: lines with at least 150 km per bus-day (full-day duties)
    main = [r for r in sub if r["km_day"] >= 150]
    print(f"  lines with >= 150 km per bus-day: {len(main)}: " + ", ".join(r['line'] for r in main))
    for k, name in metrics[:3] + metrics[4:]:
        if len(main) >= 2:
            lo, hi, ratio, cv = spread([r[k] for r in main])
            print(f"    {name:36s} {lo:.3g} | {hi:.3g} | {ratio:.2f} | {cv:.2f}")
    # rank correlation battery-per-km vs inverter-per-km
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0] * len(v)
        for pos, i in enumerate(order):
            rk[i] = pos
        return rk
    rb = ranks([r["bat_cycle_per_1000km"] for r in sub])
    ri = ranks([r["inv_per_1000km"] for r in sub])
    n = len(sub)
    rho = 1 - 6 * sum((a - b) ** 2 for a, b in zip(rb, ri)) / (n * (n * n - 1))
    print(f"  Spearman rank correlation, battery per km vs inverter per km: {rho:.2f}")
