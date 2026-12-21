"""Input generator of the case study (VBZ garage Hardau) for the package fleet_management.

Builds the input mapping of `case_study/instance_design.md` (sections 1-6; with --period week, section 8.1),
writes it as YAML, JSON or HDF5 (by the extension of --out), writes a report beside it (same name, suffix
`_report.md`) and runs the checks of section 7 of the design (none needs Gurobi).

Usage:
    python build_instance.py --H1 7 --H2 28 --out instance.yaml [--allow-battery-replacement | --no-allow-battery-replacement]
        [--C_M 600] [--tire-price 700] [--battery-price-nmc 230] [--battery-price-lfp 140]
        [--inverter-price-si 6600] [--inverter-price-sic 11800] [--epsilon 1e-3] [--spare-buses 0] [--no-check]
    python build_instance.py --period week --H1 13 --out instance.h5 [--cycles-long 10]    (spec version 1.2)
    python build_instance.py --period week --out confidential/instance.h5 --calibration DIR [--aggregation mean|quantile|max]
        (DIR: calibration.csv and eta.csv of step 10 of the simulator, spec/simulator_spec.tex; the output path must contain
        the word "confidential": the calibrated instance is derived from the Zurich digital twin)

Component order (L = 5): 0 battery (Gamma), 1 inverter (rainflow, Chernoff), 2 tires steer, 3 tires drive 1,
4 tires drive 2 (inverse Gaussian). Mission order (M = 8): lines 31, 89, 70, 67, 83, 99, 76, 42.
Day period: day k has the day type (k - 1) mod 7: 0-4 weekday, 5 Saturday, 6 Sunday; day 1 is a Monday.
Week period: H2 = 52; operating week h is week h of the year; transitory week t is week 52 - H1 + t of the year before.
Units: every damage is written in percent of its own limit (tau = 100 at every cell); the inverter cells use the
rainflow Chernoff row with a fixed parameter s per bus type (report, section "Units and the inverter row").

--calibration: for each bus of a type, component and line with a calibrated row, the mission increment is mu^A (original
unit, then scaled as the generator's own) in every week column; the battery's gamma_beta and gamma_beta_trans become arrays
(F, L, M, weeks) with beta^A (GAMMA_BETA where there is no row); the inverter support is b and the CGF is computed from it;
the tires' eta is eta^A of (type, axle). Pairs without a row, off-mission terms, initial states and replacement values keep
the generator's values.

The formulas of the grade factor and of the power-cycling life are copied from
`scripts/inverter/sic_params.py` (nf, grade) and the grade of a line from `scripts/depot_choice/assess.py`
(both are scripts that run on import, so they cannot be imported). Neither file is changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]                  # .../case_study
REPO = CASE.parent
try:
    import fleet_management  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))
from fleet_management.degradation_model.gamma import sharp_cap
from fleet_management.degradation_model.inverse_gaussian import ig_mean_cap
FEATURES_CSV = CASE / "zurich_city_line_features.csv"

# ---------------------------------------------------------------------------
# Constants of the design (every "our estimate" is a constant here or an argument)
# ---------------------------------------------------------------------------
LINES = ["31", "89", "70", "67", "83", "99", "76", "42"]          # missions, in this order (design s. 1)
DAY_TYPES = ["weekday", "Saturday", "Sunday"]
COMPONENTS = ["Battery", "Inverter", "Tires steer", "Tires drive 1", "Tires drive 2"]
BAT, INV, STEER, DRIVE1, DRIVE2 = range(5)

# Mean peak load per planned trip on a weekday, all hours (persons): line_loads.md, section 6, "Summary".
LINE_MEAN_PEAK_WD = {"31": 41.6, "89": 23.7, "70": 18.7, "67": 15.6, "83": 36.8, "99": 7.1, "76": 9.0, "42": 9.8}

# Bus types (design s. 2; bus_types_vbz.md s. 4). Axle shares of the empty mass: design s. 5.
MAN12_MASS = 14900.0
TYPES = [
    dict(name="HESS lighTram 10 Plug", short="HESS", n=15, mass=12450.0, e_nom=333.0, packs=4, chem="LFP",
         inv="SiC", drive_tire="N", axles=1, shares=(1 / 3, 2 / 3, 0.0)),
    dict(name="MAN Lion's City 12 E", short="MAN 12 E", n=22, mass=14900.0, e_nom=480.0, packs=6, chem="NMC",
         inv="Si", drive_tire="N", axles=1, shares=(1 / 3, 2 / 3, 0.0)),
    dict(name="MAN Lion's City 18 E", short="MAN 18 E", n=28, mass=22600.0, e_nom=640.0, packs=8, chem="NMC",
         inv="Si", drive_tire="R", axles=2, shares=(0.30, 0.35, 0.35)),
]
USABLE_SHARE = 0.65
PCT = 100.0                                     # every damage is written in percent of its own limit (tau = 100)
SPARE_TYPE = 2                                  # the extra buses of --spare-buses are MAN 18 E
RESTRICTED_LINES = ("31", "83")                 # only the MAN 18 E may serve them (design s. 1)

# Battery (design s. 3; scoping Table cs_parameters; types_battery.md s. 4)
E0, K_THETA, P_HVAC, PAX_MASS, LOAD_SHARE = 0.66, 0.065, 4.8, 68.0, 0.5
C_CAL = {"NMC": 2.3e-5, "LFP": 1.0e-5}
K_EFC_LFP = 4.0e-5
K_EFC_NMC_POINTS = ([0.4, 0.6, 0.8], [2.5e-5, 3.6e-5, 5.1e-5])
BAT_TAU, GAMMA_BETA, FADE_AT_REPAIR = 0.20, 60.0, 0.15
YEARS_IN_SERVICE = 3.75
BAT_MU0_MAX = 0.15

# Inverter (design s. 4; types_inverter.md s. 3)
DELTA_STOP = {"Si": 3.58e-7, "SiC": 1.05e-8}
DT_REF = {"Si": 40.0, "SiC": 22.6}
K_THICKNESS = {"Si": 1.0, "SiC": 0.33}
INV_TAU = {"Si": 0.573, "SiC": 0.395}
INV_SUPPORT = {"Si": 1.725, "SiC": 1.74}
G_ACC, A_STOP = 9.81, 1.0                       # x_j = g * theta_up / a (assess.py)
INV_MU0_MAX_SHARE = 0.5

# Tires (design s. 5; types_tires.md s. 5)
F_BEB = 1.35
TIRE_R = {"steer": 0.15e-3, "driveN": 0.16e-3, "driveR": 0.19e-3}                  # mm/km
TIRE_TAU = {"steer": 17.5, "driveN": 18.4, "driveR": 17.0}                         # mm
TIRE_RHO = {"steer": 0.2, "driveN": 0.2, "driveR": 0.15}
TIRE_CREP_P = {"steer": 2.0, "driveN": 4.0, "driveR": 2.0}                         # multiples of P
TIRE_CR_P = {"steer": 0.08, "driveN": 0.16, "driveR": 0.19}                        # per mm, multiples of P
TIRE_ETA = 0.09
TIRE_MU0_STAGGER = 5                            # mu_0 = ((i - 1) mod 5) / 5 of the reliability cap
DEPOT_WINDOWS = (1, 2, 4, 8, 13)                # periods w of the table "Depot capacity"

# Weekly design (design s. 8.1)
WEATHER_CSV = CASE / "data" / "zurich_weekly_temperature.csv"
T_ANN = 10.70                                   # annual mean air temperature, Zurich-Fluntern 2016-2025 (weather.md s. 3)
WEEKS = 52
P_HVAC_WINTER_SLOPE = 0.48                      # kW per K below 10 C: 4.8 + 0.48 (10 - T), 14.4 kW at -10 C
T_HVAC = 10.0
# Heat pump of the VBZ MAN Lion's City 12 E and 18 E: a diesel heater takes over "at temperatures below 7 C"; the heat
# pump used 0.84 kWh on a 44 km winter round trip (bus_types_vbz.md, source B9, Table 1)
HP_TYPES = ("MAN Lion's City 12 E", "MAN Lion's City 18 E")
HP_T_DIESEL = 7.0                               # C
HP_KWH_PER_KM = 0.84 / 44.0                     # 0.0191 kWh/km, electric HVAC energy of a MAN type below HP_T_DIESEL
T_OFF_MIN = 10.0                                # a parked bus in the garage does not fall below 10 C
TJMIN_REF = 60.0                                # reference minimum junction temperature (C), nf default
# Calendar temperature factor f_cal(T): linear between the points (types_battery.md s. 2, T1a-T1e)
F_CAL_T = [10.0, 20.0, 25.0, 30.0, 35.0]
F_CAL = {"LFP": [0.37, 0.72, 1.0, 1.37, 1.85], "NMC": [0.375, 0.72, 1.0, 1.41, 2.03]}
CYCLES_LONG = 10                                # cycles of the battery and the inverter (user, 11 Dec 2026)
SAMPLE_WEEKS = (3, 15, 33, 45)                  # winter, spring, summer, autumn (report)
REPORT_LINE = "70"

# Estimates that are command-line arguments
DEFAULTS = dict(C_M=600.0, tire_price=700.0, battery_price_nmc=230.0, battery_price_lfp=140.0,
                inverter_price_si=6600.0, inverter_price_sic=11800.0, epsilon=1e-3)


# ---------------------------------------------------------------------------
# Models (copies, see the header)
# ---------------------------------------------------------------------------
KB, K0 = 1.38e-23, 273.15
A0, A1, T0, LAM, ALPHA = 2.05e11, 60.0, 38.0, 17.0, -4.3
EA, C_NF, GAMMA_NF = 2.54e-20, 1.44, -1.21
TJMIN_C, TON = 60.0, 10.0


def nf(dT, kth=1.0, tjmin_c=TJMIN_C, ton=TON):
    """Cycles to failure of a sintered power module (copied from scripts/inverter/sic_params.py)."""
    beta = math.exp(-(dT - T0) / LAM)
    tjm = tjmin_c + dT / 2.0 + K0
    return (A0 * A1 ** beta * dT ** (-beta) * dT ** ALPHA * math.exp(EA / (KB * tjm))
            * (C_NF + ton ** GAMMA_NF) / (C_NF + 2.0 ** GAMMA_NF) * kth)


def grade(dT, x, kth=1.0):
    """Grade factor G_j (copied from scripts/inverter/sic_params.py)."""
    n0 = nf(dT, kth)
    return 0.5 * (n0 / nf((1 + x) * dT, kth) + n0 / nf((1 - x) * dT, kth))


def k_efc(chem, dod):
    if chem == "LFP":
        return K_EFC_LFP
    return float(np.interp(dod, *K_EFC_NMC_POINTS))      # constant outside [0.4, 0.8]


def _round9(x):
    return float(f"{float(x):.9g}")


def _round_up9(x):
    """x rounded up to 9 significant digits."""
    r = _round9(x)
    if r >= x or x == 0:
        return r
    return float(f"{r + 10.0 ** (math.floor(math.log10(abs(x))) - 8):.9g}")      # one unit of the 9th digit


def fnum(x):
    return float(x) if x not in ("", None, "-") else 0.0


def rho_week(km_wd, km_sa, km_su):
    """rho_j = (5 km_wd^2 + km_sa^2 + km_su^2) / (5 km_wd + km_sa + km_su)^2, 1/7 <= rho_j <= 1.

    The seven days of a week are independent terms of the inverter damage; day d has width f m_d with m_d
    proportional to its km per bus, so the Hoeffding budget of the week is sum_d b_d^2 = rho_j b_w^2.
    """
    return (5.0 * km_wd ** 2 + km_sa ** 2 + km_su ** 2) / (5.0 * km_wd + km_sa + km_su) ** 2


def read_lines():
    """The eight lines with their features (columns of zurich_city_line_features.csv)."""
    rows = {r["line"]: r for r in csv.DictReader(open(FEATURES_CSV, encoding="utf-8"))}
    out = {}
    for ln in LINES:
        r = rows[ln]
        length = fnum(r["length_km_d0"]) + fnum(r["length_km_d1"])
        a = fnum(r["ascent_m_d0"]) + fnum(r["ascent_m_d1"])
        d = fnum(r["descent_m_d0"]) + fnum(r["descent_m_d1"])
        theta = (a + d) / (length * 1000.0) * 100.0                      # mean absolute grade, % (assess.py)
        theta_up = a / (length * 1000.0 / 2.0)                           # as in assess.py
        out[ln] = dict(
            theta=theta, theta_up=theta_up, v=fnum(r["mean_speed_kmh"]), s=fnum(r["stops_per_km"]),
            L=[fnum(r["km_per_vehicle_wd"]), fnum(r["km_per_vehicle_sa"]), fnum(r["km_per_vehicle_su"])],
            n=[int(fnum(r["n_j_wd"])), int(fnum(r["n_j_sa"])), int(fnum(r["n_j_su"]))],
            peak=LINE_MEAN_PEAK_WD[ln])
        n_wd = max(1, out[ln]["n"][0])
        # km per bus-week K_j (design s. 8.1): the weekday buses serve the line all week
        out[ln]["K"] = (5.0 * fnum(r["veh_km_wd"]) + fnum(r["veh_km_sa"]) + fnum(r["veh_km_su"])) / n_wd
        # the days of a week are independent terms: Hoeffding budget of the week = rho_j b_w^2
        out[ln]["rho"] = rho_week(fnum(r["veh_km_wd"]) / n_wd, fnum(r["veh_km_sa"]) / n_wd, fnum(r["veh_km_su"]) / n_wd)
        x = G_ACC * theta_up / A_STOP
        out[ln]["x"] = x
        out[ln]["G"] = {"Si": grade(DT_REF["Si"], x, K_THICKNESS["Si"]),
                        "SiC": grade(DT_REF["SiC"], x, K_THICKNESS["SiC"])}
    return out


# ---------------------------------------------------------------------------
# Increments per bus type, component, line and day type class (0 weekday, 1 Saturday, 2 Sunday)
# ---------------------------------------------------------------------------
def energy_per_km(t, line):
    ratio = t["mass"] / MAN12_MASS
    w = PAX_MASS * (LOAD_SHARE * line["peak"]) / t["mass"]
    return ratio * (E0 + K_THETA * line["theta"]) * (1.0 + w) + P_HVAC / line["v"]


def battery_increment(t, line, dt):
    e = energy_per_km(t, line)
    km = line["L"][dt]
    dod = min(1.0, km * e / (USABLE_SHARE * t["e_nom"]))
    return C_CAL[t["chem"]] + k_efc(t["chem"], dod) * km * e / t["e_nom"], e, dod


def inverter_increment(t, line, dt):
    return DELTA_STOP[t["inv"]] * line["G"][t["inv"]] * line["s"] * line["L"][dt]


def axle_q(t):
    """Axle-load factor q_b,a of (steer, drive 1, drive 2): mass of the axle over that of the MAN 12 E axle."""
    ref = (MAN12_MASS / 3.0, MAN12_MASS * 2.0 / 3.0)
    s, d1, d2 = t["shares"]
    if t["axles"] == 1:
        return (t["mass"] * s / ref[0], t["mass"] * d1 / ref[1], 0.0)
    return (t["mass"] * s / ref[0], t["mass"] * d1 / ref[1], t["mass"] * d2 / ref[1])


def tire_kind(t, axle):
    return "steer" if axle == STEER else ("driveR" if t["drive_tire"] == "R" else "driveN")


def tire_increment(t, line, dt, axle):
    q = axle_q(t)[axle - STEER]
    return TIRE_R[tire_kind(t, axle)] * F_BEB * line["L"][dt] * q


def read_weekly_temperature():
    """Weekly mean air temperature T_w (C), w = 1..52, Zurich-Fluntern (`data/zurich_weekly_temperature.csv`)."""
    rows = list(csv.DictReader(open(WEATHER_CSV, encoding="utf-8")))
    assert [int(r["week"]) for r in rows] == list(range(1, WEEKS + 1))
    return np.array([float(r["mean_c"]) for r in rows])


def p_hvac(temp, type_name=None, v=None):
    """Heating and cooling power (kW): 4.8 at T >= 10 C, 4.8 + 0.48 (10 - T) below (design s. 8.1).

    A MAN type (`type_name`, the name of TYPES) at T < 7 C needs v (km/h, the line's speed v_j): its heating is a heat
    pump with a diesel heater from 7 C downwards, and its electric energy is HP_KWH_PER_KM kWh/km, so the power is
    HP_KWH_PER_KM v kW (design s. 8)."""
    if type_name in HP_TYPES and temp < HP_T_DIESEL:
        return HP_KWH_PER_KM * v
    return P_HVAC + P_HVAC_WINTER_SLOPE * max(0.0, T_HVAC - temp)


def f_cal(chem, temp):
    """Calendar temperature factor: linear between the points, constant beyond the ends."""
    return float(np.interp(temp, F_CAL_T, F_CAL[chem]))


def energy_per_km_week(t, line, temp):
    ratio = t["mass"] / MAN12_MASS
    w = PAX_MASS * (LOAD_SHARE * line["peak"]) / t["mass"]
    return ratio * (E0 + K_THETA * line["theta"]) * (1.0 + w) + p_hvac(temp, t["name"], line["v"]) / line["v"]


def battery_increment_week(t, line, temp):
    """Mission week: 7 c_cal + k_EFC(DOD) K e(T) / E_nom, DOD = (K / 7) e(T) / usable energy."""
    e = energy_per_km_week(t, line, temp)
    dod = min(1.0, (line["K"] / 7.0) * e / (USABLE_SHARE * t["e_nom"]))
    return 7.0 * C_CAL[t["chem"]] + k_efc(t["chem"], dod) * line["K"] * e / t["e_nom"], e, dod


def battery_off_week(t, temp):
    """Off-mission week (depot or idle): 7 c_cal f_cal(max(T, 10 C))."""
    return 7.0 * C_CAL[t["chem"]] * f_cal(t["chem"], max(temp, T_OFF_MIN))


def inverter_factor(t, temp):
    """F(T) = N_f(dT_ref, T_jmin,ref) / N_f(dT_ref, T_jmin,ref + T - T_ann) (the factor k_thickness cancels)."""
    dt = DT_REF[t["inv"]]
    return nf(dt, 1.0, TJMIN_REF) / nf(dt, 1.0, TJMIN_REF + temp - T_ANN)


def inverter_increment_week(t, line, temp):
    return DELTA_STOP[t["inv"]] * line["G"][t["inv"]] * line["s"] * line["K"] * inverter_factor(t, temp)


def tire_increment_week(t, line, axle):
    return TIRE_R[tire_kind(t, axle)] * F_BEB * line["K"] * axle_q(t)[axle - STEER]


FREE_SLOTS = 4                                  # free buses per week of the full design: 65 - 61 on a mission


def select_lines(codes):
    """Keep only the lines `codes` as missions and set the fleet to the buses that may serve them.

    Rule (--lines): F = (weekday demand of the kept lines) + FREE_SLOTS, so that, as in the full design, FREE_SLOTS
    buses per week are free for the depot visits. If a kept line is restricted (RESTRICTED_LINES), only the MAN 18 E
    may serve it and the fleet is MAN 18 E only; otherwise the fleet has all the types, in the proportions of the
    full design (largest remainders). The full set of lines keeps the fleet of the full design. The module
    constants LINES and TYPES are changed in place. Returns the text of the rule for the report.
    """
    global SPARE_TYPE
    codes = list(codes)
    full = list(LINES)
    bad = [c for c in codes if c not in full]
    if bad or len(set(codes)) != len(codes) or not codes:
        raise ValueError(f"--lines: unknown or repeated lines {bad}; known: {', '.join(full)}")
    codes = [c for c in full if c in codes]                          # keep the order of the design
    if codes == full:
        return "all eight lines: the fleet of the full design (15 HESS, 22 MAN 12 E, 28 MAN 18 E)"
    rows = {r["line"]: r for r in csv.DictReader(open(FEATURES_CSV, encoding="utf-8"))}
    demand = sum(int(fnum(rows[c]["n_j_wd"])) for c in codes)
    total = demand + FREE_SLOTS
    old = [dict(t) for t in TYPES]
    if any(c in RESTRICTED_LINES for c in codes):
        counts = [0] * len(old)
        counts[SPARE_TYPE] = total
    else:
        n_old = sum(t["n"] for t in old)
        exact = [t["n"] * total / n_old for t in old]
        counts = [int(math.floor(x)) for x in exact]
        for k in sorted(range(len(old)), key=lambda k: exact[k] - counts[k], reverse=True)[:total - sum(counts)]:
            counts[k] += 1
    keep = [k for k in range(len(old)) if counts[k] > 0]
    spare_name = old[SPARE_TYPE]["short"]
    TYPES[:] = [dict(old[k], n=counts[k]) for k in keep]
    SPARE_TYPE = [t["short"] for t in TYPES].index(spare_name) if spare_name in [t["short"] for t in TYPES] else 0
    LINES[:] = codes
    return (f"lines {', '.join(codes)}: weekday demand {demand} + {FREE_SLOTS} free buses per week = {total} buses "
            + ("(only MAN 18 E may serve a restricted line)" if any(c in RESTRICTED_LINES for c in codes)
               else "(all types, in the proportions of the full design)")
            + ": " + ", ".join(f"{t['n']} {t['short']}" for t in TYPES))


def eligibility(types, spare):
    """(F, M) bool and the type index of every bus."""
    type_of = [k for k, t in enumerate(types) for _ in range(t["n"])] + [SPARE_TYPE] * spare
    elig = np.ones((len(type_of), len(LINES)), dtype=bool)
    for i, k in enumerate(type_of):
        if types[k]["axles"] == 1:                    # HESS and MAN 12 E (design s. 1)
            for ln in RESTRICTED_LINES:
                elig[i, LINES.index(ln)] = False
    return elig, type_of


# ---------------------------------------------------------------------------
# The input mapping
# ---------------------------------------------------------------------------
COMP_KEYS = {BAT: "battery", INV: "inverter", STEER: "tire_steer", DRIVE1: "tire_drive1", DRIVE2: "tire_drive2"}
AXLE_KEYS = {"steer": STEER, "drive1": DRIVE1, "drive2": DRIVE2, "0": STEER, "1": DRIVE1, "2": DRIVE2}
AGGREGATIONS = ("mean", "quantile", "max")


def type_key(t):
    """Key of a bus type in the files of the simulator: 'MAN 18 E' -> 'MAN_18_E' (as simulator/laws.py)."""
    return t["short"].replace(" ", "_")


def _opt_float(s):
    s = "" if s is None else str(s).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    return float(s)


def read_calibration(folder, aggregation):
    """Read calibration.csv and eta.csv of step 10 of the simulator (spec simulator_spec, "Step 10").

    Returns (rows, etas). rows[(type_key, line, week, component_key)] = dict(mu, beta, b) with the columns of the
    aggregation (mu_<A>, beta_<A>) and b; a blank or nan entry is nan. etas[(type_key, axle index)] = eta_<A>.
    Columns: type, line, week, component, mu_mean, mu_quantile, mu_max, beta_mean, beta_quantile, beta_max, b;
    type, axle, eta_mean, eta_quantile, eta_max. The axle is steer, drive1, drive2 (or tire_steer, ... or 0, 1, 2).
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"unknown aggregation '{aggregation}'; known: {', '.join(AGGREGATIONS)}")
    folder = Path(folder)
    rows, etas = {}, {}
    with open(folder / "calibration.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["type"].strip(), str(r["line"]).strip(), int(float(r["week"])), r["component"].strip())
            rows[key] = dict(mu=_opt_float(r[f"mu_{aggregation}"]), beta=_opt_float(r.get(f"beta_{aggregation}")),
                             b=_opt_float(r.get("b")))
    with open(folder / "eta.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ax = r["axle"].strip()
            ax = AXLE_KEYS[ax[len("tire_"):] if ax.startswith("tire_") else ax]
            etas[(r["type"].strip(), ax)] = _opt_float(r[f"eta_{aggregation}"])
    return rows, etas


def day_type_class(k0):
    """Day type class (0 weekday, 1 Saturday, 2 Sunday) of day index k0 (0-based; day 1 is a Monday)."""
    r = k0 % 7
    return 0 if r < 5 else (1 if r == 5 else 2)


def build(args):
    lines = read_lines()
    H1, H2, spare = args.H1, args.H2, args.spare_buses
    elig, type_of = eligibility(TYPES, spare)
    F, M, L = len(type_of), len(LINES), len(COMPONENTS)
    eps = args.epsilon
    P = args.tire_price
    week = args.period == "week"
    need_trans = True if week else H1 % 7 != 0
    if week:
        temps = read_weekly_temperature()                             # T_w, w = 1..52
        op_cols = list(range(WEEKS))                                  # operating week h is week h of the year
        tr_cols = list(range(WEEKS - H1, WEEKS))                      # transitory week t: week 52 - H1 + t
        P_ = WEEKS
    else:
        temps = None
        op_cols = [day_type_class(H1 + h) for h in range(H2)]         # day type of operating entry h
        tr_cols = [day_type_class(k) for k in range(H1)]              # day type of transitory entry k
        P_ = 3

    # tables[(type, comp)] -> (M, P_) increments: P_ = 3 day types (day) or the 52 weeks of the year (week)
    tab, extra = {}, {}
    off_tab = {}                                                      # type -> (52,) off-mission battery increment
    for k, t in enumerate(TYPES):
        for c in range(L):
            tab[(k, c)] = np.zeros((M, P_))
        if week:
            off_tab[k] = np.array([battery_off_week(t, T) for T in temps])
        for j, ln in enumerate(LINES):
            for p in range(P_):
                if week:
                    T = temps[p]
                    mu, e, dod = battery_increment_week(t, lines[ln], T)
                    tab[(k, BAT)][j, p] = mu
                    extra[(k, j, p)] = (e, dod)
                    tab[(k, INV)][j, p] = inverter_increment_week(t, lines[ln], T)
                    tab[(k, STEER)][j, p] = tire_increment_week(t, lines[ln], STEER)
                    tab[(k, DRIVE1)][j, p] = tire_increment_week(t, lines[ln], DRIVE1)
                    if t["axles"] == 2:
                        tab[(k, DRIVE2)][j, p] = tire_increment_week(t, lines[ln], DRIVE2)
                    continue
                mu, e, dod = battery_increment(t, lines[ln], p)
                tab[(k, BAT)][j, p] = mu
                extra[(k, j, p)] = (e, dod)
                tab[(k, INV)][j, p] = inverter_increment(t, lines[ln], p)
                tab[(k, STEER)][j, p] = tire_increment(t, lines[ln], p, STEER)
                tab[(k, DRIVE1)][j, p] = tire_increment(t, lines[ln], p, DRIVE1)
                if t["axles"] == 2:
                    tab[(k, DRIVE2)][j, p] = tire_increment(t, lines[ln], p, DRIVE2)

    # ---- calibration (--calibration, step 10 of the simulator; design s. 8.3): the generator's own increments stay
    # in tab_gen (initial states are computed from them); tab gets mu^A where a calibrated row exists
    tab_gen = {key: v.copy() for key, v in tab.items()}
    beta_cal = {k: np.full((M, P_), np.nan) for k in range(len(TYPES))}      # beta^A per mission and week of the year
    b_cal = {k: np.full((M, P_), np.nan) for k in range(len(TYPES))}         # support b of the inverter (original unit)
    eta_cal = {}                                                              # (type, axle) -> eta^A
    cal_count = {}                                                            # (type, line, component) -> weeks calibrated
    calib = None
    if getattr(args, "calibration", None):
        cal_rows, cal_etas = read_calibration(args.calibration, args.aggregation)
        for k, t in enumerate(TYPES):
            for j, ln in enumerate(LINES):
                for c in range(L):
                    if c == DRIVE2 and t["axles"] == 1:
                        continue
                    n_w = 0
                    for p in range(P_):
                        r = cal_rows.get((type_key(t), ln, p + 1, COMP_KEYS[c]))
                        if r is None or not math.isfinite(r["mu"]):
                            continue
                        tab[(k, c)][j, p] = r["mu"]
                        n_w += 1
                        if c == BAT and math.isfinite(r["beta"]):
                            beta_cal[k][j, p] = r["beta"]
                        if c == INV and math.isfinite(r["b"]):
                            b_cal[k][j, p] = r["b"]
                    cal_count[(k, ln, c)] = n_w
            for c in (STEER, DRIVE1, DRIVE2):
                e = cal_etas.get((type_key(t), c))
                if e is not None and math.isfinite(e) and not (c == DRIVE2 and t["axles"] == 1):
                    eta_cal[(k, c)] = e
        calib = dict(folder=str(args.calibration), aggregation=args.aggregation, count=cal_count, eta=eta_cal)

    def weekday_mean_over_eligible(k, c):
        """Day: mean over the eligible lines of the weekday increment. Week: mean over the eligible lines and
        the 52 weeks of the year (design s. 8.1: the mean weekly increment)."""
        ok = [j for j in range(M) if elig[type_of.index(k), j]]
        if week:
            return float(np.mean([tab_gen[(k, c)][j, :].mean() for j in ok]))
        return float(np.mean([tab_gen[(k, c)][j, 0] for j in ok]))
    years_weeks = YEARS_IN_SERVICE * (WEEKS if week else 365.0)       # periods of the 3.75 years

    # ---- cell arrays (F, L) as object arrays so that None stays None
    def cell(fill=None):
        a = np.empty((F, L), dtype=object)
        a[:] = fill
        return a

    model, bound, rho, tau, mu0 = cell(), cell(), cell(), cell(), cell()
    c_rep, c_r, eta, gbeta, allow_rep, allow_repl, mu_off = cell(), cell(), cell(), cell(None), cell(), cell(), cell(0.0)
    gbeta_off = cell()
    inert = np.zeros((F, L), dtype=bool)
    for i, k in enumerate(type_of):
        t = TYPES[k]
        # battery
        model[i, BAT] = "gamma"
        tau[i, BAT] = BAT_TAU
        rho[i, BAT] = 1.0 / t["packs"]
        price = args.battery_price_nmc if t["chem"] == "NMC" else args.battery_price_lfp
        c_rep[i, BAT] = price * t["e_nom"]
        c_r[i, BAT] = price * t["e_nom"] / FADE_AT_REPAIR
        gbeta[i, BAT] = GAMMA_BETA
        gbeta_off[i, BAT] = GAMMA_BETA
        mu_off[i, BAT] = C_CAL[t["chem"]]
        mu0[i, BAT] = min(BAT_MU0_MAX, years_weeks * weekday_mean_over_eligible(k, BAT))
        allow_rep[i, BAT] = True
        allow_repl[i, BAT] = bool(args.allow_battery_replacement)
        # inverter
        model[i, INV] = "rainflow"
        bound[i, INV] = "chernoff"
        tau[i, INV] = INV_TAU[t["inv"]]
        rho[i, INV] = 1.0
        c_rep[i, INV] = args.inverter_price_si if t["inv"] == "Si" else args.inverter_price_sic
        c_r[i, INV] = 0.0
        mu0[i, INV] = min(INV_MU0_MAX_SHARE * INV_TAU[t["inv"]],
                          years_weeks * weekday_mean_over_eligible(k, INV))
        allow_rep[i, INV] = False
        allow_repl[i, INV] = True
        # tires
        for c in (STEER, DRIVE1, DRIVE2):
            model[i, c] = "inverse_gaussian"
            eta[i, c] = eta_cal.get((k, c), TIRE_ETA)
            if c == DRIVE2 and t["axles"] == 1:
                inert[i, c] = True
                tau[i, c], rho[i, c], mu0[i, c] = 1.0, 1.0, 0.0
                c_rep[i, c], c_r[i, c] = 0.0, 0.0
                allow_rep[i, c], allow_repl[i, c] = False, False
                continue
            kind = tire_kind(t, c)
            tau[i, c] = TIRE_TAU[kind]
            rho[i, c] = TIRE_RHO[kind]
            c_rep[i, c] = TIRE_CREP_P[kind] * P
            c_r[i, c] = TIRE_CR_P[kind] * P
            cap_il = ig_mean_cap(TIRE_ETA, TIRE_TAU[kind], eps)
            mu0[i, c] = ((i % TIRE_MU0_STAGGER) / TIRE_MU0_STAGGER) * cap_il                        # (((i - 1) mod 5) / 5) cap, i from 1
            allow_rep[i, c] = True
            allow_repl[i, c] = True

    # ---- units (change of units: every damage in percent of its own limit, tau = 100)
    cfac = np.ones((F, L))                                                # c_il = 100 / tau_il (tau in the original units)
    for i in range(F):
        for c in range(L):
            cfac[i, c] = PCT / float(tau[i, c])
    cfac_type = {(k, c): cfac[type_of.index(k), c] for k in range(len(TYPES)) for c in range(L)}

    # ---- inverter row: Chernoff with the Hoeffding-lemma CGF and a fixed s (original units first)
    kappa = math.log(1.0 / eps)
    inv_info = {}
    for k, t in enumerate(TYPES):
        i0 = type_of.index(k)
        ok = [j for j in range(M) if elig[i0, j]]
        m_w = tab[(k, INV)][ok][:, op_cols]                               # eligible missions x operating periods
        b_w = m_w * INV_SUPPORT[t["inv"]]
        if calib is not None:                                             # calibrated support b where it exists
            b_c = b_cal[k][ok][:, op_cols]
            b_w = np.where(np.isnan(b_c), b_w, b_c)
        rho_ok = np.array([lines[LINES[j]]["rho"] if week else 1.0 for j in ok])[:, None]
        a = float(np.mean(rho_ok * b_w ** 2) / np.mean(m_w))              # a = mean(B_w) / mean(m_w)
        tau_k = float(tau[i0, INV])
        x = (-a + math.sqrt(a * a + 8.0 * a * tau_k / kappa)) / (4.0 / kappa)      # tau - mu_star
        mu_star = tau_k - x
        s = 2.0 * kappa / x
        c_k = cfac_type[(k, INV)]
        inv_info[k] = dict(a=a, mu_star=mu_star, s=s, s_pct=s * tau_k / PCT, c=c_k, tau=tau_k, kappa=kappa)

    # ---- profiles (in percent units)
    def profile(cols):
        mu = np.zeros((F, L, M, len(cols)))
        cgf = np.full((F, L, M, len(cols)), np.nan)
        for i, k in enumerate(type_of):
            for c in range(L):
                mu[i, c] = tab[(k, c)][:, cols] * cfac[i, c]
            s_p = inv_info[k]["s_pct"]
            b = mu[i, INV] * INV_SUPPORT[TYPES[k]["inv"]]                # support width in percent
            if calib is not None:                                        # calibrated b (original unit), scaled as mu
                b_c = b_cal[k][:, cols] * cfac[i, INV]
                b = np.where(np.isnan(b_c), b, b_c)
            rho = np.array([lines[ln]["rho"] if week else 1.0 for ln in LINES])[:, None]   # budget B = rho b^2
            cgf[i, INV] = s_p * mu[i, INV] + s_p ** 2 * rho * b ** 2 / 8.0   # Hoeffding's lemma
        return mu, cgf

    def demand(cols):
        """d_jk per entry: the day type of the day (day), n_j_wd every week (week)."""
        if week:
            return np.array([[lines[ln]["n"][0]] * len(cols) for ln in LINES], dtype=int)
        return np.array([[lines[ln]["n"][dt] for dt in cols] for ln in LINES], dtype=int)

    mu_op, cgf_op = profile(op_cols)
    d_op = demand(op_cols)

    # ---- cell arrays in percent units; the originals stay in `orig` for the report and the tests
    orig = dict(tau=tau.copy(), mu0=mu0.copy(), c_r=c_r.copy(), gbeta=gbeta.copy(), gbeta_off=gbeta_off.copy())
    s_ch, cgf0, cgf_new = cell(), cell(), cell()
    for i, k in enumerate(type_of):
        for c in range(L):
            f_ = cfac[i, c]
            mu0[i, c] = mu0[i, c] * f_
            c_r[i, c] = c_r[i, c] / f_
            if gbeta[i, c] is not None:
                gbeta[i, c] = gbeta[i, c] / f_
            if gbeta_off[i, c] is not None:
                gbeta_off[i, c] = gbeta_off[i, c] / f_
            mu_off[i, c] = mu_off[i, c] * f_
            tau[i, c] = PCT
        s_p = inv_info[k]["s_pct"]
        s_ch[i, INV] = s_p
        # cgf_0 = s' mu_0', rounded up at 9 digits from the rounded s' and mu_0' that the file holds, so that the
        # check cgf_0 >= s' mu_0 of the library holds after the rounding of the writer
        cgf0[i, INV] = _round_up9(_round9(s_p) * _round9(mu0[i, INV]))
        cgf_new[i, INV] = s_p * 0.0                                       # replacement_mu = 0 (as new)
    cycles = None
    if week:
        # cycles: battery and inverter args.cycles_long, tires 1 (user, 11 Dec 2026)
        cycles = np.ones((F, L), dtype=int)
        cycles[:, BAT] = args.cycles_long
        cycles[:, INV] = args.cycles_long
        # off-mission battery profile: (F, L, 52), positive at the battery cells only
        off_op = np.zeros((F, L, WEEKS))
        for i, k in enumerate(type_of):
            off_op[i, BAT] = off_tab[k] * cfac[i, BAT]

    def clean(x):
        """numpy -> plain Python (nan -> None, floats at 9 significant digits), recursively."""
        if isinstance(x, np.ndarray):
            return [clean(y) for y in x] if x.ndim else clean(x.item())
        if isinstance(x, (list, tuple)):
            return [clean(y) for y in x]
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            return None if math.isnan(x) else float(f"{float(x):.9g}")
        return x

    def gbeta_profile(cols):
        """Calibrated gamma_beta: (F, L, M, len(cols)), beta^A where calibrated and GAMMA_BETA elsewhere at the
        battery cells (nan elsewhere), divided element-wise by the unit factor c of the cell."""
        out = np.full((F, L, M, len(cols)), np.nan)
        for i, k in enumerate(type_of):
            b = np.where(np.isnan(beta_cal[k]), GAMMA_BETA, beta_cal[k])[:, cols]
            out[i, BAT] = b / cfac[i, BAT]
        return out

    data = {
        "F": F, "M": M, "L": L, "H": [H1, H2],
        "component_names": COMPONENTS,
        "vehicles_per_mission": d_op,
        "eligible": elig,
        "model": model, "repair_model": "ardinf", "bound_method": bound,
        "reliability_impl": "exact", "encoding": "bigm",
        "tau": tau, "epsilon": eps, "rho": rho,
        "mu_0": mu0, "replacement_mu": 0.0, "replacement_as_new": False,
        "allow_repair": allow_rep, "allow_replacement": allow_repl,
        "mu": mu_op,
        "cgf": cgf_op, "s_chernoff": s_ch, "cgf_0": cgf0, "cgf_new": cgf_new,
        "mu_off": mu_off,
        "gamma_beta": gbeta, "gamma_beta_off": gbeta_off,
        "eta": eta,
        "C_M": args.C_M, "C_R": c_r, "C_rep": c_rep, "C_D": 0.0,
        "objective_mode": args.objective_mode,
    }
    args.evaluation_note = ""
    if args.objective_mode == "evaluation_total":
        if args.evaluation_years is not None:
            n_years, args.evaluation_note = args.evaluation_years, f"given by --evaluation-years {args.evaluation_years}"
        else:
            c_all = cycles if cycles is not None else np.ones((F, L), dtype=int)
            n_years = int(c_all.max())
            comps = [COMPONENTS[l] for l in range(L) if (c_all[:, l] == n_years).any()]
            args.evaluation_note = (f"inferred: C_max = {n_years}, the largest number of cycles of any cell "
                                    f"(components {', '.join(comps)}; {int((c_all == n_years).sum())} of {F * L} cells)")
        args.evaluation_years = n_years
        data["evaluation_horizon"] = args.H1 + n_years * args.H2
    if calib is not None:
        data["gamma_beta"] = gbeta_profile(op_cols)
    if week:
        data["mu_off"] = off_op
        data["cycles"] = cycles
        data["mu_off_trans"] = off_op[:, :, tr_cols]
    if need_trans:
        mu_tr, cgf_tr = profile(tr_cols)
        if calib is not None:
            data["gamma_beta_trans"] = gbeta_profile(tr_cols)
        data["vehicles_per_mission_trans"] = demand(tr_cols)
        data["mu_trans"] = mu_tr
        data["cgf_trans"] = cgf_tr
    # cgf_off and cgf_off_trans are 0 at the inverter (no off-mission increment): the defaults of the library
    data = {k: clean(v) for k, v in data.items()}
    # Inert and non-applicable entries of (F, L) arrays are already None; mu_off has 0 off the battery.
    tab_pct = {key: v * cfac_type[key] for key, v in tab.items()}                  # increments in percent
    off_pct = {k: v * cfac_type[(k, BAT)] for k, v in off_tab.items()}
    ctx = dict(lines=lines, tab=tab_pct, tab_orig=tab, extra=extra, type_of=type_of, elig=elig, inert=inert,
               mu0=mu0, tau=tau, c_rep=c_rep, c_r=c_r, rho=rho, d_by_type=None, need_trans=need_trans, week=week,
               temps=temps, off_tab=off_pct, cfac_type=cfac_type, inv_info=inv_info, orig=orig, op_cols=op_cols,
               calib=calib)
    return data, ctx


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_yaml(data, path):
    import yaml
    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump(data, f, Dumper=dumper, sort_keys=False, default_flow_style=None, width=200)


def write_json(data, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f)


def _flat(x):
    if isinstance(x, list):
        for y in x:
            yield from _flat(y)
    else:
        yield x


def write_h5(data, path):
    """Flat HDF5 layout of the spec (Input File Schema): scalars as attributes, numeric arrays as float64
    datasets (None as NaN), string arrays as string datasets (None as the empty string), flags as bool."""
    import h5py
    with h5py.File(path, "w") as f:
        for key, v in data.items():
            if isinstance(v, dict):
                f.attrs[key] = json.dumps(v)
            elif isinstance(v, (str, bool, int, float)):
                f.attrs[key] = v
            elif isinstance(v, list):
                leaves = list(_flat(v))
                if all(isinstance(y, bool) for y in leaves):
                    f.create_dataset(key, data=np.array(v, dtype=bool))
                elif all(isinstance(y, str) or y is None for y in leaves):
                    arr = np.array([("" if y is None else y) for y in leaves], dtype=object).reshape(
                        np.array(v, dtype=object).shape)
                    f.create_dataset(key, data=arr, dtype=h5py.string_dtype("utf-8"))
                elif key == "H":
                    f.attrs[key] = np.array(v, dtype=np.int64)
                else:
                    arr = np.array([(np.nan if y is None else y) for y in leaves], dtype=np.float64)
                    f.create_dataset(key, data=arr.reshape(np.array(v, dtype=object).shape))
            else:
                raise TypeError(f"cannot write {key}: {type(v)}")


def write_input(data, path):
    ext = Path(path).suffix.lower()
    if ext in (".yaml", ".yml"):
        write_yaml(data, path)
    elif ext == ".json":
        write_json(data, path)
    elif ext in (".h5", ".hdf5"):
        write_h5(data, path)
    else:
        raise ValueError(f"unsupported extension '{ext}' (use .yaml, .json or .h5)")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt(x, digits=3):
    return f"{x:.{digits}g}"


def calibration_section(args, ctx):
    """Section "Calibration of the increments": folder, aggregation, and per type and line the source of each component."""
    cal = ctx["calib"]
    out = ["## Calibration of the increments (--calibration)\n",
           f"Calibration folder: `{cal['folder']}`. Aggregation: {cal['aggregation']}. The instance is derived from the "
           "Zurich digital twin and stays in a confidential folder. Where a row exists, the mission increment is mu^A "
           "(original unit, then scaled as the generator's own), the battery gamma_beta is beta^A, the inverter support "
           "is b and the tire eta is eta^A of (type, axle); elsewhere the generator's values are used. Off-mission "
           "terms, initial states and replacement values are the generator's.\n",
           "Source per type, line and component: `calibration (n/52)` = weeks with a calibrated increment, "
           "`generator` = none.\n",
           "| Type | Line | " + " | ".join(COMPONENTS) + " |", "|---|---|" + "---|" * len(COMPONENTS)]
    for k, t in enumerate(TYPES):
        for ln in LINES:
            cells = []
            for c in range(len(COMPONENTS)):
                if c == DRIVE2 and t["axles"] == 1:
                    cells.append("inert")
                    continue
                n = cal["count"].get((k, ln, c), 0)
                cells.append(f"calibration ({n}/{WEEKS})" if n else "generator")
            out.append(f"| {t['short']} | {ln} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("Tire eta per type and axle: " + "; ".join(
        f"{t['short']} {COMPONENTS[c]}: " + (f"calibration {cal['eta'][(k, c)]:.4g}" if (k, c) in cal["eta"]
                                              else f"generator {TIRE_ETA:g}")
        for k, t in enumerate(TYPES) for c in (STEER, DRIVE1, DRIVE2) if not (c == DRIVE2 and t["axles"] == 1)) + ".\n")
    return out


def report_text(args, data, ctx):
    lines, tab, extra, elig, type_of = ctx["lines"], ctx["tab"], ctx["extra"], ctx["elig"], ctx["type_of"]
    F = data["F"]
    out = []
    w = out.append
    w("# Case-study instance: report of the generator\n")
    w(f"Generated by `case_study/scripts/instance/build_instance.py` from `case_study/instance_design.md`. "
      f"H1 = {args.H1}, H2 = {args.H2}, F = {F}, M = {len(LINES)}, L = {len(COMPONENTS)}; "
      f"output `{Path(args.out).name}`.\n")
    w("## 1. Parameters used\n")
    w("Basis: source = read in a dossier; our estimate = our own value or derivation (design, dossiers).\n")
    w("| Parameter | Value | Basis |\n|---|---|---|")
    rows = [
        ("Units", "the file is written in percent of the limit of each cell (tau = 100); the rows below that give tau, "
                  "increments, mu_0, gamma_beta or C_R state them in the original units (section "
                  + ("5" if args.period == "week" else "6") + ")", "our design (user, 12 Dec 2026)"),
        ("Missions (lines, in order)", ", ".join(LINES), "source (`zurich_depot_and_lines.md` s. 8)"),
        ("Buses", ", ".join(f"{t['n']} {t['short']}" for t in TYPES) + (f", +{args.spare_buses} optional spare MAN 18 E"
                                                         if args.spare_buses else ""),
         "source (s. 9)"),
        ("Day types", "day k has type (k - 1) mod 7; day 1 is a Monday; profile entry h of the operating phase is "
                      "day H1 + h" + ("; transitory profiles given (H1 is not a multiple of 7)" if ctx["need_trans"] else ""),
         "our design"),
        ("Demand d_jk, km per bus-day L_jk", "columns `n_j_*` and `km_per_vehicle_*` of `zurich_city_line_features.csv`",
         "source (our timetable estimate)"),
        ("Eligibility", "MAN 18 E every line; HESS and MAN 12 E every line except 31 and 83", "source (s. 9)"),
        ("Empty mass (kg)", "HESS 12,450; MAN 12 E 14,900; MAN 18 E 22,600", "source (`bus_types_vbz.md` s. 4)"),
        ("Mass ratio to the MAN 12 E", ", ".join(fmt(t["mass"] / MAN12_MASS, 4) for t in TYPES), "our computation"),
        ("E_nom (kWh)", "333 / 480 / 640", "source; HESS our estimate"),
        ("Usable energy", f"{USABLE_SHARE} E_nom = " + ", ".join(fmt(USABLE_SHARE * t["e_nom"], 4) for t in TYPES) + " kWh",
         "MAN 12 E source; others our estimate"),
        ("Packs n / rho (battery repair, one pack)", "4 / 6 / 8; rho = 1/n", "our estimate (HESS), source (MAN 12 E), our estimate"),
        ("Chemistry", "HESS LFP; MAN NMC", "MAN source; HESS our assumption (user decision, s. 9)"),
        ("Inverter", "HESS SiC; MAN Si", "our assumption (user decision, s. 9)"),
        ("e_0, k_theta, P_HVAC", f"{E0} kWh/km, {K_THETA} kWh/km per %, {P_HVAC} kW", "source (scoping Table cs_parameters)"),
        ("Passenger mass share w_j", f"{PAX_MASS:.0f} kg x {LOAD_SHARE} x mean weekday peak load / m_b", "our estimate (`line_loads.md`)"),
        ("Mean weekday peak load (persons)", ", ".join(f"{ln}: {LINE_MEAN_PEAK_WD[ln]}" for ln in LINES), "source (`line_loads.md`)"),
        ("k_EFC", "NMC 2.5e-5 (DOD 0.4), 3.6e-5 (0.6), 5.1e-5 (0.8), linear between, constant outside; LFP 4.0e-5",
         "our estimate (`types_battery.md`)"),
        ("c_cal per day", "NMC 2.3e-5; LFP 1.0e-5", "our estimate (`types_battery.md`)"),
        ("Battery tau, gamma_beta, gamma_beta_off", f"{BAT_TAU}, {GAMMA_BETA:.0f}, {GAMMA_BETA:.0f}", "source CB C5 for tau; beta our computation"),
        ("Battery price (EUR/kWh)", f"NMC {args.battery_price_nmc:g}; LFP {args.battery_price_lfp:g}", "our estimate (argument)"),
        ("Battery C_rep, C_R", "price x E_nom; C_R = C_rep / 0.15 per unit of fade", "our derivation"),
        ("Battery replacement allowed", str(bool(args.allow_battery_replacement)).lower(), "argument (to discuss)"),
        ("Battery mu_0", f"{YEARS_IN_SERVICE} years x 365 x mean over eligible lines of the weekday increment, at most {BAT_MU0_MAX}",
         "our estimate"),
        ("Inverter delta_stop", f"Si {DELTA_STOP['Si']:g}; SiC {DELTA_STOP['SiC']:g}", "our computation (`types_inverter.md`)"),
        ("Inverter reference swing, k_thickness", "Si 40 K, 1; SiC 22.6 K, 0.33", "Si our estimate; SiC our estimate"),
        ("Inverter tau", "Si 0.573; SiC 0.395", "our computation"),
        ("Inverter support / mu", "Si 1.725; SiC 1.74; used for the Hoeffding-lemma CGF of the Chernoff row; "
                                  "bound_method chernoff (s: section 6)", "our computation (scoping)"),
        ("Inverter price (EUR)", f"Si {args.inverter_price_si:g}; SiC {args.inverter_price_sic:g}", "our estimate (argument)"),
        ("Inverter mu_0", f"{YEARS_IN_SERVICE} years x 365 x mean weekday increment over eligible lines, at most 0.5 tau", "our estimate"),
        ("Inverter flags", "allow_repair false (rho 1, C_R 0); allow_replacement true", "our estimate"),
        ("Tire wear r (mm/km), f_BEB", f"steer 0.15e-3; drive N 0.16e-3; drive R 0.19e-3; f_BEB {F_BEB}", "source (r); our estimate (f_BEB)"),
        ("Axle-load factors q (steer, drive 1, drive 2)", "; ".join(
            f"{t['short']}: " + ", ".join(fmt(q, 3) for q in axle_q(t)) for t in TYPES), "our estimate"),
        ("Tire tau (mm)", "steer 17.5; drive N 18.4; drive R 17.0", "our estimate"),
        ("Tire eta, rho", "eta 0.09; rho 0.2 (N), 0.15 (R)", "our estimate"),
        ("Tire price P (EUR)", f"{args.tire_price:g}", "our estimate (argument)"),
        ("Tire C_rep per set", "steer 2P; drive N 4P; drive R 2P", "our estimate"),
        ("Tire C_R per mm and set", "steer 0.08P; drive N 0.16P; drive R 0.19P", "our estimate (dossier: 0.192P for drive R)"),
        ("Tire mu_0", "(((i - 1) mod 5) / 5) cap, i from 1, cap = ig_mean_cap(eta, tau, epsilon) of the cell "
                      "(0, 0.2, 0.4, 0.6, 0.8 of the cap); inert cell 0", "our design"),
        ("Inert cell (tires drive 2 of HESS and MAN 12 E)", "tau 1, mu 0, mu_0 0, both flags false, C_rep = C_R = 0, eta 0.09, rho 1",
         "our design"),
        ("epsilon", f"{args.epsilon:g} for every component", "user decision (s. 9)"),
        ("C_M (EUR per depot day)", f"{args.C_M:g}", "our estimate (argument)"),
        ("C_D, objective, encoding, reliability_impl",
         "0; " + args.objective_mode + (f", evaluation_horizon E = H1 + {args.evaluation_years} H2 = {data['evaluation_horizon']} ({args.evaluation_note})"
                                        if args.objective_mode == "evaluation_total" else "") + "; bigm; exact",
         "user, 14 Dec 2026 (evaluation_total, E = H1 + C_max H2); design s. 6"),
    ]
    if ctx["week"]:
        return report_text_week(args, data, ctx, rows)
    for r in rows:
        w("| " + " | ".join(r) + " |")
    w("")

    w("## 2. Mean increment per bus-day on a weekday\n")
    w("Rows: bus type; columns: lines. An asterisk marks a line that the type may not serve (the profile is still "
      "written; the flag `eligible` keeps the bus off the line). Units: percent of the limit tau of the cell, per day "
      "(the file's units).\n")
    first_of = {k: type_of.index(k) for k in range(len(TYPES))}
    for c in range(len(COMPONENTS)):
        w(f"### {COMPONENTS[c]}\n")
        w("| Type | " + " | ".join(LINES) + " |\n|---|" + "---|" * len(LINES))
        for k, t in enumerate(TYPES):
            if c == DRIVE2 and t["axles"] == 1:
                w(f"| {t['short']} (inert cell) | " + " | ".join("0" for _ in LINES) + " |")
                continue
            cells = []
            for j in range(len(LINES)):
                s = fmt(tab[(k, c)][j, 0], 3)
                if not elig[first_of[k], j]:
                    s += "*"
                cells.append(s)
            w(f"| {t['short']} | " + " | ".join(cells) + " |")
        w("")
    w("Battery energy per km and DOD of a bus-day (weekday):\n")
    w("| Type | " + " | ".join(f"{ln}: e (kWh/km), DOD" for ln in LINES) + " |\n|---|" + "---|" * len(LINES))
    for k, t in enumerate(TYPES):
        w(f"| {t['short']} | " + " | ".join(
            f"{extra[(k, j, 0)][0]:.2f}, {extra[(k, j, 0)][1]:.2f}" for j in range(len(LINES))) + " |")
    w("")
    w("Grade factor G_j and stops per km of the lines:\n")
    w("| Line | theta (%) | x_j | G_j Si | G_j SiC | stops/km | v (km/h) |\n|---|---|---|---|---|---|---|")
    for ln in LINES:
        L_ = lines[ln]
        w(f"| {ln} | {L_['theta']:.2f} | {L_['x']:.3f} | {L_['G']['Si']:.2f} | {L_['G']['SiC']:.2f} | {L_['s']:.2f} | {L_['v']:.1f} |")
    w("")
    w("## 3. Eligible buses per line\n")
    w("| Line | Eligible buses | " + " | ".join(t["short"] for t in TYPES) + " |\n|---|---|" + "---|" * len(TYPES))
    for j, ln in enumerate(LINES):
        per = [int(sum(1 for i, k in enumerate(type_of) if k == kk and elig[i, j])) for kk in range(len(TYPES))]
        w(f"| {ln} | {int(elig[:, j].sum())} | " + " | ".join(str(q) for q in per) + " |")
    w("")
    w("## 4. Demand per day type (buses per line)\n")
    w("| Line | Weekday | Saturday | Sunday | km per bus-day (wd / sa / su) |\n|---|---|---|---|---|")
    for ln in LINES:
        L_ = lines[ln]
        w(f"| {ln} | {L_['n'][0]} | {L_['n'][1]} | {L_['n'][2]} | {L_['L'][0]:.1f} / {L_['L'][1]:.1f} / {L_['L'][2]:.1f} |")
    tot = [sum(lines[ln]["n"][d] for ln in LINES) for d in range(3)]
    w(f"| **Total** | {tot[0]} | {tot[1]} | {tot[2]} | |")
    w("")
    w("## 5. Readings of the design and differences with the dossiers (the generator follows the design)\n")
    w(f"- **Fleet size.** F = {F}; the weekday demand is {tot[0]} buses, so F > max_k sum_j d_jk (spec, "
      f"\"Consistency Checks\") holds. Spare buses (`--spare-buses`, MAN 18 E): {args.spare_buses}.")
    w("- **mu_0 mean.** \"The mean over the eligible lines\" is read as the unweighted mean over those lines of the "
      "weekday increment of the bus type.")
    w("- **Inverter epsilon.** The design states epsilon 1e-3 in the battery and tire sections; section 9 of "
      "`zurich_depot_and_lines.md` gives 1e-3 for every component, so the inverter uses it too.")
    w("- **Usable energy of the HESS.** 0.65 x 333 = 216.45 kWh is used; the design's table rounds to 216.")
    w("- **Axle-load factors and mass ratios** are computed from the masses and shares, not from the rounded values "
      "of the design (0.84, 1.37, 0.80, 1.52).")
    w("- **Tire C_R of the drive R set.** The design says 0.19 P (133 EUR at P = 700); `types_tires.md` says "
      "4 x 0.048 P = 0.192 P (134 EUR).")
    w("- **HESS chemistry and inverter.** `bus_types_vbz.md` s. 4.1 estimates NMC and silicon IGBT; the user decision "
      "of s. 9 (LFP, SiC) is used.")
    w("- **delta_stop.** The constants 3.58e-7 (Si) and 1.05e-8 (SiC) of the design are used; the model function gives "
      f"{2 / nf(DT_REF['Si'], K_THICKNESS['Si']):.4g} and {2 / nf(DT_REF['SiC'], K_THICKNESS['SiC']):.4g}.")
    w("- **G_j on lines 31 and 83.** Computed from the line grade as in `assess.py`: Si "
      f"{lines['31']['G']['Si']:.2f} / {lines['83']['G']['Si']:.2f}, SiC {lines['31']['G']['SiC']:.2f} / "
      f"{lines['83']['G']['SiC']:.2f}; `types_inverter.md` gives 1.76 / 1.30 and 3.50 / 1.93.")
    w("")
    return "\n".join(out)


WEEK_DROPPED_ROWS = ("Day types", "Demand d_jk", "c_cal per day", "Battery mu_0", "Inverter mu_0", "C_M (EUR per depot day)",
                     "Inverter support / mu")


def report_text_week(args, data, ctx, rows):
    """Report of the weekly mode: the parameters, the increments of one line in four weeks, the eligible buses."""
    lines, tab, extra, elig, type_of, temps = (ctx[k] for k in ("lines", "tab", "extra", "elig", "type_of", "temps"))
    off_tab = ctx["off_tab"]
    F = data["F"]
    out = []
    w = out.append
    ln_r = REPORT_LINE
    if ln_r not in LINES:
        ln_r = LINES[0]
    j_r = LINES.index(ln_r)
    w("# Case-study instance (weekly design): report of the generator\n")
    w(f"Generated by `case_study/scripts/instance/build_instance.py --period week` from `case_study/instance_design.md` "
      f"(s. 8.1). H1 = {args.H1}, H2 = {WEEKS}, F = {F}, M = {len(LINES)}, L = {len(COMPONENTS)}; "
      f"cycles {args.cycles_long} (battery, inverter), 1 (tires); objective mode {args.objective_mode}"
      + (f", evaluation horizon E = {data['evaluation_horizon']} ({args.evaluation_note})" if args.objective_mode == "evaluation_total" else "")
      + f"; output `{Path(args.out).name}`.\n")
    w("## 1. Parameters used\n")
    w("Basis: source = read in a dossier; our estimate = our own value or derivation (design s. 8.1, dossiers). "
      "The rows that the weekly design replaces come first; the other rows are those of the daily design.\n")
    w("| Parameter | Value | Basis |\n|---|---|---|")
    weekly = [
        ("Period, H1, H2", f"one week; H1 = {args.H1}; H2 = 52. Operating week h is week h of the year; transitory week t "
                           f"is week {WEEKS} - {args.H1} + t of the year before", "user, 11 Dec 2026; our design"),
        ("Cycles C", f"battery {args.cycles_long}, inverter {args.cycles_long}, tires 1 (inert cell 1)", "user, 11 Dec 2026"),
        ("Weekly air temperature T_w", f"column mean_c of `data/zurich_weekly_temperature.csv` (Zurich-Fluntern, 2016-2025); "
                                       f"T_ann = {T_ANN} C; week 52 has 8 days", "source (`weather.md`)"),
        ("km per bus-week K_j", "(5 veh_km_wd + veh_km_sa + veh_km_su) / n_j_wd of the line table", "our design"),
        ("Demand d_jw", f"n_j_wd for every week ({sum(lines[ln]['n'][0] for ln in LINES)} of {F} buses on a mission)", "our design"),
        ("P_HVAC(T)", f"{P_HVAC} kW at T >= {T_HVAC:g} C; {P_HVAC} + {P_HVAC_WINTER_SLOPE} (10 - T) kW below (14.4 kW at -10 C); "
                         f"MAN types at T < {HP_T_DIESEL:g} C: {HP_KWH_PER_KM:.4f} kWh/km (heat pump, diesel heater below 7 C)",
         "our estimate through two values of scoping; MAN rule: B9 (`bus_types_vbz.md`)"),
        ("Battery, mission week", "mu = 7 c_cal + k_EFC(DOD) K_j e_bj(T_w) / E_nom; e_bj(T) = r_b (e_0 + k_theta theta_j)(1 + w_j) "
                                  "+ P_HVAC(T) / v_j; DOD = (K_j / 7) e_bj(T_w) / usable energy; no calendar temperature factor",
         "our estimate (design s. 8.1)"),
        ("c_cal per day", "NMC 2.3e-5; LFP 1.0e-5 (a week: 7 c_cal)", "our estimate (`types_battery.md`)"),
        ("Battery, off-mission week", "mu_off = 7 c_cal f_cal(max(T_w, 10 C)); gamma_beta_off 60", "our estimate"),
        ("f_cal(T)", "linear between 10 / 20 / 25 / 30 / 35 C: LFP " + " / ".join(f"{v:g}" for v in F_CAL["LFP"]) +
         "; NMC " + " / ".join(f"{v:g}" for v in F_CAL["NMC"]) + "; constant beyond the ends", "source (`types_battery.md` s. 2); NMC midpoints our estimate"),
        ("Cycle fade by temperature", "no factor (f = 1)", "our estimate (`types_battery.md`)"),
        ("Inverter, week", "mu = delta_stop G_j s_j K_j F(T_w); F(T) = N_f(dT_ref, 60) / N_f(dT_ref, 60 + T - T_ann)", "our estimate (no source links coolant to air)"),
        ("Inverter support", "Si 1.725 mu; SiC 1.74 mu; used for the Hoeffding-lemma CGF of the Chernoff row; "
                             "bound_method chernoff (s: section 5)", "our computation (scoping); conservative for a week"),
        ("Tires, week", "mu = r_a f_BEB K_j q_b,a; no season", "source r; our estimate (no seasonal source)"),
        ("C_M (EUR per depot week)", f"{args.C_M:g}", "our estimate (argument)"),
        ("Battery mu_0, inverter mu_0",
         f"{YEARS_IN_SERVICE} years x 52 x the mean weekly increment over the eligible lines and the 52 weeks; battery at most "
         f"{BAT_MU0_MAX}, inverter at most 0.5 tau", "our estimate (design s. 8.1)"),
    ]
    for r in weekly + [r for r in rows if not r[0].startswith(WEEK_DROPPED_ROWS)]:
        w("| " + " | ".join(r) + " |")
    w("")

    w(f"## 2. Weekly increments of line {ln_r}\n")
    w("Rows: bus type and component; columns: the four sample weeks of the year (winter, spring, summer, autumn). "
      "Units: percent of the limit tau of the cell, per week (the file's units).\n")
    cols = [wk - 1 for wk in SAMPLE_WEEKS]
    w("| Item | " + " | ".join(f"week {wk}" for wk in SAMPLE_WEEKS) + " |\n|---|" + "---|" * len(SAMPLE_WEEKS))
    w("| Weekly mean air temperature (C) | " + " | ".join(f"{temps[wk - 1]:.2f}" for wk in SAMPLE_WEEKS) + " |")
    w("")
    w(f"| Type | Component | " + " | ".join(f"week {wk}" for wk in SAMPLE_WEEKS) + " |\n|---|---|" + "---|" * len(SAMPLE_WEEKS))
    for k, t in enumerate(TYPES):
        for c in range(len(COMPONENTS)):
            if c == DRIVE2 and t["axles"] == 1:
                continue
            w(f"| {t['short']} | {COMPONENTS[c]} | " + " | ".join(fmt(tab[(k, c)][j_r, wk], 4) for wk in cols) + " |")
            if c == BAT:
                w(f"| {t['short']} | Battery, off-mission week | " + " | ".join(fmt(off_tab[k][wk], 4) for wk in cols) + " |")
                w(f"| {t['short']} | Battery e (kWh/km), DOD | " + " | ".join(
                    f"{extra[(k, j_r, wk)][0]:.2f}, {extra[(k, j_r, wk)][1]:.2f}" for wk in cols) + " |")
    w("")
    L_ = lines[ln_r]
    w(f"Line {ln_r}: K = {L_['K']:.1f} km per bus-week, theta {L_['theta']:.2f} %, v {L_['v']:.1f} km/h, stops/km {L_['s']:.2f}; "
      f"F(T) Si / SiC in the four weeks: " + "; ".join(
          " / ".join(f"{inverter_factor(next(t for t in TYPES if t['inv'] == inv), temps[wk]):.3f}"
                     for inv in ("Si", "SiC") if any(t["inv"] == inv for t in TYPES)) for wk in cols) + ".\n")
    w("Km per bus-week and weekday demand of the lines:\n")
    w("| Line | K_j (km) | n_j_wd | rho_j |\n|---|---|---|---|")
    for ln in LINES:
        w(f"| {ln} | {lines[ln]['K']:.1f} | {lines[ln]['n'][0]} | {lines[ln]['rho']:.4f} |")
    w("")
    w("## 3. Eligible buses per line\n")
    w("| Line | Eligible buses | " + " | ".join(t["short"] for t in TYPES) + " |\n|---|---|" + "---|" * len(TYPES))
    for j, ln in enumerate(LINES):
        per = [int(sum(1 for i, k in enumerate(type_of) if k == kk and elig[i, j])) for kk in range(len(TYPES))]
        w(f"| {ln} | {int(elig[:, j].sum())} | " + " | ".join(str(q) for q in per) + " |")
    w("")
    tot = sum(lines[ln]["n"][0] for ln in LINES)
    w("## 4. Readings of the design\n")
    w(f"- **Fleet size.** F = {F}; the weekly demand is {tot} buses, so F > max_k sum_j d_jk holds.")
    if args.fleet_rule:
        w(f"- **Fleet rule (--lines).** {args.fleet_rule}; spare buses (--spare-buses): {args.spare_buses}.")
    w("- **Mean weekly increment of mu_0.** Read as the unweighted mean over the eligible lines and over the 52 weeks of the year.")
    w("- **F(T).** The factor k_thickness of the SiC module multiplies N_f at both temperatures and cancels in F(T).")
    w("- **Week 52** has 8 days in the weather table; its mean temperature is used for one week.")
    w("- **Inert cell.** As in the daily design: tau 1, mu 0, flags false, one cycle.")
    for d in ctx.get("deviations", []):
        w(f"- **Deviation from the design.** {d}")
    w("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Depot capacity and reliability cap (no Gurobi)
# ---------------------------------------------------------------------------
def _arr(x):
    """Nested list of the input mapping to a float array (None -> nan)."""
    return np.array(x, dtype=float)


def depot_capacity(data):
    """Depot periods that the tire cells need against the free bus-periods (as in depot_need.py).

    A tire cell goes from its reset state to the cap in n = (cap - reset) / inc periods, inc the mean of its
    profile over the eligible lines and the operating periods; it needs periods_per_year / n interventions a year.
    The cells of a bus are synchronised (one depot period serves all): the bus needs the maximum over its cells.
    Returns a dict with the free bus-periods and the arrays per bus.
    """
    F, L, eps = data["F"], data["L"], float(data["epsilon"])
    week = data.get("cycles") is not None
    per_year = WEEKS if week else 365
    demand = int(_arr(data["vehicles_per_mission"]).sum(axis=0).max())
    free = F - demand
    mu, elig = _arr(data["mu"]), np.array(data["eligible"], dtype=bool)
    mu_0, reset = _arr(data["mu_0"]), float(data["replacement_mu"])
    need, first = np.zeros(F), np.full(F, np.inf)
    for i in range(F):
        for l in range(L):
            if data["model"][i][l] != "inverse_gaussian" or not data["allow_replacement"][i][l]:
                continue
            cap = ig_mean_cap(data["eta"][i][l], data["tau"][i][l], eps)
            inc = float(mu[i, l][elig[i]].mean())
            if inc <= 0:
                continue
            need[i] = max(need[i], per_year / ((cap - reset) / inc))
            first[i] = min(first[i], (cap - mu_0[i, l]) / inc)
    return dict(F=F, demand=demand, free=free, per_year=per_year, need=need, first=first, week=week)


def depot_section(data, number):
    """Section "Depot capacity" of the report, as lines of text."""
    d = depot_capacity(data)
    unit = "week" if d["week"] else "day"
    free, py, need, first = d["free"], d["per_year"], d["need"], d["first"]
    out = [f"## {number}. Depot capacity\n"]
    out.append(f"Unit of a period: one {unit}; {py} periods a year. Tire cells only; the tires of a bus are served "
               f"together (the cells of a bus are synchronised).\n")
    out.append(f"- **Free bus-periods.** F = {d['F']}, demand {d['demand']}: {free} free per period, {free * py} per year.")
    out.append(f"- **Depot periods the tires need per year.** Total {need.sum():.1f} for the fleet (per bus "
               f"{need.min():.2f} to {need.max():.2f}); free {free * py}.\n")
    out.append("Buses whose first tire intervention is due within w periods, against the free slots in that time:\n")
    out.append("| w (periods) | Buses due within w | Free slots (free x w) |\n|---|---|---|")
    for w in DEPOT_WINDOWS:
        out.append(f"| {w} | {int((first <= w).sum())} | {free * w} |")
    out.append("")
    return out


def _abs_range(arrays):
    """(min, max) of the absolute nonzero finite entries of the given nested lists (None if there is none)."""
    vals = np.concatenate([np.abs(_arr(a)).ravel() for a in arrays if a is not None])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return (float(vals.min()), float(vals.max())) if vals.size else None


def units_lines(data, ctx):
    """Section "Units and the inverter row": the unit rule, the Chernoff parameters per bus type, the checks.

    Returns (lines of text, ok). ok is False if s' <= kappa/100 or cgf_new > s' 100 - kappa at some cell.
    """
    out = []
    w = out.append
    eps = float(data["epsilon"])
    kappa = math.log(1.0 / eps)
    info = ctx["inv_info"]
    w("**Unit rule.** Every damage is written in percent of the limit of its own cell, so that tau = 100 at every cell "
      "(inert cells too). With c = 100 / tau (tau in the original units of the cell): tau, the mean increments "
      "(mu, mu_trans, mu_off, mu_off_trans), mu_0 and replacement_mu are multiplied by c; gamma_beta and its variants and "
      "C_R (a cost per unit of damage) are divided by c; eta (a squared coefficient of variation), epsilon, rho, C_rep, "
      "C_M, the flags and the cycles are kept. Every cap ratio (cap / tau) and every probability is unchanged.\n")
    w("**Inverter row.** bound_method chernoff at the inverter cells, with a fixed s per bus type. In the original units: "
      "m_w and b_w are the mean increment and the support width of the inverter over the eligible missions and the "
      "operating periods; B_w is the Hoeffding budget of the period (B_w = b_w^2 in the daily mode); "
      "a = mean(B_w) / mean(m_w); kappa = ln(1/epsilon) = "
      f"{kappa:.4f}; mu_star is the smaller root of (2/kappa) (tau - mu)^2 = a mu; s = 2 kappa / (tau - mu_star); "
      "in percent units s' = s tau / 100. The Chernoff row with the Hoeffding-lemma CGF is the tangent of the exact "
      "Hoeffding row at mu_r = tau - 2 kappa / s = mu_star, so the linear row is exact where the exact row binds "
      "along a typical trajectory. In the file: cgf = s' m' + s'^2 B'_w / 8 per mission and period (B' the budget in "
      "percent units), cgf_off = 0 (default of the library: no off-mission increment), s_chernoff = s', cgf_0 = s' mu_0', "
      "cgf_new = s' replacement_mu' = 0.\n")
    if data.get("cycles") is not None:
        w("Weekly mode: the days of a week are independent terms, so the Hoeffding budget of a week is the sum of the "
          "squared daily widths, B_w = rho_j b_w^2 with b_w = f m_w and rho_j = (5 km_wd^2 + km_sa^2 + km_su^2) / "
          "(5 km_wd + km_sa + km_su)^2 per line (the line table of section 2).\n")
    w("| Bus type | inverter | a (orig. units) | mu_star / tau | s (orig. units) | s' (percent units) | "
      "(tau - kappa/s) / tau = cap on the mean at small R, in units of tau | range of the K increments (cgf) |")
    w("|---|---|---|---|---|---|---|---|")
    cgf = _arr(data["cgf"])
    ok_s = ok_new = True
    for k, t in enumerate(TYPES):
        r = info[k]
        i0 = ctx["type_of"].index(k)
        vals = cgf[i0, INV]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        s_p = r["s_pct"]
        w(f"| {t['short']} | {t['inv']} | {r['a']:.4g} | {r['mu_star'] / r['tau']:.4f} | {r['s']:.4g} | {s_p:.4g} | "
          f"{1.0 - kappa / (r['s'] * r['tau']):.4f} | {vals.min():.3g} to {vals.max():.3g} |")
        ok_s = ok_s and s_p > kappa / PCT
        ok_new = ok_new and 0.0 <= s_p * PCT - kappa            # cgf_new = s' replacement_mu' = 0
    w("")
    w(f"Checks: s' > kappa / 100 = {kappa / PCT:.4g} at every type: {'ok' if ok_s else 'FAIL'}; "
      f"cgf_new <= s' 100 - kappa at every type: {'ok' if ok_new else 'FAIL'}; "
      f"s' 100 - kappa (the range of cgf_0 and cgf_new) per type: "
      + ", ".join(f"{t['short']} {info[k]['s_pct'] * PCT - kappa:.4g}" for k, t in enumerate(TYPES)) + ".\n")
    w("Smallest and largest absolute nonzero values in the file:\n")
    w("| Group | min | max |\n|---|---|---|")
    groups = [("increments and cgf profiles (mu, mu_trans, mu_off, mu_off_trans, cgf, cgf_trans)",
               [data.get(key) for key in ("mu", "mu_trans", "mu_off", "mu_off_trans", "cgf", "cgf_trans")]),
              ("tau", [data["tau"]]), ("mu_0", [data["mu_0"]]),
              ("costs (C_rep, C_R, C_M)", [data["C_rep"], data["C_R"], [data["C_M"]]])]
    for name, arrays in groups:
        rng = _abs_range(arrays)
        w(f"| {name} | " + (f"{rng[0]:.4g} | {rng[1]:.4g} |" if rng else "- | - |"))
    w("")
    return out, ok_s and ok_new


def cap_check(data):
    """Cells whose mu_0 exceeds the reliability cap that the generator can compute; buses due in period 1.

    Inverse Gaussian cells: ig_mean_cap(eta, tau, epsilon). Gamma cells: sharp_cap(beta tau, epsilon) / beta,
    beta = gamma_beta of the cell. Other models (rainflow) have no cap here. Returns (lines of text, number above).
    """
    F, L, eps = data["F"], data["L"], float(data["epsilon"])
    counts = {"inverse_gaussian": [0, 0, 0.0], "gamma": [0, 0, 0.0]}      # cells, above, max mu_0 / cap
    for i in range(F):
        for l in range(L):
            m = data["model"][i][l]
            tau, mu_0 = data["tau"][i][l], data["mu_0"][i][l]
            if m == "inverse_gaussian":
                cap = ig_mean_cap(data["eta"][i][l], tau, eps)
            elif m == "gamma":
                beta = data["gamma_beta"][i][l]
                if isinstance(beta, list):                  # calibrated: one rate per mission and period; the smallest cap
                    caps = [sharp_cap(bt * tau, eps) / bt for bt in set(y for y in _flat(beta) if y is not None)]
                    cap = min(caps)
                else:
                    cap = sharp_cap(beta * tau, eps) / beta
            else:
                continue
            c = counts[m]
            c[0] += 1
            c[1] += int(mu_0 > cap)
            c[2] = max(c[2], mu_0 / cap)
    above = counts["inverse_gaussian"][1] + counts["gamma"][1]
    out = [f"reliability cap check: cells with mu_0 above the cap = {above} (must be 0); "
           f"inverse Gaussian: {counts['inverse_gaussian'][0]} cells, {counts['inverse_gaussian'][1]} above, max mu_0/cap "
           f"{counts['inverse_gaussian'][2]:.3f}; Gamma: {counts['gamma'][0]} cells, {counts['gamma'][1]} above, "
           f"max mu_0/cap {counts['gamma'][2]:.3f}"]
    d = depot_capacity(data)
    due = int((d["first"] <= 1).sum())
    out.append(f"buses due in the first period: {due} against {d['free']} free slots "
               f"({'ok' if due <= d['free'] else 'MORE DUE THAN FREE'})")
    return out, above


# ---------------------------------------------------------------------------
# Checks (no Gurobi)
# ---------------------------------------------------------------------------
def run_checks(path):
    """load_config, greedy warm start, structural validator. Returns (lines of text, ok)."""
    try:
        import fleet_management  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    from fleet_management.config import load_config, read_input
    from fleet_management.greedy_warm_start import (_cell_quantities, _profiles, _reference_trajectory,
                                                    build_greedy_warm_start)
    from fleet_management.validation.validator import check_result, recomputed_objective

    out, ok = [], True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = load_config(read_input(path))
    out.append(f"load_config: accepted (F={cfg.F}, M={cfg.M}, L={cfg.L}, H1={cfg.H1}, H2={cfg.H2}, T={cfg.T}); "
               f"{len(caught)} warning(s)")
    for wmsg in caught[:10]:
        out.append(f"  warning: {str(wmsg.message)[:200]}")

    source, rep = build_greedy_warm_start(cfg)
    out.append("greedy warm start: runs; " + ", ".join(f"{k} = {v}" for k, v in rep.as_dict().items()
                                                         if k != "assignment_order"))

    # Minimal result for the structural validator, from the reference trajectory of the greedy schedule.
    F, L, T, H1, H2 = cfg.F, cfg.L, cfg.T, cfg.H1, cfg.H2
    x, m, r = (np.asarray(source[k], dtype=float) for k in ("x", "m", "r"))
    rc = source.get("r_cycles")                       # replacements of the cycles, (F, L, C_max, H2), or None
    profiles = _profiles(cfg)
    c_max = int(np.max(cfg.cycles))
    mu = np.zeros((F, L, T))
    Rr = np.full((F, L, T), np.nan)
    z = np.zeros((F, L, T))
    if rc is not None:
        mu_c = np.full((F, L, c_max, H2), np.nan)
        R_c = np.full((F, L, c_max, H2), np.nan)
        z_c = np.full((F, L, c_max, H2), np.nan)
        r_c = np.array(rc, dtype=float)
        for i in range(F):
            for l in range(L):
                r_c[i, l, cfg.cycles[i, l]:, :] = np.nan
    for i in range(F):
        for l in range(L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            states, _ = _reference_trajectory(cfg, x, m, r, i, l, quantities, rc)
            C = int(cfg.cycles[i, l]) if rc is not None else 1
            start = quantities[0]["start"]
            factor = quantities[0]["factor"]
            # days of the chain: the transitory phase, then the days of cycle 1, ..., cycle C
            ks = list(range(T)) if C == 1 else list(range(H1)) + [H1 + h for _ in range(C) for h in range(H2)]
            prev = np.concatenate([[start], states["mu"][:-1]])
            z_chain = np.where(m[i, l, ks] > 0.5, prev * (1.0 - factor), 0.0) * (cfg.C_R[i, l] > 0)
            mu[i, l] = states["mu"][:T]
            z[i, l] = z_chain[:T]
            if "R" in states:
                Rr[i, l] = states["R"][:T]
            if rc is not None:
                for c in range(C):
                    sl = slice(H1 + c * H2, H1 + (c + 1) * H2)
                    mu_c[i, l, c] = states["mu"][sl]
                    z_c[i, l, c] = z_chain[sl]
                    if "R" in states:
                        R_c[i, l, c] = states["R"][sl]
    result = {"status": "greedy reference trajectory (not an optimisation result)",
              "F": cfg.F, "M": cfg.M, "L": cfg.L, "H1": cfg.H1, "H2": cfg.H2,
              "x": x, "m": m, "r": r, "mu": mu, "R": Rr, "z": z, "u": 0.0, "objective": 0.0}
    if rc is not None:
        result.update({"mu_cycles": mu_c, "R_cycles": R_c, "z_cycles": z_c, "r_cycles": r_c})
    result["objective"] = recomputed_objective(cfg, result)
    report = check_result(cfg, result)
    out.append(f"structural validator on the greedy schedule: passed = {report['passed']}, "
               f"max violation {report['max_violation']:.3g}, objective ({cfg.options['objective_mode']}) {report['recomputed_objective']:.6g}")
    for c in report["checks"]:
        out.append(f"  {c['name']}: {'ok' if c['passed'] else 'FAIL'} (violation {c['violation']:.3g}, tolerance {c['tolerance']:.3g})")
    out.append(f"counts: repairs {int(m.sum())}, replacements {int(r.sum())}, depot days {int(x[:, 0, :].sum())}, "
               f"mission-days {int(x[:, 1:, :].sum())}; "
               "result built from the reference trajectory of the greedy schedule: x, m, r, mu, R, z, u, objective "
               + ("mu_cycles, R_cycles, z_cycles, r_cycles (cycles of the greedy reference trajectory) " if rc is not None else "")
               + "(no v, K, anchors or y; the loop check uses q_T <= q_H1, with q_T of the last cycle)")
    ok = report["passed"]
    return out, ok


# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--period", choices=("day", "week"), default="day",
                   help="period of the model: day (design s. 1-7) or week (design s. 8.1; spec version 1.2)")
    p.add_argument("--H1", type=int, default=None,
                   help="periods of the transitory phase (>= 1); required with --period day; "
                        "with --period week 1 to 52, default 13")
    p.add_argument("--H2", type=int, default=None,
                   help="days of the operating phase (multiple of 7); required with --period day; "
                        "with --period week it is 52")
    p.add_argument("--cycles-long", type=int, default=CYCLES_LONG,
                   help="cycles of the battery and inverter cells with --period week (default 10)")
    p.add_argument("--out", required=True, help="output path (.yaml, .json or .h5)")
    p.add_argument("--allow-battery-replacement", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--C_M", type=float, default=DEFAULTS["C_M"], help="EUR per depot day of one bus")
    p.add_argument("--tire-price", type=float, default=DEFAULTS["tire_price"], help="P, EUR per new tire")
    p.add_argument("--battery-price-nmc", type=float, default=DEFAULTS["battery_price_nmc"], help="EUR per kWh")
    p.add_argument("--battery-price-lfp", type=float, default=DEFAULTS["battery_price_lfp"], help="EUR per kWh")
    p.add_argument("--inverter-price-si", type=float, default=DEFAULTS["inverter_price_si"], help="EUR")
    p.add_argument("--inverter-price-sic", type=float, default=DEFAULTS["inverter_price_sic"], help="EUR")
    p.add_argument("--epsilon", type=float, default=DEFAULTS["epsilon"], help="reliability level of every component")
    p.add_argument("--spare-buses", type=int, default=0,
                   help="optional extra MAN 18 E buses (for experiments; the fleet of 65 buses already exceeds the weekday demand)")
    p.add_argument("--objective-mode", choices=("evaluation_total", "operating_average", "total"),
                   default="evaluation_total", help="objective_mode of the instance (default evaluation_total)")
    p.add_argument("--evaluation-years", type=int, default=None,
                   help="operating cycles of the evaluation horizon E = H1 + n * H2 (evaluation_total only; default: "
                        "infer n = C_max, the largest number of cycles of any cell of the instance)")
    p.add_argument("--lines", default=None,
                   help="comma-separated lines kept as missions (default: all eight). The fleet is the buses that may "
                        "serve them: weekday demand + 4 free buses per week (+ --spare-buses); MAN 18 E only if a "
                        "restricted line (31, 83) is kept")
    p.add_argument("--calibration", default=None, metavar="DIR",
                   help="folder with calibration.csv and eta.csv of step 10 of the simulator (--period week only): "
                        "mu^A, beta^A, b and eta^A replace the generator's increments, battery rate, inverter support "
                        "and tire eta where a row exists; the output path must contain 'confidential'")
    p.add_argument("--aggregation", choices=AGGREGATIONS, default="mean",
                   help="column of the calibration used: mean, quantile or max (default mean)")
    p.add_argument("--no-check", action="store_true", help="skip the checks after writing")
    args = p.parse_args(argv)
    if args.calibration is not None:
        if args.period != "week":
            p.error("--calibration needs --period week")
        for name in ("calibration.csv", "eta.csv"):
            if not (Path(args.calibration) / name).is_file():
                p.error(f"--calibration: {name} not found in {args.calibration}")
    if args.evaluation_years is not None and args.evaluation_years < 1:
        p.error("--evaluation-years must be >= 1")
    if args.H1 is None:
        if args.period == "day":
            p.error("--H1 is required with --period day")
        args.H1 = 13
    if args.H1 < 1:
        p.error("--H1 must be >= 1")
    if args.period == "week":
        if args.H1 > WEEKS:
            p.error("--H1 must be at most 52 with --period week")
        if args.H2 not in (None, WEEKS):
            p.error("--H2 is 52 with --period week")
        if args.cycles_long < 1:
            p.error("--cycles-long must be >= 1")
        args.H2 = WEEKS
    else:
        if args.H2 is None:
            p.error("--H2 is required with --period day")
        if args.H2 < 7 or args.H2 % 7 != 0:
            p.error("--H2 must be a positive multiple of 7")
    if Path(args.out).suffix.lower() not in (".yaml", ".yml", ".json", ".h5", ".hdf5"):
        p.error("--out must end in .yaml, .yml, .json, .h5 or .hdf5")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.fleet_rule = None
    if args.lines is not None:
        try:
            args.fleet_rule = select_lines([c.strip() for c in args.lines.split(",") if c.strip()])
        except ValueError as e:
            print(e)
            return 2
    if args.calibration is not None and "confidential" not in str(Path(args.out).resolve()).lower():
        print("error: a calibrated instance is derived from the Zurich digital twin and must stay in a confidential "
              "folder: the output path must contain the word 'confidential' (nothing was written).")
        return 2
    data, ctx = build(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_input(data, out_path)
    report_path = out_path.with_name(out_path.stem + "_report.md")
    week = args.period == "week"
    n_units = 5 if week else 6
    unit_lines, ok_units = units_lines(data, ctx)
    text = (report_text(args, data, ctx)
            + ("\n".join(calibration_section(args, ctx)) + "\n" if ctx["calib"] is not None else "")
            + f"## {n_units}. Units and the inverter row\n\n" + "\n".join(unit_lines)
            + "\n" + "\n".join(depot_section(data, n_units + 1)) + "\n")
    report_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes) and {report_path}")
    cap_lines, above = cap_check(data)
    for ln in cap_lines:
        print(ln)
    ok = above == 0 and ok_units
    lines = list(cap_lines)
    if not args.no_check:
        try:
            more, ok_checks = run_checks(out_path)
        except Exception as e:                       # report the failure, do not hide it
            more, ok_checks = [f"check failed: {type(e).__name__}: {e}"], False
        for ln in more:
            print(ln)
        lines += more
        ok = ok and ok_checks
    if lines:
        with open(report_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"\n## {n_units + 2}. Checks after writing\n\n" + "\n".join("- " + ln.strip() if not ln.startswith("  ") else "  - " + ln.strip()
                                                                   for ln in lines) + "\n")
    return 0 if (ok or args.no_check) else 1


if __name__ == "__main__":
    sys.exit(main())
