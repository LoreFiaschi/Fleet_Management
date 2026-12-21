"""Step 7: damage of the components (battery, tires, inverter).

The functions are pure (arrays and numbers in, numbers out); `run` reads the block series of step 5,
calls energy.block_energy for each weekly temperature, and writes damage.csv, series/ and the comparison.
"""
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from simulator.rainflow import rainflow

DT = 1.0                                    # time step (s)
AXLES = ("steer", "drive1", "drive2")
TIRES_PER_AXLE = (2, 4, 4)                  # n_a: 2 on the steer axle, 4 on each drive axle (twin tires)


# ---------------------------------------------------------------------------
# The laws of the instance
# ---------------------------------------------------------------------------
def laws():
    """The instance's laws: simulator.laws if it exists, else build_instance.py loaded by its path."""
    try:
        from simulator import laws as mod
        return mod
    except ImportError:
        pass
    path = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance" / "build_instance.py"
    name = "_build_instance_laws"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
def battery_fade(soc, t, soc_start, charge_h, e_usable, e_nom, chem, lw=None, soc0=None, soc_end=None,
                 dh_start_s=0.0, dh_end_s=0.0):
    """Cycle and calendar fade of one block-day.

    soc, t: the SOC series and its times (s). With soc0, soc_end (the SOC after the start deadhead run and after the
    end one) the series is [soc_start, soc0, soc rows, soc_end, soc_start]: the start run takes dh_start_s before
    the first row, the end run dh_end_s after the last, and the depot charge back to soc_start ends charge_h hours
    after the return to the depot. Without them the series is the rows closed by soc_start, charge_h hours after
    the last sample. Returns dict(cyc, cal, n_cycles, max_dod).
    """
    lw = lw or laws()
    soc = np.asarray(soc, dtype=float)
    t = np.asarray(t, dtype=float)
    if soc0 is not None and soc_end is not None:
        soc = np.concatenate(([soc_start, soc0], soc, [soc_end]))
        t = np.concatenate(([t[0] - dh_start_s], [t[0]], t, [t[-1] + dh_end_s]))
        t_close = t[-1] + max(charge_h * 3600.0, DT)
        soc = np.append(soc, soc_start)
        t = np.append(t, t_close)
    else:
        soc = np.append(soc, soc_start)
        t = np.append(t, t[-1] + max(charge_h * 3600.0, DT))
    cyc = rainflow(soc, t)
    cycle = 0.0
    for r, w in zip(cyc["range"], cyc["weight"]):
        cycle += w * lw.k_efc(chem, r) * r * e_usable / e_nom
    return dict(cyc=cycle, cal=lw.C_CAL[chem], n_cycles=float(cyc["weight"].sum()),
                max_dod=float(cyc["range"].max()) if len(cyc["range"]) else 0.0)


# ---------------------------------------------------------------------------
# Tires
# ---------------------------------------------------------------------------
def driven_indices(vp, axles):
    """Indices (0 steer, 1 drive 1, 2 drive 2) of the driven axles of a type."""
    d = vp.get("driven_axles")
    if d is None:
        return [1] if axles == 1 else [1, 2]
    out = []
    for a in d:
        out.append(int(a) if isinstance(a, (int, np.integer)) and int(a) in (1, 2) else (1 if "1" in str(a) else 2))
    return sorted(set(out))


def axle_forces(fx, ptr, v, shares, driven, eta_r):
    """Longitudinal force on each axle (N, signed), array (N, 3).

    fx: longitudinal tire force of the bus; ptr: traction power (kW, negative while recuperating);
    v: speed. Traction goes to the driven axles by load share. Braking: the recuperated part
    min(|ptr| / (eta_r v), |fx|) goes to the driven axles by load share, the rest to all axles by load share.
    """
    fx = np.asarray(fx, dtype=float)
    ptr = np.asarray(ptr, dtype=float)
    v = np.asarray(v, dtype=float)
    s = np.asarray(shares, dtype=float)
    dm = np.zeros(3)
    dm[list(driven)] = s[list(driven)]
    dshare = dm / dm.sum()
    out = np.zeros((len(fx), 3))
    trac = fx >= 0
    out[trac] = fx[trac, None] * dshare[None, :]
    brk = ~trac
    with np.errstate(divide="ignore", invalid="ignore"):
        frec = np.where((ptr < 0) & (v > 1e-3), np.abs(ptr) * 1000.0 / (eta_r * v), 0.0)
    frec = np.minimum(frec, np.abs(fx))
    out[brk] = (-frec[brk, None] * dshare[None, :]
                - (np.abs(fx[brk]) - frec[brk])[:, None] * s[None, :])
    return out


def curvature(x, y, s, window):
    """Curvature (1/m) of the path at each sample, from the points at the arc lengths s -/+ window.

    The curvature is that of the circle through the three points (Menger); 0 where a point coincides.
    s: arc length of the samples (non-decreasing).
    """
    x, y, s = (np.asarray(a, dtype=float) for a in (x, y, s))
    n = len(s)
    i0 = np.clip(np.searchsorted(s, s - window, side="left"), 0, n - 1)
    i1 = np.clip(np.searchsorted(s, s + window, side="left"), 0, n - 1)
    ax, ay = x[i0], y[i0]
    cx, cy = x[i1], y[i1]
    ab = np.hypot(x - ax, y - ay)
    bc = np.hypot(cx - x, cy - y)
    ac = np.hypot(cx - ax, cy - ay)
    cross = np.abs((x - ax) * (cy - y) - (y - ay) * (cx - x))
    den = ab * bc * ac
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(den > 1e-9, 2.0 * cross / den, 0.0)
    return k


def path_length(x, y):
    """Arc length (m) of the samples: s_0 = 0, s_t = s_(t-1) + the distance between the positions t-1 and t."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))


def tire_wear_raw(fx, ptr, v, m, x, y, shares, driven, eta_r, g, window, r_min, tires=TIRES_PER_AXLE):
    """Unscaled wear (sum over the series of the slip energy per distance of one tire) of each axle, (3,).

    wear_a = sum_t (Fx_a^2 + Fy_a^2) / (n_a Fz_a) v dt, Fz_a = share_a m g, Fy_a = share_a m v^2 kappa.
    kappa is the curvature of the path with the arc length of the positions (`path_length`) and the window `window`,
    at most 1 / r_min (r_min: the type's min_turn_radius_m).
    """
    v = np.asarray(v, dtype=float)
    m = np.asarray(m, dtype=float)
    s = path_length(x, y)
    kap = np.minimum(curvature(x, y, s, window), 1.0 / r_min)
    fxa = axle_forces(fx, ptr, v, shares, driven, eta_r)
    fy = m * v ** 2 * kap
    out = np.zeros(3)
    for a in range(3):
        if shares[a] <= 0:
            continue
        fz = shares[a] * m * g
        fya = shares[a] * fy
        out[a] = float(np.sum((fxa[:, a] ** 2 + fya ** 2) / (tires[a] * fz) * v * DT))
    return out


def scale_k(raw_per_km, rate, km=None):
    """k_a so that the wear per km over the blocks (sum of the wear over the sum of the km, km-weighted)
    equals the instance's rate (per axle). raw_per_km: one row per block; km: the km of each block."""
    raw = np.asarray(raw_per_km, dtype=float)
    w = np.ones(len(raw)) if km is None else np.asarray(km, dtype=float)
    mean = (raw * w[:, None]).sum(axis=0) / w.sum()
    rate = np.asarray(rate, dtype=float)
    return np.where(mean > 0, rate / np.where(mean > 0, mean, 1.0), 0.0)


def tire_rates(t, lw=None):
    """The instance's wear rate (mm/km, per tire) of the axles (steer, drive 1, drive 2) of a type."""
    lw = lw or laws()
    q = lw.axle_q(t)
    return np.array([lw.TIRE_R[lw.tire_kind(t, lw.STEER + a)] * lw.F_BEB * q[a] for a in range(3)])


# ---------------------------------------------------------------------------
# Inverter
# ---------------------------------------------------------------------------
def electric_force(fx, ptr_kw, v, eta_r):
    """F^e (N, >= 0) and the sign (+1 traction, -1 braking): the traction force |Fx| while Ptr > 0, the recuperated
    braking force min(|Ptr| / (eta_r v), |Fx|) while Ptr < 0, 0 otherwise."""
    fx = np.asarray(fx, dtype=float)
    ptr = np.asarray(ptr_kw, dtype=float)
    v = np.asarray(v, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frec = np.where((ptr < 0) & (v > 1e-3), np.abs(ptr) * 1000.0 / (eta_r * v), 0.0)
    fe = np.where(ptr > 0, np.abs(fx), np.minimum(frec, np.abs(fx)))
    return fe, np.where(ptr > 0, 1.0, -1.0)


def motor_current(fe, sign, v, motor, vp):
    """Torque (N m), phase-current amplitude (A) and modulation index of one motor's inverter, arrays like fe.

    motor: dict p_max_kw, t_max_nm, share. T = min(share Fe r / G eta_g^(-sign), T_max, P_max / omega), omega = v G / r;
    k_T = T_max eta_m sqrt3 V_max cos(phi) / P_max, V_max = V_dc / sqrt2;
    I = sqrt2 max(T / k_T, T omega / eta_m / (sqrt3 V_max cos(phi))); M = 1.155 min(1, omega / omega_b), omega_b = P_max / T_max.
    """
    G, r, eg, em, cp = vp["gear_ratio"], vp["wheel_radius_m"], vp["eta_gear"], vp["eta_motor"], vp["cos_phi"]
    pmax, tmax = motor["p_max_kw"] * 1000.0, motor["t_max_nm"]
    vmax = vp["v_dc"] / math.sqrt(2.0)
    om = np.asarray(v, dtype=float) * G / r
    t_raw = motor["share"] * np.asarray(fe, dtype=float) * r / G * eg ** (-np.asarray(sign, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_pw = np.where(om > 0, pmax / om, np.inf)
    T = np.minimum(np.minimum(t_raw, tmax), t_pw)
    kt = tmax * em * math.sqrt(3.0) * vmax * cp / pmax
    i = math.sqrt(2.0) * np.maximum(T / kt, T * om / em / (math.sqrt(3.0) * vmax * cp))
    M = 1.155 * np.minimum(1.0, om / (pmax / tmax))
    return T, i, M


def phase_currents(fx, ptr_kw, v, vp):
    """[(i_hat, M)] of the inverters of a type, one per motor of vp["motors"]."""
    fe, sg = electric_force(fx, ptr_kw, v, vp["eta_regen"])
    return [motor_current(fe, sg, v, mo, vp)[1:] for mo in vp["motors"]]


def chip_losses(i_hat, vp, M):
    """Averaged losses (W) of one switch and one diode for the phase-current amplitude i_hat and modulation index M."""
    cp = vp["cos_phi"]
    sw = vp["f_sw_hz"] * i_hat / (math.pi * vp["i_ref"]) * (vp["v_dc"] / vp["v_ref"]) ** vp["kv"]
    pt = (vp["vce0"] * i_hat * (1 / (2 * math.pi) + M * cp / 8.0)
          + vp["rce"] * i_hat ** 2 * (1 / 8.0 + M * cp / (3 * math.pi)) + sw * vp["e_sw_j"])
    pd_ = (vp["vf0"] * i_hat * (1 / (2 * math.pi) - M * cp / 8.0)
           + vp["rf"] * i_hat ** 2 * (1 / 8.0 - M * cp / (3 * math.pi)) + sw * vp["e_rr_j"])
    return pt, pd_


def foster(p, pairs, dt=DT):
    """Sum of the Foster states: theta_i[t] = theta_i[t-1] e^(-dt/tau) + R P[t] (1 - e^(-dt/tau)), theta_i[0] = 0.

    Returns the temperature rise above the coolant (K), an array with the length of p.
    """
    p = np.asarray(p, dtype=float)
    tot = np.zeros(len(p))
    for r, tau in pairs:
        a = math.exp(-dt / tau)
        th = np.zeros(len(p))
        if len(p) > 1:
            th[1:] = lfilter([r * (1 - a)], [1.0, -a], p[1:])
        tot += th
    return tot


def inverter_cycles(fx, ptr_kw, v, vp, dtj_min):
    """Rainflow cycles of the rise of the junction temperature above the coolant, for switch and diode, of each
    inverter (one per motor).

    Returns a list, one {"igbt": cycles, "diode": cycles} per motor (dicts of rainflow, with the cycles of range
    >= dtj_min only). The coolant temperature only shifts `low`, so one count serves every weekly temperature.
    """
    out = []
    for i_hat, M in phase_currents(fx, ptr_kw, v, vp):
        pt, pdi = chip_losses(i_hat, vp, M)
        res = {}
        for name, p, key in (("igbt", pt, "foster_igbt"), ("diode", pdi, "foster_diode")):
            th = foster(p, vp[key])
            cyc = rainflow(th, np.arange(len(th)) * DT)
            k = cyc["range"] >= dtj_min
            res[name] = {kk: vv[k] for kk, vv in cyc.items()}
        out.append(res)
    return out


def miner(cyc, kth, tcool, lw=None):
    """Miner sum of the cycles, with the coolant temperature tcool (C), N_f the instance's nf."""
    lw = lw or laws()
    d = 0.0
    for r, lo, w, dur in zip(cyc["range"], cyc["low"], cyc["weight"], cyc["duration"]):
        d += w / lw.nf(float(r), kth, float(lo) + tcool, float(dur) / 2.0)
    return d


def inverter_damage(cycles, vp, kth, temp, lw=None):
    """Damage of the bus (the larger of switch and diode, the larger over its inverters), the largest swing, and
    [switch, diode] of the worst inverter, at the air temperature temp. cycles: a list per inverter (or one dict)."""
    if isinstance(cycles, dict):
        cycles = [cycles]
    tcool = temp + vp["dT_cool"]
    best = None
    dtm = 0.0
    for cy in cycles:
        d = [miner(cy[k], kth, tcool, lw) for k in ("igbt", "diode")]
        dtm = max([dtm] + [(float(c["range"].max()) if len(c["range"]) else 0.0) for c in cy.values()])
        if best is None or max(d) > max(best):
            best = d
    return max(best), dtm, best


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def _flagged(flags):
    if flags is None:
        return False
    if isinstance(flags, (list, tuple, set, dict)):
        return len(flags) > 0
    if isinstance(flags, (str, bytes)):
        return len(flags.strip()) > 0
    return bool(flags)


def block_masses(series, t, cfg):
    return t["mass"] + cfg["pax_mass_kg"] * series["n"].to_numpy(dtype=float)


def tire_scale_rows(pre, types, k_a):
    """Rows (type, axle, k, R, L) of tire_scale.csv, for step 10: the constant k_a used, R = sum over the blocks of all
    seeds (those of k_a) of the raw wear per km times the km, L = sum of their km. An axle that the type lacks is skipped."""
    rows = []
    for key, t in types.items():
        sel = [p for (b, tk, sd), p in pre.items() if tk == key]
        if not sel:
            continue
        km = np.array([p["km"] for p in sel])
        raw = np.array([p["raw_per_km"] for p in sel])
        for a, name in enumerate(AXLES):
            if a == 2 and t["axles"] == 1:
                continue
            rows.append(dict(type=key, axle=name, k=float(k_a[key][a]), R=float((raw[:, a] * km).sum()),
                             L=float(km.sum())))
    return rows


def write_tire_scale(path, pre, types, k_a):
    pd.DataFrame(tire_scale_rows(pre, types, k_a), columns=["type", "axle", "k", "R", "L"]).to_csv(
        path, index=False)


def run(cfg, line, out):
    """Step 7 for the line `line`; the line folder is <out>/line<line>. Writes damage.csv, tire_scale.csv, series/, check57.*.

    Runs over the blocks, the types and the seeds of blocks_km.csv (a file without the column seed is seed 1). The
    tire scale k_a of a type is computed once, over all its blocks and seeds. series/ holds the samples of the first
    block of the first seed only."""
    from simulator import config, energy, compare
    lw = laws()
    line = str(line)
    ldir = cfg.get("line_dir") or os.path.join(out, "line" + line)
    rd = (lambda name: config.in_path(cfg, name)) if cfg.get("line_dir") else (lambda name: os.path.join(ldir, name))
    bk = pd.read_csv(rd("blocks_km.csv"), dtype={"block": str, "type": str})
    if "seed" not in bk:
        bk["seed"] = 1
    seed0 = int(bk["seed"].min()) if len(bk) else 1
    temps = lw.read_weekly_temperature()
    types = {lw.type_key(t): t for t in lw.types_for_line(line)}
    os.makedirs(os.path.join(ldir, "series"), exist_ok=True)

    # pass 1: what does not depend on the temperature (tires, inverter cycles)
    pre = {}
    for r in bk.itertuples(index=False):
        if r.type not in types:
            continue
        t, vp = types[r.type], cfg["vehicles"][r.type]
        ser = pd.read_csv(rd(os.path.join("blockseries", "%s_%s_s%d.csv.gz" % (r.block, r.type, r.seed))))
        m = block_masses(ser, t, cfg)
        driven = driven_indices(vp, t["axles"])
        raw = tire_wear_raw(ser["Fx"].to_numpy(), ser["Ptr"].to_numpy(), ser["v"].to_numpy(), m,
                            ser["x"].to_numpy(), ser["y"].to_numpy(), t["shares"], driven, vp["eta_regen"],
                            cfg["g"], cfg["curvature_window_m"],
                            float(config.need(vp, "min_turn_radius_m", "vehicles.%s of sim.yaml" % r.type)),
                            TIRES_PER_AXLE)
        trip_km = float(ser["v"].sum() * DT / 1000.0)
        pre[(r.block, r.type, int(r.seed))] = dict(      # the series is read again in pass 2 (memory)
            km=float(r.trip_km + r.deadhead_km), trip_km=trip_km,
            raw_per_km=raw / trip_km if trip_km > 0 else np.zeros(3),
            cycles=inverter_cycles(ser["Fx"].to_numpy(), ser["Ptr"].to_numpy(), ser["v"].to_numpy(), vp,
                                   cfg["dTj_min"]))
    # the scale k_a of each axle: the mean per-km wear over the blocks and seeds equals the instance's rate
    k_a = {}
    for key, t in types.items():
        sel = [p for (b, tk, sd), p in pre.items() if tk == key]
        k_a[key] = scale_k([p["raw_per_km"] for p in sel], tire_rates(t, lw), [p["km"] for p in sel])
    write_tire_scale(os.path.join(ldir, "tire_scale.csv"), pre, types, k_a)

    # pass 2: the weeks
    rows = []
    first = {}
    for (block, key, seed), p in pre.items():
        if seed == seed0:
            first.setdefault(key, block)
    for (block, key, seed), p in pre.items():
        t, vp = types[key], cfg["vehicles"][key]
        ser = pd.read_csv(rd(os.path.join("blockseries", "%s_%s_s%d.csv.gz" % (block, key, seed))))
        wear = k_a[key] * p["raw_per_km"] * p["km"]
        e_use = lw.USABLE_SHARE * t["e_nom"]
        kth = lw.K_THICKNESS[t["inv"]]
        for w, temp in enumerate(temps, start=1):
            e = energy.block_energy(ser, vp, float(temp), cfg, t)
            v_dh = float(cfg["deadhead_speed_kmh"])
            bat = battery_fade(e["soc"], ser["t"].to_numpy(), cfg["soc_start"], e["charge_h"], e_use,
                               t["e_nom"], t["chem"], lw, soc0=e["soc0"], soc_end=e["soc_end"],
                               dh_start_s=3600.0 * e["d_start_km"] / v_dh, dh_end_s=3600.0 * e["d_end_km"] / v_dh)
            dmg, dtm, _ = inverter_damage(p["cycles"], vp, kth, float(temp), lw)
            rows.append(dict(block=block, type=key, seed=seed, week=w, km=p["km"], dmu_cyc=bat["cyc"], dmu_cal=bat["cal"],
                             n_cycles=bat["n_cycles"], max_dod=bat["max_dod"],
                             wear_steer_mm=wear[0], wear_drive1_mm=wear[1], wear_drive2_mm=wear[2],
                             inv_D=dmg, inv_dTmax=dtm, e_kwh_per_km=e["e_kwh_per_km"],
                             max_load=float(ser["n"].max()),
                             depot_returns=energy.count_depot_returns(ser["depot"]) if "depot" in ser else 0,
                             s_above_cap=float(ser["above_cap"].sum() * DT) if "above_cap" in ser else 0.0,
                             soc_min=e["soc_min"], flagged=int(_flagged(e["flags"]))))
            if seed == seed0 and block == first[key] and w in lw.SAMPLE_WEEKS:
                _write_series(ldir, block, key, w, ser, e, p, vp, kth, float(temp), t, cfg, lw)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ldir, "damage.csv"), index=False)
    compare.run(cfg, line, out, df)
    return df


def _write_series(ldir, block, key, week, ser, e, p, vp, kth, temp, t, cfg, lw):
    tcool = temp + vp["dT_cool"]
    best, tj_best = -1.0, None
    for cy, (i_hat, M) in zip(p["cycles"], phase_currents(ser["Fx"].to_numpy(), ser["Ptr"].to_numpy(),
                                                           ser["v"].to_numpy(), vp)):
        pt, pdi = chip_losses(i_hat, vp, M)
        d = [miner(cy[k], kth, tcool, lw) for k in ("igbt", "diode")]
        if max(d) > best:                      # the series is that of the worst inverter, switch or diode
            best = max(d)
            tj_best = tcool + foster(pt if d[0] >= d[1] else pdi, vp["foster_igbt" if d[0] >= d[1] else "foster_diode"])
    df = pd.DataFrame(dict(t=ser["t"], v=ser["v"], a=ser["a"], theta=ser["theta"], n=ser["n"], Pw=ser["Pw"],
                           Pb=np.asarray(e["pb"]), SOC=np.asarray(e["soc"]), Tj=tj_best))
    df.to_csv(os.path.join(ldir, "series", "%s_%s_w%d.csv.gz" % (block, key, week)), index=False)
