"""Tests of step 7 (rainflow, battery, tires, inverter). Synthetic data only; hand-computed values."""

import math

import numpy as np
import pytest

from simulator import damage as dm
from simulator import rainflow as rf

LW = dm.laws()


# ---------------------------------------------------------------------------
# Rainflow: example of ASTM E1049-85
# ---------------------------------------------------------------------------
def test_astm_example():
    x = [-2, 1, -3, 5, -1, 3, -4, 4, -2]
    c = rf.rainflow(x)
    got = sorted(zip(c["range"], c["low"], c["weight"]))
    # published table: range, mean, count -> (range, lowest value, count)
    want = sorted([(3, -2, 0.5), (4, -3, 0.5), (4, -1, 1.0), (8, -3, 0.5), (9, -4, 0.5), (8, -4, 0.5),
                   (6, -2, 0.5)])
    assert got == [tuple(map(float, w)) for w in want]
    assert c["weight"].sum() == 4.0


def test_turning_points_and_times():
    v, t = rf.turning_points([0, 0, 1, 2, 2, 1, 0, 0, 3], t=[0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert list(v) == [0, 2, 0, 3]
    assert list(t) == [0, 3, 6, 8]
    c = rf.rainflow([0, 5, 0], t=[0, 10, 20])      # two half cycles of range 5
    assert list(c["weight"]) == [0.5, 0.5]
    assert list(c["duration"]) == [20.0, 20.0]


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chem", ["NMC", "LFP"])
def test_battery_one_discharge_a_day(chem):
    e_nom, e_use = 480.0, LW.USABLE_SHARE * 480.0
    dod = 0.5
    soc = np.linspace(1.0, 1.0 - dod, 1000)
    t = np.arange(1000, dtype=float)
    r = dm.battery_fade(soc, t, 1.0, 1.0, e_use, e_nom, chem, LW)
    e_b = dod * e_use                                    # energy discharged in the day (kWh)
    assert r["cyc"] == pytest.approx(LW.k_efc(chem, dod) * e_b / e_nom, rel=1e-12)
    assert r["cal"] == LW.C_CAL[chem]
    assert r["n_cycles"] == 1.0 and r["max_dod"] == pytest.approx(dod)


def test_battery_two_discharges():
    # 1 -> 0.6 -> 0.8 -> 0.4 -> 1 (closing): cycles (0.6,0.8) full, then halves of range 0.6, 0.6 -> wait for count
    soc = np.array([1.0, 0.6, 0.8, 0.4])
    r = dm.battery_fade(soc, np.arange(4.0), 1.0, 0.1, 0.65 * 100.0, 100.0, "LFP", LW)
    k = LW.k_efc("LFP", 0.5)
    # full cycle 0.2 (weight 1); residue 1, 0.6 | 0.6, 0.8->0.4 ... residue points 1, 0.4, 1 after removal
    # remaining: 1 -> 0.4 -> 1: two halves of 0.6
    expect = k * (0.2 * 0.65 + 0.6 * 0.65)
    assert r["cyc"] == pytest.approx(expect, rel=1e-12)


def test_battery_series_includes_the_deadhead_drops():
    # block-day with deadhead runs: soc_start 1.0, start run to 0.9, rows 0.8 and 0.5, end run to 0.45, depot charge to 1.0.
    # Series [1.0, 0.9, 0.8, 0.5, 0.45, 1.0]: two half cycles of range 0.55 (weight 1 in all), by hand
    # cyc = k_efc(0.55) * 0.55 * E_u / E_nom. Without the runs the series [0.8, 0.5, 1.0] gives other ranges.
    e_nom, e_use = 100.0, 65.0
    soc = np.array([0.8, 0.5])
    t = np.array([1000.0, 2000.0])
    r = dm.battery_fade(soc, t, 1.0, 1.5, e_use, e_nom, "LFP", LW, soc0=0.9, soc_end=0.45,
                        dh_start_s=500.0, dh_end_s=1000.0)
    assert r["max_dod"] == pytest.approx(0.55) and r["n_cycles"] == pytest.approx(1.0)
    assert r["cyc"] == pytest.approx(LW.k_efc("LFP", 0.55) * 0.55 * e_use / e_nom, rel=1e-12)
    old = dm.battery_fade(soc, t, 1.0, 1.5, e_use, e_nom, "LFP", LW)
    assert old["max_dod"] == pytest.approx(0.5) and old["cyc"] != pytest.approx(r["cyc"])


# ---------------------------------------------------------------------------
# Tires: axle forces, curvature, scaling
# ---------------------------------------------------------------------------
SH = (0.30, 0.35, 0.35)


def _forces(fx, ptr, v, driven=(1, 2), eta=0.8):
    return dm.axle_forces([fx], [ptr], [v], SH, driven, eta)[0]


def test_axle_forces_traction():
    assert _forces(3000.0, 10.0, 5.0) == pytest.approx([0.0, 1500.0, 1500.0])
    assert _forces(3000.0, 10.0, 5.0, driven=(1,)) == pytest.approx([0.0, 3000.0, 0.0])


def test_axle_forces_recuperated_braking():
    # recuperated force 2000 N: |Ptr| = eta F v = 0.8 * 2000 * 10 = 16 kW; the other 2000 N by load shares
    f = _forces(-4000.0, -16.0, 10.0)
    assert f == pytest.approx([-600.0, -1000.0 - 700.0, -1000.0 - 700.0])


def test_axle_forces_friction_braking():
    f = _forces(-4000.0, 0.0, 10.0)
    assert f == pytest.approx([-1200.0, -1400.0, -1400.0])
    # recuperation above the braking force is cut at the force
    f = _forces(-1000.0, -50.0, 10.0)
    assert f == pytest.approx([0.0, -500.0, -500.0])


def test_curvature_and_curve_wear():
    R, n = 50.0, 200
    s = np.arange(n, dtype=float)                        # one metre per sample at 1 m/s
    x, y = R * np.cos(s / R), R * np.sin(s / R)
    k = dm.curvature(x, y, s, 10.0)
    assert k[20:180] == pytest.approx(1.0 / R, rel=1e-9)
    assert dm.curvature(s, 0 * s, s, 10.0) == pytest.approx(0.0)
    # wear of a bus on the circle at v = 1 m/s: Fx = 0, Fy_a = share m v^2 kappa
    m, g, v = 10000.0, 9.81, 1.0
    raw = dm.tire_wear_raw(np.zeros(n), np.zeros(n), np.full(n, v), np.full(n, m), x, y, SH, (1, 2), 0.8, g,
                           10.0, 1.0, tires=(2, 4, 4))
    nn = len(k[k > 0])
    for a, na in enumerate((2, 4, 4)):
        fy = SH[a] * m * v ** 2 / R
        per_sample = fy ** 2 / (na * SH[a] * m * g) * v
        assert raw[a] == pytest.approx(per_sample * nn, rel=1e-9)


def test_curvature_of_a_jittered_circle_is_near_one_over_r():
    R, n = 20.0, 600
    rng = np.random.default_rng(0)
    th = np.arange(n) * 0.5 / R                          # 0.5 m between samples
    x = R * np.cos(th) + rng.normal(0.0, 0.005, n)       # 5 mm jitter
    y = R * np.sin(th) + rng.normal(0.0, 0.005, n)
    k = dm.curvature(x, y, dm.path_length(x, y), 10.0)
    assert np.median(k[40:560]) == pytest.approx(1.0 / R, rel=0.05)


def test_curvature_is_capped_at_one_over_r_min():
    # a zigzag with 5 cm kinks, driven at 7 m/s: the three-point curvature of the kinks is far above 1 / r_min
    n, r_min, v = 400, 12.0, 7.0
    x = np.arange(n) * 1.0
    y = np.where(np.arange(n) % 2 == 0, 0.0, 0.05)
    s = dm.path_length(x, y)
    assert dm.curvature(x, y, s, 1.5).max() > 1.0 / r_min           # the artefact, uncapped (window of 1.5 m)
    m = np.full(n, 10000.0)
    raw = dm.tire_wear_raw(np.zeros(n), np.zeros(n), np.full(n, v), m, x, y, SH, (1, 2), 0.8, 9.81, 1.5, r_min)
    fy_max = v ** 2 / r_min                                          # Fy_a = share m v^2 kappa, kappa <= 1 / r_min
    for a, na in enumerate((2, 4, 4)):
        bound = n * (SH[a] * 10000.0 * fy_max) ** 2 / (na * SH[a] * 10000.0 * 9.81) * v
        assert raw[a] <= bound * (1 + 1e-9)
    assert raw[1] > 0.0


def test_arc_length_follows_the_positions_not_the_speed():
    n = 101
    x = np.arange(n) * 2.0                                # 2 m per sample: 200 m
    y = np.zeros(n)
    v = np.full(n, 5.0)                                   # the speed integral says 5 m per sample
    s = dm.path_length(x, y)
    assert s[-1] == pytest.approx(200.0)
    assert np.cumsum(v[:-1])[-1] == pytest.approx(500.0) and s[-1] != pytest.approx(500.0)
    # a straight line has no curvature whatever the speed, and the window is measured on the positions
    assert dm.curvature(x, y, s, 10.0) == pytest.approx(0.0)


def test_scale_k():
    raw = [np.array([2.0, 1.0, 0.0]), np.array([4.0, 3.0, 0.0])]
    rate = np.array([0.3, 0.5, 0.2])
    k = dm.scale_k(raw, rate)
    assert k[:2] == pytest.approx([0.1, 0.25])
    assert k[2] == 0.0                                   # axle without wear
    assert np.mean([k * r for r in raw], axis=0)[:2] == pytest.approx(rate[:2])
    # km-weighted: blocks of 1 and 3 km; sum of wear over sum of km equals the rate
    km = [1.0, 3.0]
    k = dm.scale_k(raw, rate, km)
    tot = sum(k * r * w for r, w in zip(raw, km)) / sum(km)
    assert tot[:2] == pytest.approx(rate[:2])
    assert k[0] == pytest.approx(0.3 / ((2.0 * 1 + 4.0 * 3) / 4))


def test_tire_rates_of_instance():
    t = LW.TYPES[1]                                      # MAN 12 E: one driven axle, axle factors 1
    r = dm.tire_rates(t, LW)
    assert r[0] == pytest.approx(LW.TIRE_R["steer"] * LW.F_BEB)
    assert r[1] == pytest.approx(LW.TIRE_R["driveN"] * LW.F_BEB)
    assert r[2] == 0.0


# ---------------------------------------------------------------------------
# Inverter
# ---------------------------------------------------------------------------
MOTOR = dict(p_max_kw=200.0, t_max_nm=1000.0, share=1.0)       # base speed omega_b = 200 rad/s
VP = dict(motors=[MOTOR], gear_ratio=8.0, wheel_radius_m=0.5, eta_gear=0.95, eta_motor=0.9, eta_regen=0.8,
          v_dc=600.0, cos_phi=0.9, f_sw_hz=5000.0, vce0=1.0, rce=0.002,
          vf0=1.2, rf=0.0015, e_sw_j=0.1, e_rr_j=0.05, i_ref=500.0, v_ref=600.0, kv=1.0,
          foster_igbt=[[0.02, 0.1], [0.05, 2.0]], foster_diode=[[0.04, 0.5]], dT_cool=5.0)
VMAX = 600.0 / math.sqrt(2.0)
KT = 1000.0 * 0.9 * math.sqrt(3.0) * VMAX * 0.9 / 200e3         # torque constant of MOTOR, A^-1 N m (2.976)


def test_torque_current_and_modulation_below_base_speed():
    # v = 6.25 m/s: omega = 6.25 * 8 / 0.5 = 100 rad/s. Traction, Fe = 7600 N: T = 7600 * 0.5 / 8 / 0.95 = 500 N m
    fe, sg = dm.electric_force([7600.0], [100.0], [6.25], 0.8)
    assert fe[0] == 7600.0 and sg[0] == 1.0
    T, i, M = dm.motor_current(fe, sg, np.array([6.25]), MOTOR, VP)
    assert T[0] == pytest.approx(500.0)
    # torque term 500 / KT = 168.0 A, power term 500 * 100 / 0.9 / (sqrt3 * Vmax * 0.9) = 84.0 A: the torque one
    assert 500.0 / KT == pytest.approx(168.0, rel=1e-3)
    assert 500.0 * 100.0 / 0.9 / (math.sqrt(3) * VMAX * 0.9) == pytest.approx(84.0, rel=1e-3)
    assert i[0] == pytest.approx(math.sqrt(2) * 168.0, rel=1e-3)
    assert M[0] == pytest.approx(1.155 * 100.0 / 200.0)            # 0.5775


def test_torque_current_and_modulation_above_base_speed():
    # v = 25 m/s: omega = 400 rad/s, power cap T = 200e3 / 400 = 500 N m (the force asks for more)
    fe, sg = dm.electric_force([30000.0], [100.0], [25.0], 0.8)
    T, i, M = dm.motor_current(fe, sg, np.array([25.0]), MOTOR, VP)
    assert T[0] == pytest.approx(500.0)
    # power term 500 * 400 / 0.9 / (sqrt3 * Vmax * 0.9) = 336.0 A, torque term 168.0 A: the power one
    assert i[0] == pytest.approx(math.sqrt(2) * 500.0 * 400.0 / 0.9 / (math.sqrt(3) * VMAX * 0.9))
    assert i[0] == pytest.approx(math.sqrt(2) * 336.0, rel=1e-3)
    assert M[0] == pytest.approx(1.155)                            # M saturates above the base speed


def test_torque_and_power_caps():
    # omega = 100: the peak torque binds (the power allows 2000 N m)
    T = dm.motor_current(np.array([1e6]), np.array([1.0]), np.array([6.25]), MOTOR, VP)[0]
    assert T[0] == pytest.approx(1000.0)
    # omega = 800 (v = 50): the peak power binds, 200e3 / 800 = 250 N m
    T = dm.motor_current(np.array([1e6]), np.array([1.0]), np.array([50.0]), MOTOR, VP)[0]
    assert T[0] == pytest.approx(250.0)
    # standstill: no speed, no current from the power term, torque still capped
    T, i, M = dm.motor_current(np.array([1e6]), np.array([1.0]), np.array([0.0]), MOTOR, VP)
    assert T[0] == pytest.approx(1000.0) and M[0] == 0.0 and np.isfinite(i[0])


def test_braking_uses_the_recuperated_force_and_exponent_plus_one():
    # Ptr = -50 kW, v = 6.25, eta_r = 0.8: recuperated force 50000 / (0.8 * 6.25) = 10000 N
    fe, sg = dm.electric_force([-12000.0, -8000.0, 0.0], [-50.0, -50.0, 0.0], [6.25, 6.25, 6.25], 0.8)
    assert fe.tolist() == pytest.approx([10000.0, 8000.0, 0.0])      # the recuperated part, at most |Fx|; idle: 0
    assert sg.tolist()[:2] == [-1.0, -1.0]
    T = dm.motor_current(fe, sg, np.full(3, 6.25), MOTOR, VP)[0]
    assert T[0] == pytest.approx(10000.0 * 0.5 / 8.0 * 0.95)          # 593.75 N m, eta_g^(+1)
    assert T[1] == pytest.approx(8000.0 * 0.5 / 8.0 * 0.95)
    assert T[2] == 0.0


def test_18e_split_over_two_motors_and_the_larger_damage():
    vp = dict(VP, motors=[dict(p_max_kw=160.0, t_max_nm=1400.0, share=0.40),
                          dict(p_max_kw=240.0, t_max_nm=2100.0, share=0.60)])
    # Fe = 10000 N at v = 2 m/s (omega = 32 rad/s, below both base speeds): T_q = share * 10000 * 0.0625 / 0.95
    cur = dm.phase_currents([10000.0], [50.0], [2.0], vp)
    assert len(cur) == 2
    ta, tb = 0.40 * 10000.0 * 0.0625 / 0.95, 0.60 * 10000.0 * 0.0625 / 0.95      # 263.16, 394.74 N m
    kta = 1400.0 * 0.9 * math.sqrt(3) * VMAX * 0.9 / 160e3
    ktb = 2100.0 * 0.9 * math.sqrt(3) * VMAX * 0.9 / 240e3
    assert cur[0][0][0] == pytest.approx(math.sqrt(2) * ta / kta)
    assert cur[1][0][0] == pytest.approx(math.sqrt(2) * tb / ktb)
    assert cur[0][1][0] == pytest.approx(1.155 * 32.0 / (160e3 / 1400.0))
    cyc = dm.inverter_cycles(np.full(600, 10000.0), np.full(600, 50.0), np.full(600, 2.0), vp, 0.0)
    assert len(cyc) == 2
    d = [dm.inverter_damage([c], vp, 1.0, 20.0, LW) for c in cyc]
    both = dm.inverter_damage(cyc, vp, 1.0, 20.0, LW)
    assert both[0] == pytest.approx(max(d[0][0], d[1][0]))
    # a bus whose second inverter has no cycles: the damage is the first inverter's
    zero = dict(igbt=cyc[0]["igbt"], diode=cyc[0]["diode"])
    empty = {k: {kk: vv[:0] for kk, vv in v.items()} for k, v in zero.items()}
    assert dm.inverter_damage([empty, zero], vp, 1.0, 20.0, LW)[0] == pytest.approx(d[0][0])


def test_chip_losses():
    i, M, c = 150.0, 0.7, 0.9
    pt, pdi = dm.chip_losses(i, VP, M)
    sw = 5000.0 * i / (math.pi * 500.0)
    assert pt == pytest.approx(1.0 * i * (1 / (2 * math.pi) + M * c / 8) + 0.002 * i ** 2 * (1 / 8 + M * c / (3 * math.pi))
                               + sw * 0.1)
    assert pdi == pytest.approx(1.2 * i * (1 / (2 * math.pi) - M * c / 8) + 0.0015 * i ** 2 * (1 / 8 - M * c / (3 * math.pi))
                                + sw * 0.05)
    assert dm.phase_currents([0.0], [0.0], [5.0], VP)[0][0][0] == 0.0


def test_foster_step_against_closed_form():
    n, p0 = 300, 1000.0
    p = np.zeros(n)
    p[10:] = p0                                          # step at t = 10 (theta_9 = 0)
    pairs = [(0.02, 0.1), (0.05, 2.0), (0.03, 30.0)]
    th = dm.foster(p, pairs)
    tt = np.arange(n) - 9.0
    want = np.where(tt > 0, sum(r * p0 * (1 - np.exp(-tt.clip(0) / tau)) for r, tau in pairs), 0.0)
    assert th == pytest.approx(want, abs=1e-9)
    assert th[-1] == pytest.approx(sum(r for r, _ in pairs) * p0, rel=1e-3)


def test_miner_sum_against_nf():
    cyc = dict(range=np.array([40.0, 25.0]), low=np.array([10.0, 12.0]), weight=np.array([1.0, 0.5]),
               duration=np.array([20.0, 8.0]))
    tcool = 20.0 + 5.0
    d = dm.miner(cyc, 0.33, tcool, LW)
    want = 1.0 / LW.nf(40.0, 0.33, 10.0 + 25.0, 10.0) + 0.5 / LW.nf(25.0, 0.33, 12.0 + 25.0, 4.0)
    assert d == pytest.approx(want, rel=1e-12)
    # larger of switch and diode
    cycles = dict(igbt=cyc, diode=dict(range=np.array([40.0]), low=np.array([10.0]), weight=np.array([1.0]),
                                       duration=np.array([20.0])))
    dmax, dtm, both = dm.inverter_damage(cycles, VP, 0.33, 20.0, LW)
    assert dmax == pytest.approx(max(both)) and dmax == pytest.approx(want)
    assert dtm == 40.0


def test_inverter_cycles_of_a_power_step():
    # 600 s of traction (Fe = 3000 N at 10 m/s) then 600 s off, repeated twice: Tj rises and falls twice;
    # dTj_min drops small cycles
    on, off = np.full(600, 1.0), np.zeros(600)
    ptr = np.concatenate([on * 60.0, off] * 2 + [np.full(30, 0.001)])
    fx = np.concatenate([on * 3000.0, off] * 2 + [np.full(30, 0.001)])
    v = np.full(len(ptr), 10.0)
    c = dm.inverter_cycles(fx, ptr, v, VP, 1.0)
    assert len(c) == 1
    c = c[0]
    assert c["igbt"]["range"].max() > 1.0
    assert (c["igbt"]["range"] >= 1.0).all() and (c["diode"]["range"] >= 1.0).all()
    # the coolant temperature shifts `low` only: the damage grows with the air temperature
    d_cold = dm.inverter_damage(c, VP, 1.0, 0.0, LW)[0]
    d_warm = dm.inverter_damage(c, VP, 1.0, 30.0, LW)[0]
    assert d_warm > d_cold > 0


# ---------------------------------------------------------------------------
# Comparison with the instance
# ---------------------------------------------------------------------------
def test_check_table_reproduces_instance_values(tmp_path):
    import pandas as pd
    from simulator import compare
    ln = LW.read_lines()["83"]
    key = LW.type_key(LW.types_for_line("83")[0])
    t = LW.types_for_line("83")[0]
    temps = LW.read_weekly_temperature()
    rows = []
    for w in (3, 15):
        inst = compare.instance_values(t, ln, float(temps[w - 1]), LW)
        for b in ("a", "b", "c"):
            km = 100.0
            rows.append(dict(block=b, type=key, week=w, km=km, dmu_cyc=inst["bat_cyc_per_km"] * km,
                             dmu_cal=inst["bat_cal_per_day"], wear_steer_mm=inst["wear_steer_mm_per_km"] * km,
                             wear_drive1_mm=inst["wear_drive1_mm_per_km"] * km,
                             wear_drive2_mm=inst["wear_drive2_mm_per_km"] * km,
                             inv_D=inst["inv_damage_per_km"] * km, e_kwh_per_km=inst["e_kwh_per_km"],
                             soc_min=0.3, flagged=int(b == "a")))
    tab = compare.check_table(pd.DataFrame(rows), "83", 40.0, LW)
    sub = tab[(tab["week"] == 3) & tab["instance"].notna()]
    assert len(sub) == 7
    assert (abs(sub["median"] - sub["instance"]) <= 1e-12 * abs(sub["instance"])).all()
    assert tab[(tab["week"] == 3) & (tab["quantity"] == "flagged_blocks")]["median"].iloc[0] == 1.0
    compare.write_md(tab, "83", str(tmp_path / "c.md"), (3, 15))
    assert "week 3" in (tmp_path / "c.md").read_text(encoding="utf-8")
