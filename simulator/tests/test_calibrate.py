"""Tests of step 10 (degradation calibration) and of tire_scale.csv of step 7. Synthetic damage tables only: two lines,
two types (the MAN 18 E with two drive axles, the MAN 12 E with one), a few blocks, two seeds, three weeks."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import __main__ as cli  # noqa: E402
from simulator import calibrate as cal, damage, energy  # noqa: E402
from simulator.tests.test_seeds import two_seed_line  # noqa: E402
from simulator.tests.test_steps_5_7 import CFG  # noqa: E402

LW = damage.laws()
T18, T12 = LW.TYPES[2], LW.TYPES[1]
K18, K12 = LW.type_key(T18), LW.type_key(T12)
TYPES = {K18: T18, K12: T12}
WEAR = ("wear_steer_mm", "wear_drive1_mm", "wear_drive2_mm")


N2 = {"83": 2, "89": 2}                  # two weekday buses and two blocks per line in the tables below: k = 1


def damage_table(rng, types=(K18, K12), weeks=(1, 2, 3), scale=1.0):
    """Rows of two blocks and two seeds per type and week, with random positive values."""
    rows = []
    for key in types:
        for w in weeks:
            for b in ("a", "b"):
                for sd in (1, 2):
                    r = rng.uniform(0.5, 1.5, 6) * scale
                    rows.append(dict(block=b, type=key, seed=sd, week=w, km=100.0, dmu_cyc=1e-3 * r[0],
                                     dmu_cal=2.3e-5, wear_steer_mm=r[1], wear_drive1_mm=r[2],
                                     wear_drive2_mm=r[3] if key == K18 else 0.0, inv_D=1e-5 * r[4], flagged=0))
    return pd.DataFrame(rows)


def unit_scale(types=(K18, K12), k=1.0, L=1.0):
    """tire_scale.csv of a line whose k_a gives a factor of 1 (R = r L / k)."""
    rows = []
    for key in types:
        for a, r in enumerate(damage.tire_rates(TYPES[key], LW)):
            if a == 2 and TYPES[key]["axles"] == 1:
                continue
            rows.append(dict(type=key, axle=damage.AXLES[a], k=k, R=r * L / k, L=L))
    return pd.DataFrame(rows)


def cell(tab, key, line, week, comp):
    sub = tab[(tab["type"] == key) & (tab["line"] == line) & (tab["week"] == week) & (tab["component"] == comp)]
    assert len(sub) == 1
    return sub.iloc[0]


def one_cell_table(flagged=(0, 0, 0, 0)):
    return pd.DataFrame(dict(block=["a", "a", "b", "b"], type=K18, seed=[1, 2, 1, 2], week=1, km=100.0,
                             dmu_cyc=[1e-3, 2e-3, 3e-3, 4e-3], dmu_cal=1e-4, wear_steer_mm=[1.0, 2.0, 3.0, 4.0],
                             wear_drive1_mm=[2.0, 2.0, 2.0, 2.0], wear_drive2_mm=0.0, inv_D=[1e-6, 2e-6, 3e-6, 5e-6],
                             flagged=list(flagged)))


# ---------------------------------------------------------------------------
# Statistics, means, rates
# ---------------------------------------------------------------------------
def test_statistics_and_means_by_hand():
    res = cal.calibrate({"83": one_cell_table()}, {"83": unit_scale((K18,))}, LW, buses=N2)
    bat = cell(res["calibration"], K18, "83", 1, "battery")
    # values 1.1, 2.1, 3.1, 4.1 (1e-3): mean 2.6, deviations 1.5, 0.5: s2 = 5 / 3, quantile 0.9 at position 2.7
    assert bat["n"] == 4
    assert bat["m"] == pytest.approx(2.6e-3) and bat["s2"] == pytest.approx(5e-6 / 3)
    assert bat["q"] == pytest.approx(3.1e-3 + 0.7e-3) and bat["dmax"] == pytest.approx(4.1e-3)
    assert bat["dmin"] == pytest.approx(1.1e-3)
    assert bat["mu_mean"] == pytest.approx(7 * 2.6e-3) and bat["mu_quantile"] == pytest.approx(7 * 3.8e-3)
    assert bat["mu_max"] == pytest.approx(7 * 4.1e-3) and bat["V"] == pytest.approx(7 * 5e-6 / 3)
    # the same statistics with the quantile level 0.5: the median
    res5 = cal.calibrate({"83": one_cell_table()}, {"83": unit_scale((K18,))}, LW, quantile=0.5, buses=N2)
    assert cell(res5["calibration"], K18, "83", 1, "battery")["q"] == pytest.approx(2.6e-3)


def test_k_parts_two_and_a_half_by_hand():
    # one_cell_table has the blocks a, b (4 rows). Three more blocks of the type, flagged, count in P = 5 but not
    # in the sample. n_j = 2: k = 2.5, f = 0.5. One part (battery use = cyc, 1e-3 * 1, 2, 3, 4): m = 2.5e-3,
    # s2 = 5e-6 / 3, q = 3.7e-3, dmax = 4e-3, dmin = 1e-3; cal = 1e-4.
    df = one_cell_table()
    extra = df.iloc[[0, 0, 0]].copy()
    extra["block"] = ["c", "d", "e"]
    extra["flagged"] = 1
    df = pd.concat([df, extra], ignore_index=True)
    res = cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses={"83": 2})
    tab = res["calibration"]
    bat = cell(tab, K18, "83", 1, "battery")
    assert bat["k_parts"] == 2.5 and bat["n"] == 4
    assert bat["m"] == pytest.approx(1e-4 + 2.5 * 2.5e-3)                            # 6.35e-3
    assert bat["s2"] == pytest.approx(2.5 * 5e-6 / 3 + 0.25 * 2.5e-3 ** 2)           # 5.729167e-6
    assert bat["q"] == pytest.approx(1e-4 + 2.5 * 3.7e-3) and bat["dmax"] == pytest.approx(1e-4 + 2.5 * 4e-3)
    assert bat["dmin"] == pytest.approx(1e-4 + 2.5 * 1e-3)
    assert bat["mu_mean"] == pytest.approx(7 * 6.35e-3) and bat["V"] == pytest.approx(7 * bat["s2"])
    assert bat["mu_max"] == pytest.approx(7 * 1.01e-2)
    inv = cell(tab, K18, "83", 1, "inverter")                    # inverter D: 1, 2, 3, 5 (1e-6): no calendar term
    assert inv["m"] == pytest.approx(2.5 * 2.75e-6) and inv["b"] == pytest.approx(7 * 2.5 * 4e-6)
    steer = cell(tab, K18, "83", 1, "tire_steer")                # wear 1, 2, 3, 4: m = 2.5, s2 = 5 / 3
    assert steer["m"] == pytest.approx(6.25) and steer["s2"] == pytest.approx(2.5 * 5 / 3 + 0.25 * 6.25)
    assert (tab["k_parts"] == 2.5).all()
    # k = 1 (P = 5, n_j = 5) reproduces the sample statistics exactly
    one = cell(cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses={"83": 5})["calibration"],
               K18, "83", 1, "battery")
    assert one["m"] == pytest.approx(1e-4 + 2.5e-3) and one["s2"] == pytest.approx(5e-6 / 3)
    assert one["q"] == pytest.approx(1e-4 + 3.7e-3) and one["k_parts"] == 1.0
    # k = 0.4 < 1: f = 0.4, s2 = k s2 + f (1 - f) m^2
    small = cell(cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses={"83": 12})["calibration"],
                 K18, "83", 1, "battery")
    k = 5 / 12
    assert small["m"] == pytest.approx(1e-4 + k * 2.5e-3)
    assert small["s2"] == pytest.approx(k * 5e-6 / 3 + k * (1 - k) * 2.5e-3 ** 2)


def test_battery_rate_inverter_support_and_eta_by_their_formulas():
    res = cal.calibrate({"83": one_cell_table()}, {"83": unit_scale((K18,))}, LW, buses=N2)
    tab = res["calibration"]
    bat = cell(tab, K18, "83", 1, "battery")
    for a in ("mean", "quantile", "max"):
        v, mu = bat["V"], bat["mu_" + a]
        assert bat["beta_" + a] == pytest.approx(1.0 / (1.0 / LW.GAMMA_BETA + v / mu), rel=1e-12)
    inv = cell(tab, K18, "83", 1, "inverter")
    assert inv["b"] == pytest.approx(7 * (5e-6 - 1e-6)) and math.isnan(inv["beta_mean"])
    assert math.isnan(bat["b"])
    steer = cell(tab, K18, "83", 1, "tire_steer")
    assert steer["mu_mean"] == pytest.approx(7 * 2.5) and steer["V"] == pytest.approx(7 * 5.0 / 3)
    eta = res["eta"].set_index(["type", "axle"])
    tau = LW.TIRE_TAU["steer"]
    for a, mu in (("mean", 7 * 2.5), ("max", 7 * 4.0)):
        assert eta.loc[(K18, "steer"), "eta_" + a] == pytest.approx(LW.TIRE_ETA + 7 * 5.0 / 3 / (mu * tau))
    # drive 1: all four values equal, variance 0, so eta is eta_u
    assert eta.loc[(K18, "drive1"), "eta_mean"] == pytest.approx(LW.TIRE_ETA)


def test_eta_is_the_maximum_over_lines_and_weeks():
    rng = np.random.default_rng(3)
    dams = {"83": damage_table(rng, (K18,)), "89": damage_table(rng, (K18, K12), scale=2.0)}
    scales = {"83": unit_scale((K18,)), "89": unit_scale()}
    res = cal.calibrate(dams, scales, LW, quantile=0.8, buses=N2)
    tab, eta = res["calibration"], res["eta"].set_index(["type", "axle"])
    for key in (K18, K12):
        for axle, col in zip(damage.AXLES, WEAR):
            if axle == "drive2" and key == K12:
                continue
            best = {a: 0.0 for a in ("mean", "quantile", "max")}
            for line, df in dams.items():
                for w in (1, 2, 3):
                    x = df[(df["type"] == key) & (df["week"] == w)][col].to_numpy()
                    if len(x) == 0:
                        continue
                    mu = {"mean": 7 * x.mean(), "quantile": 7 * np.quantile(x, 0.8), "max": 7 * x.max()}
                    for a in best:
                        best[a] = max(best[a], 7 * x.var(ddof=1) / (mu[a] * LW.TIRE_TAU[LW.tire_kind(TYPES[key], LW.STEER + damage.AXLES.index(axle))]))
            for a in best:
                assert eta.loc[(key, axle), "eta_" + a] == pytest.approx(LW.TIRE_ETA + best[a], rel=1e-9)


def test_zero_mean_keeps_the_generator_values():
    df = one_cell_table()
    df[["dmu_cyc", "dmu_cal", "wear_steer_mm", "wear_drive1_mm"]] = 0.0
    res = cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses=N2)
    bat = cell(res["calibration"], K18, "83", 1, "battery")
    assert bat["beta_mean"] == bat["beta_quantile"] == bat["beta_max"] == LW.GAMMA_BETA
    eta = res["eta"].set_index(["type", "axle"])
    assert eta.loc[(K18, "steer"), "eta_mean"] == LW.TIRE_ETA            # no week with mu > 0: no contribution


# ---------------------------------------------------------------------------
# Rows left out, skipped axle
# ---------------------------------------------------------------------------
def test_flagged_rows_are_left_out_and_counted():
    df = one_cell_table(flagged=(0, 0, 0, 1))
    df.loc[3, ["dmu_cyc", "wear_steer_mm", "inv_D"]] = [9.0, 99.0, 9.0]        # an extreme value, flagged
    res = cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses=N2)
    steer = cell(res["calibration"], K18, "83", 1, "tire_steer")
    assert steer["n"] == 3 and steer["m"] == pytest.approx(2.0) and steer["dmax"] == pytest.approx(3.0)
    c = res["counts"].iloc[0]
    assert (c["n_rows"], c["left_out"]) == (3, 1)
    df["flagged"] = 1                                       # every row flagged: no sample, no row
    res = cal.calibrate({"83": df}, {"83": unit_scale((K18,))}, LW, buses=N2)
    assert res["calibration"].empty and res["counts"].iloc[0]["left_out"] == 4


def test_axle_that_the_type_lacks_is_skipped():
    rng = np.random.default_rng(5)
    res = cal.calibrate({"89": damage_table(rng)}, {"89": unit_scale()}, LW, buses=N2)
    tab = res["calibration"]
    assert set(tab[tab["type"] == K12]["component"]) == {"battery", "inverter", "tire_steer", "tire_drive1"}
    assert set(tab[tab["type"] == K18]["component"]) == set(cal.COMPONENTS)
    assert ((res["eta"]["type"] == K12) & (res["eta"]["axle"] == "drive2")).sum() == 0
    assert ((res["fleet_scale"]["type"] == K12) & (res["fleet_scale"]["axle"] == "drive2")).sum() == 0


# ---------------------------------------------------------------------------
# Fleet tire constant
# ---------------------------------------------------------------------------
def test_fleet_constant_equalises_the_mean_wear_per_km_over_the_lines():
    rng = np.random.default_rng(7)
    rates = {(K18, "steer"): 0.3, (K18, "drive1"): 0.5}
    scales, per_line = {}, {}
    for j, kj in (("83", 0.1), ("89", 0.25)):
        n = int(rng.integers(2, 5))
        km = rng.uniform(50, 150, n)
        raw = rng.uniform(1, 3, (n, 2))                      # raw wear per km of seed 1, steer and drive 1
        scales[j] = pd.DataFrame([dict(type=K18, axle=a, k=kj, R=float((raw[:, i] * km).sum()), L=float(km.sum()))
                                  for i, a in enumerate(("steer", "drive1"))])
        per_line[j] = (kj, raw, km)
    k, factor = cal.fleet_scale(scales, rates)
    for i, a in enumerate(("steer", "drive1")):
        # the wear of the blocks of all lines, with the factor k / k_j on k_j raw km, per km
        wear = sum(factor[(j, K18, a)] * kj * (raw[:, i] * km).sum() for j, (kj, raw, km) in per_line.items())
        assert wear / sum(km.sum() for _, _, km in per_line.values()) == pytest.approx(rates[(K18, a)], rel=1e-12)
        assert k[(K18, a)] * sum(s.set_index("axle").loc[a, "R"] for s in scales.values()) / sum(
            s.set_index("axle").loc[a, "L"] for s in scales.values()) == pytest.approx(rates[(K18, a)])
        assert factor[("83", K18, a)] == pytest.approx(k[(K18, a)] / 0.1)


def test_wear_of_a_line_is_rescaled_by_the_factor():
    rng = np.random.default_rng(11)
    dams = {"83": damage_table(rng, (K18,)), "89": damage_table(rng, (K18,))}
    scales = {"83": unit_scale((K18,), k=0.5, L=100.0), "89": unit_scale((K18,), k=2.0, L=300.0)}
    res = cal.calibrate(dams, scales, LW, buses=N2)
    _, factor = cal.fleet_scale(scales, {(K18, a): r for a, r in zip(damage.AXLES, damage.tire_rates(T18, LW))})
    for line in ("83", "89"):
        raw = dams[line][(dams[line]["week"] == 2)]["wear_drive2_mm"].mean()
        assert cell(res["calibration"], K18, line, 2, "tire_drive2")["m"] == pytest.approx(factor[(line, K18, "drive2")] * raw)
    fs = res["fleet_scale"].set_index(["type", "axle"])
    assert fs.loc[(K18, "steer"), "factor_line83"] == pytest.approx(factor[("83", K18, "steer")])


# ---------------------------------------------------------------------------
# Comparison with the generator and the run
# ---------------------------------------------------------------------------
def test_ratio_to_the_generator_increment():
    temps = LW.read_weekly_temperature()
    ln = LW.read_lines()["89"]
    rows = []
    for w in (1, 2, 3):
        g = LW.inverter_increment_week(T12, ln, float(temps[w - 1]))
        rows += [dict(block="a", type=K12, seed=sd, week=w, km=100.0, dmu_cyc=1e-3, dmu_cal=1e-5, wear_steer_mm=1.0,
                      wear_drive1_mm=1.0, wear_drive2_mm=0.0, inv_D=g / 7.0, flagged=0) for sd in (1, 2)]
    res = cal.calibrate({"89": pd.DataFrame(rows)}, {"89": unit_scale((K12,))}, LW, buses={"89": 1})
    rt = cal.ratio_table(res["calibration"], res["types"], LW, ["89"])
    inv = rt[(rt["component"] == "inverter")].iloc[0]
    assert inv["median"] == pytest.approx(1.0) and inv["min"] == pytest.approx(1.0) and inv["weeks"] == 3
    assert set(rt["component"]) == {"battery", "inverter", "tire_steer", "tire_drive1"}


def write_line(out, line, df, scale=None, tag=None):
    d = out / ("line" + line + ("_" + tag if tag else ""))
    d.mkdir(parents=True)
    df.to_csv(d / "damage.csv", index=False)
    if scale is not None:
        scale.to_csv(d / "tire_scale.csv", index=False)


def test_run_writes_the_files_and_the_tag_falls_back(tmp_path):
    rng = np.random.default_rng(13)
    write_line(tmp_path, "83", damage_table(rng, (K18,)), unit_scale((K18,)))
    write_line(tmp_path, "89", damage_table(rng), unit_scale())
    write_line(tmp_path, "89", damage_table(rng, scale=3.0), None, tag="x")       # tagged: damage only
    cfg = dict(out_dir=str(tmp_path), tag=None)
    folder = cal.run(cfg, ["83", "89"])
    assert folder == os.path.join(str(tmp_path), "calibration", "83-89")
    names = sorted(os.listdir(folder))
    assert names == ["calibration.csv", "eta.csv", "report.md", "tire_fleet_scale.csv"]
    tab = pd.read_csv(os.path.join(folder, "calibration.csv"), dtype={"line": str})
    assert list(tab.columns) == cal.CALIBRATION_COLUMNS
    assert len(tab) == 3 * (5 + 5 + 4)                            # weeks x components of (83, 18E), (89, 18E), (89, 12E)
    assert list(pd.read_csv(os.path.join(folder, "eta.csv")).columns) == ["type", "axle", "eta_mean", "eta_quantile", "eta_max"]
    assert list(pd.read_csv(os.path.join(folder, "tire_fleet_scale.csv")).columns)[:5] == [
        "type", "axle", "k", "factor_line83", "factor_line89"]
    report = open(os.path.join(folder, "report.md"), encoding="utf-8").read()
    assert "## Parts per bus-day" in report and "| type | line | parts P | buses n_j | k |" in report
    assert "Quantile level: 0.9" in report and "| MAN_18_E | 83 | 12 | 0 |" in report and "tire_drive2" in report
    folder = cal.run(dict(cfg, tag="x"), ["83", "89"], quantile=0.75, name="n")
    assert folder == os.path.join(str(tmp_path), "calibration", "n")
    tab_x = pd.read_csv(os.path.join(folder, "calibration.csv"), dtype={"line": str})
    ref = tab[(tab["line"] == "89") & (tab["type"] == K12) & (tab["component"] == "battery") & (tab["week"] == 1)]
    new = tab_x[(tab_x["line"] == "89") & (tab_x["type"] == K12) & (tab_x["component"] == "battery") & (tab_x["week"] == 1)]
    assert new["m"].iloc[0] > 2 * ref["m"].iloc[0]                # line 89 read from the tagged folder
    assert cal.run(dict(cfg, tag="x"), ["83"], name=None).endswith("83_x")
    with pytest.raises(FileNotFoundError, match="damage.csv of line 42"):
        cal.run(cfg, ["83", "42"])


def test_cli_calibrate(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cal, "run", lambda cfg, lines, quantile=0.9, name=None: seen.update(
        lines=lines, quantile=quantile, name=name, tag=cfg["tag"]) or "folder")
    assert cli.main(["calibrate", "--lines", "83, 89", "--tag", "t", "--quantile", "0.8", "--name", "n"]) == 0
    assert seen == dict(lines=["83", "89"], quantile=0.8, name="n", tag="t")
    with pytest.raises(SystemExit):
        cli.main(["calibrate"])


# ---------------------------------------------------------------------------
# tire_scale.csv of step 7
# ---------------------------------------------------------------------------
def test_damage_writes_tire_scale(tmp_path):
    d = two_seed_line(tmp_path)
    cfg = dict(CFG, line_dir=str(d), out_dir=str(tmp_path), n_seeds=2)
    energy.run(cfg)
    damage.run(cfg, cfg["line"], str(tmp_path))
    ts = pd.read_csv(d / "tire_scale.csv")
    assert list(ts.columns) == ["type", "axle", "k", "R", "L"]
    assert list(ts["axle"]) == ["steer", "drive1", "drive2"] and set(ts["type"]) == {K18}
    bk = pd.read_csv(d / "blocks_km.csv", dtype={"block": str, "type": str})
    t = T18
    raw_all, km_all = [], []
    for r in bk.itertuples(index=False):
        ser = pd.read_csv(d / "blockseries" / ("%s_%s_s%d.csv.gz" % (r.block, r.type, r.seed)))
        m = damage.block_masses(ser, t, cfg)
        raw = damage.tire_wear_raw(ser["Fx"].to_numpy(), ser["Ptr"].to_numpy(), ser["v"].to_numpy(), m,
                                   ser["x"].to_numpy(), ser["y"].to_numpy(), t["shares"],
                                   damage.driven_indices(cfg["vehicles"][r.type], t["axles"]),
                                   cfg["vehicles"][r.type]["eta_regen"], cfg["g"], cfg["curvature_window_m"],
                                   cfg["vehicles"][r.type]["min_turn_radius_m"])
        per_km = raw / (ser["v"].sum() * damage.DT / 1000.0)
        km = r.trip_km + r.deadhead_km
        raw_all.append(per_km)
        km_all.append(km)
    rates = damage.tire_rates(t, LW)
    k = damage.scale_k(raw_all, rates, km_all)
    km_arr = np.array(km_all)
    assert set(bk["seed"]) == {1, 2}
    for i, r in enumerate(ts.itertuples(index=False)):
        # R and L over the blocks of all seeds, as k_a: the factor k_fleet / k of one line is exactly 1
        assert r.k == pytest.approx(k[i]) and r.L == pytest.approx(km_arr.sum())
        assert r.R == pytest.approx(float((np.array(raw_all)[:, i] * km_arr).sum()))
        assert rates[i] * r.L / r.R == pytest.approx(r.k)
    # a single-line fleet gives back the line's constant
    kf, fac = cal.fleet_scale({"83": ts}, dict(zip([(K18, a) for a in damage.AXLES], rates)))
    assert all(fac[("83", K18, a)] == pytest.approx(1.0) for a in damage.AXLES)
