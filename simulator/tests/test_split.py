"""Tests of the splitting of blocks longer than the range (spec 0.12, Step 6). Synthetic data only; hand-computed values.

Unit level: trips of constant speed 10 m/s at (300, 400), 0.5 km from the depot (detour 1), mass 10 t, e_nom 1000 kWh
(usable 650 kWh). P^b of a trip row = 1050 N * 10 m/s / 0.9 + 105 kW (aux) + 4.8 kW (HVAC at 10 C) = 121.4667 kW, of a
standing row 109.8 kW. A trip of 3600 rows takes 121.4667 kWh over 36 km, so e_bar = 3.37407 kWh/km and a deadhead run
of 0.5 km takes 1.68704 kWh."""
import gzip
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import config, damage, energy, laws  # noqa: E402
from simulator import failures as fl  # noqa: E402
from simulator.tests import test_steps_5_7 as t57  # noqa: E402

TYPE = {"name": "Test bus", "short": "MAN 18 E", "mass": 10000.0, "e_nom": 1000.0}
VP = {"frontal_area_m2": 2.0, "cd": 0.5, "crr": 0.01, "rot_mass_factor": 0.1, "eta_drive": 0.9,
      "eta_regen": 0.8, "regen_max_kw": 50.0, "traction_max_kw": 1000.0, "aux_kw": 105.0, "capacity_pax": 10}
CFG = {"line": "83", "pax_mass_kg": 100.0, "rho_air": 1.0, "g": 10.0, "hvac_standing": True,
       "depot_xy": [0.0, 0.0], "deadhead_detour": 1.0, "soc_start": 1.0, "soc_min": 0.0,
       "depot_charge_kw": 100.0, "charge_eff": 0.9, "terminus_charge_kw": None, "fcd_period_s": 1.0,
       "deadhead_speed_kmh": 36.0, "depot_return_gap_min": None, "vehicles": {"MAN_18_E": VP}}
E_TRIP = 1050.0 * 10.0 / 1000.0 / 0.9 + 105.0 + 4.8          # kW of a trip row
E_STAND = 105.0 + 4.8
E_USABLE = laws.USABLE_SHARE * 1000.0
DH = 0.5 * E_TRIP / 36.0                                    # kWh of a deadhead run of 0.5 km: 0.5 km * e_bar
GAP = 600


def trip(t0, rows=3600):
    return pd.DataFrame({"t": [float(t0 + k) for k in range(rows)], "v": 10.0, "a": 0.0, "theta": 0.0,
                         "x": 300.0, "y": 400.0, "n": 0.0, "terminus": 0})


def items(n, rows=3600, first=0):
    """n trips of `rows` rows, GAP seconds apart: list of (departure id, frame)."""
    out, t0 = [], 0
    for k in range(n):
        out.append(("d%d" % (first + k), trip(t0, rows)))
        t0 += rows + GAP
    return out


def ids(part):
    return [d for d, _ in part]


def test_the_constants_of_the_hand_computation():
    r = energy.block_energy(energy.add_forces(energy.assemble_block([f for _, f in items(1)], 1.0, CFG), TYPE, VP, CFG),
                            VP, 10.0, CFG, TYPE)
    assert r["e_bar"] == pytest.approx(E_TRIP / 36.0)           # kWh per km: 121.4667 kWh / 36 km
    assert r["E_kwh"] == pytest.approx(E_TRIP + 2 * DH)         # one trip hour and two deadhead runs
    assert DH == pytest.approx(1.68704, abs=1e-4)


def test_a_block_over_the_range_is_cut_at_the_right_trip():
    # after trip k (k = 1, 2, ...) the energy gone is DH + k E_TRIP + (k - 1) E_STAND GAP/3600, and the run back
    # takes DH more: k = 4: 544.14 kWh of 650 (kept); k = 5: 683.9 kWh (below 0): cut before the fifth trip
    gap_kwh = E_STAND * GAP / 3600.0
    assert DH + 4 * E_TRIP + 3 * gap_kwh + DH < E_USABLE < DH + 5 * E_TRIP + 4 * gap_kwh + DH
    parts = energy.split_block(items(6), VP, TYPE, CFG, 10.0)
    assert [ids(p) for p, _ in parts] == [["d0", "d1", "d2", "d3"], ["d4", "d5"]] and [f for _, f in parts] == [False, False]
    # the first part: start deadhead, four trips, three layovers, deadhead back
    a = energy.block_energy(energy.add_forces(energy.assemble_block([f for _, f in parts[0][0]], 1.0, CFG), TYPE, VP, CFG),
                            VP, 10.0, CFG, TYPE)
    want = 4 * E_TRIP + 3 * gap_kwh + 2 * DH
    assert a["E_kwh"] == pytest.approx(want)
    assert a["soc_min"] == pytest.approx(1.0 - want / E_USABLE) and a["soc_min"] > 0 and a["flags"] == []
    # the second part starts from the depot with soc_start, after its own deadhead run
    b = energy.block_energy(energy.add_forces(energy.assemble_block([f for _, f in parts[1][0]], 1.0, CFG), TYPE, VP, CFG),
                            VP, 10.0, CFG, TYPE)
    assert b["soc"][0] == pytest.approx(1.0 - (DH + E_TRIP / 3600.0) / E_USABLE)
    assert b["E_kwh"] == pytest.approx(2 * E_TRIP + gap_kwh + 2 * DH) and b["flags"] == []
    assert b["km"] == pytest.approx(72.0 + 1.0)


def test_a_part_may_be_cut_again():
    parts = energy.split_block(items(10), VP, TYPE, CFG, 10.0)
    assert [ids(p) for p, _ in parts] == [["d%d" % k for k in range(4)], ["d%d" % k for k in range(4, 8)],
                                          ["d8", "d9"]]


def test_a_block_that_fits_is_not_cut():
    parts = energy.split_block(items(4), VP, TYPE, CFG, 10.0)
    assert len(parts) == 1 and ids(parts[0][0]) == ["d0", "d1", "d2", "d3"] and not parts[0][1]


def test_a_single_trip_over_the_range_is_one_flagged_part():
    long = items(1, rows=3600 * 6)                          # 6 h: 729 kWh > 650
    assert 6 * E_TRIP + 2 * DH > E_USABLE
    parts = energy.split_block(long, VP, TYPE, CFG, 10.0)
    assert len(parts) == 1 and ids(parts[0][0]) == ["d0"] and parts[0][1] is True
    # after it, the next trips form a new part that fits
    parts = energy.split_block(long + [("d1", trip(6 * 3600 + 700)), ("d2", trip(6 * 3600 + 700 + 4200))], VP, TYPE, CFG, 10.0)
    assert [ids(p) for p, _ in parts] == [["d0"], ["d1", "d2"]] and [f for _, f in parts] == [True, False]


def test_compute_splits_names_and_columns():
    frames = {1: items(6), 2: items(2, first=10)}
    df = energy.compute_splits(CFG, frames, [TYPE], temp_c=10.0)
    assert list(df.columns) == ["type", "part", "block", "trips", "flag"]
    assert list(df["part"]) == ["1.1", "1.2", "2"] and list(df["block"]) == [1, 1, 2]
    assert list(df["trips"]) == ["d0;d1;d2;d3", "d4;d5", "d10;d11"] and set(df["flag"].fillna("")) == {""}
    assert (df["type"] == "MAN_18_E").all()
    lines = energy.split_summary(df)
    assert lines == ["type MAN_18_E: 2 blocks, 3 parts, 1 cuts, 0 parts with a single trip over the range"]


# ---- end to end on the synthetic line: steps 5 to 7 and the block draws of step 8 ---------------------------

def split_line(tmp_path):
    """Bus 1 has four trips 100 s apart (each 400 s of floating car data), bus 2 one trip; the auxiliary power is
    large (600 kW), so that bus 1 needs more than the usable 416 kWh of the MAN 18 E."""
    d = t57.build_line_folder(tmp_path)
    starts = [3600, 4100, 4600, 5100, 3700]
    dids = ["d1", "d3", "d4", "d5", "d2"]
    pd.DataFrame({"bus": [1, 1, 1, 1, 2], "order": [0, 1, 2, 3, 0], "departure_id": dids, "route_id": "RA",
                  "dep_s": starts, "arr_s": [s + 400 for s in starts], "from_terminus": "T1", "to_terminus": "T2",
                  "layover_before_s": [np.nan, 100.0, 100.0, 100.0, np.nan]}).to_csv(d / "blocks.csv", index=False)
    pd.DataFrame({"departure_id": dids, "route_id": "RA", "first_stop": "S1", "last_stop": "S3", "dep_s": starts,
                  "arr_s": [s + 400 for s in starts], "dep_source": "events", "arr_source": "events"}).to_csv(
        d / "trips.csv", index=False)
    with gzip.open(d / "sumo" / "seed1" / "fcd.xml.gz", "wt", encoding="utf-8") as f:
        f.write(t57.fcd_text(list(zip(dids, starts))))
    return d


def test_parts_flow_through_steps_5_to_8(tmp_path):
    d = split_line(tmp_path)
    vp = dict(t57.VP, aux_kw=600.0)
    cfg = dict(t57.CFG, line_dir=str(d), out_dir=str(tmp_path), vehicles={"MAN_18_E": vp})
    en = energy.run(cfg)
    sp = pd.read_csv(d / "blocks_split.csv", dtype=str, keep_default_na=False)
    assert list(sp.columns) == ["type", "part", "block", "trips", "flag"]
    bus1 = sp[sp["block"] == "1"]
    assert len(bus1) >= 2 and all(p.startswith("1.") for p in bus1["part"])
    assert ";".join(bus1["trips"]).split(";") == ["d1", "d3", "d4", "d5"]            # every trip once, in order
    assert list(sp[sp["block"] == "2"]["part"]) == ["2"] and list(sp[sp["block"] == "2"]["trips"]) == ["d2"]
    assert (sp["flag"] == "").all()
    parts = list(sp["part"])
    # blockseries, blocks_km.csv, energy.csv use the parts as blocks
    assert sorted(p.name for p in (d / "blockseries").glob("*.csv.gz")) == sorted("%s_MAN_18_E_s1.csv.gz" % p for p in parts)
    km = pd.read_csv(d / "blocks_km.csv", dtype={"block": str})
    assert sorted(km["block"]) == sorted(parts)
    assert sorted(en["block"].astype(str).unique()) == sorted(parts) and len(en) == len(parts) * 52
    assert not en["flags"].fillna("").str.contains("soc_min").any()                  # each part fits the range
    rep = (d / "report.md").read_text(encoding="utf-8")
    assert "type MAN_18_E: 2 blocks, %d parts, %d cuts" % (len(parts), len(parts) - 2) in rep
    # step 7
    damage.run(cfg, cfg["line"], os.path.dirname(cfg["line_dir"]))
    dm = pd.read_csv(d / "damage.csv", dtype={"block": str})
    assert sorted(dm["block"].unique()) == sorted(parts) and len(dm) == len(parts) * 52
    assert np.isfinite(dm.select_dtypes("number").to_numpy()).all()
    assert (d / "check57.csv").is_file()
    # the block draws of step 8 use the parts: one entry per part
    tab = fl.damage_table(dm, "MAN_18_E")
    assert tab.shape[:2] == (len(parts), 1)
    # the cuts are the same for every seed
    again = energy.iter_seed_series(dict(cfg, n_seeds=1))
    next(again)
    assert pd.read_csv(d / "blocks_split.csv", dtype=str, keep_default_na=False).equals(sp)


# ---- the weekly temperature of the split of each bus type ---------------------------------------------------

MAN = {"name": "MAN Lion's City 18 E", "short": "MAN 18 E", "mass": 10000.0, "e_nom": 1000.0}
HESS = {"name": "HESS lighTram 10 Plug", "short": "HESS", "mass": 10000.0, "e_nom": 1000.0}
TEMPS = [-5.0, 0.0, 6.0, 7.0, 9.0, 12.0, 20.0, 0.0]


def test_split_temperature_of_a_man_type_is_the_week_of_its_largest_hvac_power():
    v = float(energy._lines()[CFG["line"]]["v"])
    t = energy.split_temperature(CFG, MAN, TEMPS)
    assert t >= laws.HP_T_DIESEL
    assert t == 7.0 and laws.p_hvac(7.0, MAN["name"], v) == max(laws.p_hvac(x, MAN["name"], v) for x in TEMPS)
    assert laws.p_hvac(t, MAN["name"], v) > laws.p_hvac(-5.0, MAN["name"], v)


def test_split_temperature_of_the_hess_is_the_coldest_week_and_ties_take_the_coldest():
    assert energy.split_temperature(CFG, HESS, TEMPS) == -5.0
    assert energy.split_temperature(CFG, HESS, [12.0, 20.0, 10.0, 15.0]) == 10.0         # equal power: the coldest
    assert energy.split_temperature(CFG, MAN, [-3.0, 0.0]) in (-3.0, 0.0)


def test_a_block_that_fits_at_the_coldest_week_is_cut_at_the_chosen_week_of_a_man_type(monkeypatch):
    monkeypatch.setattr(laws, "read_weekly_temperature", lambda: TEMPS)
    v = float(energy._lines()[CFG["line"]]["v"])
    assert laws.p_hvac(7.0, MAN["name"], v) > laws.p_hvac(-5.0, MAN["name"], v)
    cfg = dict(CFG, vehicles={"MAN_18_E": VP})
    its = items(5, rows=3500)                                   # 5 trips: fits at -5 C (0.36 kW), not at 7 C (6.24 kW)
    assert len(energy.split_block(its, VP, MAN, cfg, -5.0)) == 1 and len(energy.split_block(its, VP, MAN, cfg, 7.0)) == 2
    df = energy.compute_splits(cfg, {1: its}, [MAN])
    assert df.attrs["temp_c"] == {"MAN_18_E": 7.0} and len(df) > 1
    assert len(energy.compute_splits(cfg, {1: its}, [MAN], temp_c=-5.0)) == 1       # the override
