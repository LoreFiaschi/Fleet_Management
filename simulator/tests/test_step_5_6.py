"""Tests of steps 5 and 6 (loads, series of a block, forces, power, energy, state of charge).

Synthetic files only (fixtures_step56/) and round-number parameters, so that every expected value is computed by
hand. Type: empty mass 10000 kg, nominal energy 1000 kWh (usable 650 kWh); g = 10, rho = 1.
"""
import gzip
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import config, energy, laws, loads, twin  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures_step56")

TYPE = {"name": "Test bus", "short": "MAN 18 E", "mass": 10000.0, "e_nom": 1000.0}
VP = {"frontal_area_m2": 2.0, "cd": 0.5, "crr": 0.01, "rot_mass_factor": 0.1, "eta_drive": 0.9,
      "eta_regen": 0.8, "regen_max_kw": 50.0, "traction_max_kw": 1000.0, "aux_kw": 5.0,
      "capacity_pax": 10}
CFG = {"line": "83", "load_spread_sigma": 0.0, "pax_mass_kg": 100.0, "rho_air": 1.0, "g": 10.0, "hvac_standing": True,
       "depot_xy": [0.0, 0.0], "deadhead_detour": 1.0, "soc_start": 1.0, "soc_min": 0.2,
       "depot_charge_kw": 100.0, "charge_eff": 0.9, "terminus_charge_kw": None, "fcd_period_s": 3600.0,
       "deadhead_speed_kmh": 36.0}


def base(v=0.0, a=0.0, theta=0.0, n=0.0):
    return pd.DataFrame({"t": [0.0], "v": [v], "a": [a], "theta": [theta], "x": [0.0], "y": [0.0], "n": [n],
                         "dist_m": [0.0], "stand": [0], "terminus": [0]})


def forces(**kw):
    return energy.add_forces(base(**kw), TYPE, VP, CFG).iloc[0]


# ---- loads ------------------------------------------------------------------------------

def test_sample_size_reads_the_eqasim_module():
    assert twin.read_sample_size(os.path.join(FIX, "output_config.xml")) == 0.5


def test_persons_without_the_driver_in_events():
    ev = twin.read_line_events(os.path.join(FIX, "events.xml"), ["L7"])
    d1 = ev["deps"]["d1"]["persons"]
    assert [d for _, d in d1] == [1, 1, -1, 1, 1, -1, -1, -1]       # the driver pt_v1_L7 is left out
    assert "d9" not in ev["deps"]                                    # a vehicle of no line of ours


def test_load_after_each_stop_scaled_by_sample_size():
    ev = twin.read_line_events(os.path.join(FIX, "events.xml"), ["L7"])
    stops = [(0, "S1"), (1, "S2"), (2, "S3")]
    # d1: after S1 2 persons, after S2 2 - 1 + 2 = 3; sigma = 0.5 doubles them
    assert loads.onboard_after_stops(ev["deps"]["d1"], stops, 0.5) == [(0, "S1", 4.0), (1, "S2", 6.0)]
    assert loads.onboard_after_stops(ev["deps"]["d2"], stops, 0.5) == [(0, "S1", 2.0), (1, "S2", 2.0)]


def test_loads_table_mean_and_maximum_by_route_stop_hour():
    ev = twin.read_line_events(os.path.join(FIX, "events.xml"), ["L7"])
    trips = pd.DataFrame({"departure_id": ["d1", "d2", "d3"], "route_id": ["RA"] * 3, "dep_s": [100, 200, 3700]})
    stops = pd.DataFrame({"route_id": ["RA"] * 3, "order": [0, 1, 2], "stop_id": ["S1", "S2", "S3"]})
    t = loads.loads_table(ev, trips, stops, 0.5).set_index(["stop", "hour"])
    assert list(t.loc[("S1", 0), ["departures", "mean", "maximum"]]) == [2, 3.0, 4.0]
    assert list(t.loc[("S2", 0), ["departures", "mean", "maximum"]]) == [2, 4.0, 6.0]
    assert list(t.loc[("S1", 1), ["departures", "mean", "maximum"]]) == [1, 0.0, 0.0]
    assert ("S3", 0) not in t.index                                   # no departure from the last stop


def test_load_on_the_stretches_of_the_route():
    stops = pd.read_csv(os.path.join(FIX, "stops.csv"), dtype={"route_id": str})
    ld = pd.read_csv(os.path.join(FIX, "loads.csv"), dtype={"route": str, "stop": str})
    lk = loads.LoadLookup(ld, stops)
    n = lk.at_distance("RA", 1, [0, 499, 500, 700, 999, 1000, 1200])
    assert list(n) == [0, 0, 4, 4, 4, 0, 0]                           # 0 before the first stop and after the last
    # an hour without data takes the mean of the route over the hours
    assert list(lk.at_distance("RA", 5, [600])) == [4.0]


# ---- forces and power -------------------------------------------------------------------

def test_constant_speed():
    r = forces(v=10.0)
    # F = crr m g + rho cd A v^2 / 2 = 1000 + 50
    assert r["F"] == pytest.approx(1050.0)
    assert r["Fx"] == pytest.approx(50.0)
    assert r["Pw"] == pytest.approx(10.5)
    assert r["Ptr"] == pytest.approx(10.5 / 0.9)
    assert r["regen_kw"] == 0.0


def test_constant_acceleration():
    r = forces(v=10.0, a=1.0)
    assert r["F"] == pytest.approx(1.1 * 10000 * 1.0 + 1050.0)       # (1 + lambda) m a
    assert r["Pw"] == pytest.approx(120.5)
    assert r["Ptr"] == pytest.approx(120.5 / 0.9)


def test_slope():
    th = math.asin(0.1)
    r = forces(v=10.0, theta=th)
    rolling = 0.01 * 10000 * 10 * math.cos(th)
    assert r["F"] == pytest.approx(10000.0 + rolling + 50.0)          # m g sin(theta) = 10000
    assert r["Fx"] == pytest.approx(10000.0 + 50.0)


def test_braking_below_and_above_the_recuperation_limit():
    below = forces(v=10.0, a=-0.5)                                    # F = -5500 + 1050, Pw = -44.5
    assert below["Pw"] == pytest.approx(-44.5)
    assert below["Ptr"] == pytest.approx(-0.8 * 44.5)
    assert below["regen_kw"] == pytest.approx(35.6)
    above = forces(v=10.0, a=-1.0)                                    # F = -11000 + 1050, Pw = -99.5; 79.6 > 50
    assert above["Pw"] == pytest.approx(-99.5)
    assert above["Ptr"] == pytest.approx(-50.0)
    assert above["regen_kw"] == pytest.approx(50.0)


def test_passenger_mass_and_capacity():
    r = forces(v=10.0, n=5.0)                                         # m = 10500
    assert r["F"] == pytest.approx(0.01 * 10500 * 10 + 50.0)
    r = forces(v=10.0, n=15.0)                                        # capped at 10 persons: m = 11000
    assert r["n"] == 10.0
    assert r["F"] == pytest.approx(0.01 * 11000 * 10 + 50.0)


# ---- series of a block ------------------------------------------------------------------

def test_block_series_standing_between_trips():
    f1 = pd.DataFrame({"t": [100.0, 101.0, 102.0], "v": [0.0, 5.0, 0.0], "a": [0.0, 1.0, -1.0], "theta": 0.0,
                       "x": [1.0, 2.0, 3.0], "y": 0.0, "n": 2.0, "terminus": 0})
    f2 = pd.DataFrame({"t": [110.0, 111.0], "v": [0.0, 4.0], "a": 0.0, "theta": 0.0, "x": [3.0, 4.0], "y": 0.0,
                       "n": 1.0, "terminus": 0})
    s = energy.assemble_block([f1, f2], 1.0)
    assert list(s["t"]) == list(range(100, 112))
    gap = s[s["t"].between(103, 109)]
    assert len(gap) == 7 and (gap["terminus"] == 1).all() and (gap["v"] == 0).all() and (gap["n"] == 0).all()
    assert (gap["x"] == 3.0).all()                                    # it stands where the first trip ended
    assert s["terminus"].sum() == 7
    assert s["dist_m"].iloc[-1] == pytest.approx(5.0 + 4.0)
    assert list(s["stand"][:3]) == [1, 0, 1]                          # v = 0 counts as standing


# ---- state of charge --------------------------------------------------------------------

def series4(t_last=10800.0):
    """Four steps of one hour: two driving (Ptr 20.2, 10.2 kW), two standing at the terminus (Ptr 0)."""
    return pd.DataFrame({"t": [0.0, 3600.0, 7200.0, t_last], "Ptr": [20.2, 10.2, 0.0, 0.0],
                         "x": [3000.0, 3000.0, 6000.0, 6000.0], "y": [4000.0, 4000.0, 8000.0, 8000.0],
                         "dist_m": [0.0, 5000.0, 10000.0, 10000.0], "terminus": [0, 0, 1, 1]})


def test_energy_soc_with_deadhead_and_depot_charge():
    # P^b = Ptr + 5 + 4.8 (10 C): [30, 20, 9.8, 9.8] kW for one hour each. Trip energy 50 kWh over 10 km: e = 5.
    # Deadhead 5 km at the start and 10 km at the end (detour 1): 25 and 50 kWh. Usable energy 650 kWh.
    r = energy.block_energy(series4(), VP, 10.0, CFG, TYPE)
    assert np.allclose(r["pb"], [30.0, 20.0, 9.8, 9.8])
    assert r["km"] == pytest.approx(25.0)
    assert r["E_kwh"] == pytest.approx(69.6 + 25.0 + 50.0)
    assert r["e_kwh_per_km"] == pytest.approx(144.6 / 25.0)
    soc0 = 1.0 - 25.0 / 650.0
    assert r["soc"][0] == pytest.approx(soc0 - 30.0 / 650.0)
    assert r["soc"][-1] == pytest.approx(soc0 - 69.6 / 650.0)
    assert r["soc_end"] == pytest.approx(1.0 - 144.6 / 650.0)
    assert r["soc_min"] == pytest.approx(r["soc_end"])
    assert r["charge_h"] == pytest.approx(650.0 * (144.6 / 650.0) / (0.9 * 100.0))   # 1.6067 h
    assert r["flags"] == []


def test_flags_soc_min_and_depot_time():
    cfg = dict(CFG, soc_min=0.9)
    assert energy.block_energy(series4(), VP, 10.0, cfg, TYPE)["flags"] == ["soc_min"]
    # return at t = 85000 s: 1400 s to the next start (86400 s), but 1.6 h of charging are needed
    r = energy.block_energy(series4(t_last=85000.0), VP, 10.0, CFG, TYPE)
    assert r["flags"] == ["depot_time"]


def test_depot_time_runs_from_the_return_to_the_depot_to_the_next_start():
    # deadhead 5 km + 10 km at 36 km/h = 500 s + 1000 s; charging 1.6067 h = 5784 s.
    # last row at 79500 s: free = 86400 - 79500 - 1500 = 5400 s < 5784 s: flagged (from the last row to the first row
    # of the next day, 6900 s, it would not be)
    r = energy.block_energy(series4(t_last=79500.0), VP, 10.0, CFG, TYPE)
    assert r["charge_h"] * 3600.0 == pytest.approx(5784.0, abs=0.5)
    assert r["flags"] == ["depot_time"]
    # last row at 79000 s: free = 5900 s >= 5784 s: not flagged
    assert energy.block_energy(series4(t_last=79000.0), VP, 10.0, CFG, TYPE)["flags"] == []
    r = energy.block_energy(series4(), VP, 10.0, CFG, TYPE)
    assert r["soc0"] == pytest.approx(1.0 - 25.0 / 650.0)
    assert (r["d_start_km"], r["d_end_km"]) == (pytest.approx(5.0), pytest.approx(10.0))


def test_hvac_standing_false_leaves_hvac_out_at_the_terminus():
    r = energy.block_energy(series4(), VP, 10.0, dict(CFG, hvac_standing=False), TYPE)
    assert np.allclose(r["pb"], [30.0, 20.0, 5.0, 5.0])
    assert r["E_kwh"] == pytest.approx(60.0 + 25.0 + 50.0)            # e (trip rows only) is still 5 kWh/km


def test_hvac_follows_the_instance_function_below_10_degrees():
    r = energy.block_energy(series4(), VP, -10.0, CFG, TYPE)           # 4.8 + 0.48 * 20 = 14.4 kW
    assert r["pb"][0] == pytest.approx(20.2 + 5.0 + 14.4)


def series_split():
    """Moving trip rows, a stand at the terminus, a stay in the depot and a run to the depot (0.5 km, Ptr ignored)."""
    return pd.DataFrame({"t": [0.0, 3600.0, 7200.0, 10800.0, 14400.0, 18000.0],
                         "v": [5.0, 5.0, 0.0, 0.0, 0.0, 5.0], "Ptr": [20.0, -10.0, 0.0, 0.0, 7.0, 10.0],
                         "x": [3000.0, 3000.0, 3000.0, 3000.0, 3000.0, 6000.0],
                         "y": [4000.0, 4000.0, 4000.0, 4000.0, 4000.0, 8000.0],
                         "dist_m": [0.0, 5000.0, 5000.0, 5000.0, 5000.0, 15000.0],
                         "terminus": [0, 0, 1, 0, 0, 0], "depot": [0, 0, 0, 1, 0, 0],
                         "dh_km": [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]})


@pytest.mark.parametrize("temp", [10.0, -10.0])
def test_energy_parts_add_up_to_the_net_energy(temp):
    r = energy.block_energy(series_split(), VP, temp, CFG, TYPE)
    hv = 4.8 + 0.48 * max(0.0, 10.0 - temp)
    net = r["e_drive_kwh"] - r["e_regen_kwh"] + r["e_aux_kwh"] + r["e_hvac_moving_kwh"] + r["e_hvac_standing_kwh"]
    assert net == pytest.approx(r["E_kwh"], rel=1e-12)
    # own rows 0, 1, 2, 5 (the depot row 3 and the run row 4 are left out); the deadhead (5 + 10 + 0.5 km over the 15 trip km)
    # takes the parts of the trip rows 0, 1, 5 in proportion
    ratio = 15.5 / 15.0
    assert r["e_drive_kwh"] == pytest.approx(30.0 * (1.0 + ratio))
    assert r["e_regen_kwh"] == pytest.approx(10.0 * (1.0 + ratio))
    assert r["e_aux_kwh"] == pytest.approx(5.0 * 4 + 5.0 * 3 * ratio)
    assert r["e_hvac_moving_kwh"] == pytest.approx(hv * 3 * (1.0 + ratio))
    assert r["e_hvac_standing_kwh"] == pytest.approx(hv)
    assert (r["h_moving"], r["h_standing"]) == (pytest.approx(3.0), pytest.approx(1.0))


def test_terminus_charging():
    cfg = dict(CFG, terminus_charge_kw=50.0)
    r = energy.block_energy(series4(), VP, 10.0, cfg, TYPE)
    gain = 0.9 * 50.0 / 650.0
    s = 1.0 - 25.0 / 650.0 - 30.0 / 650.0 - 20.0 / 650.0
    s += -9.8 / 650.0 + gain
    assert r["soc"][2] == pytest.approx(s)
    s += -9.8 / 650.0 + gain
    assert r["soc"][3] == pytest.approx(s)
    assert r["soc_end"] == pytest.approx(s - 50.0 / 650.0)
    # no charging power at SOC = 1: the second terminus step only discharges
    full = energy.block_energy(series4(), VP, 10.0, dict(CFG, terminus_charge_kw=500.0), TYPE)
    assert full["soc"][2] == pytest.approx(1.0)
    assert full["soc"][3] == pytest.approx(1.0 - 9.8 / 650.0)
    # the power may be given per line
    per_line = energy.block_energy(series4(), VP, 10.0, dict(CFG, terminus_charge_kw={"83": 50.0}), TYPE)
    assert per_line["soc"][3] == pytest.approx(r["soc"][3])
    other = energy.block_energy(series4(), VP, 10.0, dict(CFG, terminus_charge_kw={"31": 50.0}), TYPE)
    assert other["soc"][3] == pytest.approx(1.0 - 25.0 / 650.0 - 69.6 / 650.0)


def test_null_value_stops_with_the_key_named():
    with pytest.raises(ValueError, match="charge_eff"):
        energy.block_energy(series4(), VP, 10.0, dict(CFG, charge_eff=None), TYPE)
    with pytest.raises(ValueError, match="aux_kw"):
        energy.block_energy(series4(), dict(VP, aux_kw=None), 10.0, CFG, TYPE)
    with pytest.raises(ValueError, match="cd"):
        energy.add_forces(base(), TYPE, dict(VP, cd=None), CFG)


def test_sim_yaml_loads_with_filled_values():
    cfg = config.load("83", paths_yaml=_paths(None))
    assert cfg["depot_xy"] == [2680685, 1248457] and cfg["charge_eff"] == 0.86
    assert set(cfg["vehicles"]) == {"HESS", "MAN_12_E", "MAN_18_E"}
    assert all(v is not None for vp in cfg["vehicles"].values() for v in vp.values())
    assert cfg["deadhead_detour"] == 1.3 and cfg["hvac_standing"] is True


def _paths(tmp):
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "paths.yaml")
    with open(p, "w", encoding="utf-8") as f:
        f.write("twin_data: '%s'\nout_dir: '%s'\n" % (d.replace("\\", "/"), d.replace("\\", "/")))
    return p


# ---- laws -------------------------------------------------------------------------------

def test_types_for_line_and_type_key():
    assert [laws.type_key(t) for t in laws.types_for_line("83")] == ["MAN_18_E"]
    assert [laws.type_key(t) for t in laws.types_for_line("31")] == ["MAN_18_E"]
    assert [laws.type_key(t) for t in laws.types_for_line("70")] == ["HESS", "MAN_12_E", "MAN_18_E"]
    assert laws.p_hvac(10.0) == pytest.approx(4.8)
    assert laws.USABLE_SHARE == 0.65 and laws.G_ACC == 9.81


# ---- steps 5 and 6 on a toy block -------------------------------------------------------

@pytest.fixture
def line_dir(tmp_path):
    d = tmp_path / "line83"
    (d / "sumo" / "seed1").mkdir(parents=True)
    for name in ("blocks.csv", "trips.csv", "segments.csv", "stops.csv", "loads.csv"):
        shutil.copy(os.path.join(FIX, name), d / name)
    with open(os.path.join(FIX, "fcd.xml"), "rb") as f, gzip.open(d / "sumo" / "seed1" / "fcd.xml.gz", "wb") as g:
        g.write(f.read())
    return d


def toy_cfg(line_dir):
    cfg = dict(CFG, line_dir=str(line_dir), deadhead_detour=2.0, fcd_period_s=1.0,
               vehicles={"MAN_18_E": dict(VP, capacity_pax=3)})
    cfg["depot_xy"] = [0.0, 0.0]
    return cfg


def test_step_5_series_blocks_km_and_step_6_table(line_dir):
    cfg = toy_cfg(line_dir)
    base_series, series = energy.run_series(cfg)
    assert len(series) == 1 and list(base_series) == [1] and series[0][3] == 1
    s = pd.read_csv(line_dir / "blockseries" / "1_MAN_18_E_s1.csv.gz")
    assert list(s.columns) == ["t", "v", "a", "theta", "x", "y", "n", "F", "Fx", "Pw", "Ptr", "regen_kw",
                               "dist_m", "stand", "terminus", "depot", "dh_km", "above_cap"]
    # trip 1: 5 rows (3600-3604), standing 3605-3609, trip 2: 3610-3611
    assert list(s["t"]) == list(range(3600, 3612))
    assert list(s["terminus"]) == [0] * 5 + [1] * 5 + [0] * 2
    # load: 0 before the first stop (500 m), 4 after it, 0 at the last stop (1000 m); the junction row continues
    # the distance (500 + 10 m); capacity 3 caps the 4
    assert list(s["n"]) == [0, 3, 3, 3, 0] + [0] * 5 + [0, 3]
    assert s["dist_m"].iloc[-1] == pytest.approx(70.0)                # 7 rows at 10 m/s, 1 s
    km = pd.read_csv(line_dir / "blocks_km.csv")
    assert list(km.columns) == ["block", "type", "seed", "trip_km", "deadhead_km", "depot_returns",
                                "s_above_cap"]
    assert km.iloc[0]["trip_km"] == pytest.approx(0.07)
    assert km.iloc[0]["deadhead_km"] == pytest.approx(2 * 2.0 * 0.5)  # (300, 400) is 500 m from the depot, detour 2
    en = energy.run_energy_table(cfg, series)
    assert list(en.columns) == ["block", "type", "seed", "week", "km", "E_kwh", "e_kwh_per_km", "soc_min", "soc_end",
                                "charge_h", "flags"] + energy.PART_COLUMNS
    assert len(en) == 52 and list(en["week"]) == list(range(1, 53))
    assert en["km"].iloc[0] == pytest.approx(2.07)
    assert (pd.read_csv(line_dir / "energy.csv")["type"] == "MAN_18_E").all()


def test_step_5_stops_with_the_null_key_named(line_dir):
    cfg = toy_cfg(line_dir)
    cfg["vehicles"] = {"MAN_18_E": dict(VP, crr=None)}
    with pytest.raises(ValueError, match="crr"):
        energy.run_series(cfg)
    cfg = toy_cfg(line_dir)
    cfg["depot_xy"] = None
    with pytest.raises(ValueError, match="depot_xy"):
        energy.run_series(cfg)
