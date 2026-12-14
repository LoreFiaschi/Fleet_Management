"""Tests of the changes of the simulator specification 0.7 (synthetic data only, hand-computed values):
the grade from step 2, the traction cap, the VBZ loads, the depot returns, --set and --tag, the new checks."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import compare, config, energy, loads  # noqa: E402

TYPE = {"name": "Test bus", "short": "MAN 18 E", "mass": 10000.0, "e_nom": 1000.0}
VP = {"frontal_area_m2": 2.0, "cd": 0.5, "crr": 0.01, "rot_mass_factor": 0.1, "eta_drive": 0.9,
      "eta_regen": 0.8, "regen_max_kw": 50.0, "traction_max_kw": 1000.0, "aux_kw": 5.0, "capacity_pax": 10}
CFG = {"line": "83", "pax_mass_kg": 100.0, "rho_air": 1.0, "g": 10.0, "hvac_standing": True,
       "depot_xy": [0.0, 0.0], "deadhead_detour": 1.0, "soc_start": 1.0, "soc_min": 0.2,
       "depot_charge_kw": 100.0, "charge_eff": 0.9, "terminus_charge_kw": None, "fcd_period_s": 1.0,
       "deadhead_speed_kmh": 36.0, "depot_return_gap_min": 1}


# ---- grade from step 2 ----------------------------------------------------------------------

def test_grade_from_segments_two_links():
    # links of 500 m, heights 0 -> 10 -> 10 (g = 0.02 then 0): the grade angle of the link under the bus
    seg = pd.DataFrame({"length_m": [500.0, 500.0], "z_from": [0.0, 10.0], "z_to": [10.0, 10.0]})
    at = energy.grade_lookup(seg)
    assert list(at([0, 499, 500, 999, 1500])) == pytest.approx([math.atan(0.02)] * 2 + [0.0] * 3)
    seg["grade"] = [0.5, -0.25]                         # the column of segments.csv wins when present
    assert list(energy.grade_lookup(seg)([10, 600])) == pytest.approx([math.atan(0.5), math.atan(-0.25)])


def test_trip_frame_uses_the_grade_not_the_slope_of_sumo():
    seg = pd.DataFrame({"length_m": [500.0, 500.0], "grade": [0.02, 0.0]})
    fcd = pd.DataFrame({"t": [0.0, 1.0], "speed": [5.0, 5.0], "acceleration": [0.0, 0.0], "slope": [50.0, -80.0],
                        "x": [0.0, 1.0], "y": [0.0, 0.0]})
    f = energy.trip_frame(fcd, np.array([100.0, 600.0]), None, energy.grade_lookup(seg))
    assert list(f["theta"]) == pytest.approx([math.atan(0.02), 0.0])
    assert list(energy.trip_frame(fcd, np.array([1.0, 2.0]), None)["theta"]) == [0.0, 0.0]


# ---- traction cap ---------------------------------------------------------------------------

def _forces(vp, v, a=0.0):
    b = pd.DataFrame({"t": [0.0], "v": [v], "a": [a], "theta": [0.0], "x": [0.0], "y": [0.0], "n": [0.0],
                      "dist_m": [0.0], "stand": [0], "terminus": [0]})
    return energy.add_forces(b, TYPE, vp, CFG).iloc[0]


def test_traction_cap():
    # v = 10, a = 1: Pw = 120.5 kW (rolling 1000 N, drag 50 N, (1.1) 10000 N)
    capped = _forces(dict(VP, traction_max_kw=100.0), 10.0, 1.0)
    assert capped["Pw"] == pytest.approx(120.5)
    assert capped["Ptr"] == pytest.approx(100.0 / 0.9)
    assert capped["above_cap"] == 1
    free = _forces(dict(VP, traction_max_kw=200.0), 10.0, 1.0)
    assert free["Ptr"] == pytest.approx(120.5 / 0.9) and free["above_cap"] == 0
    brake = _forces(dict(VP, traction_max_kw=1.0), 10.0, -0.5)          # the cap does not touch braking
    assert brake["Ptr"] == pytest.approx(-0.8 * 44.5) and brake["above_cap"] == 0
    with pytest.raises(ValueError, match="traction_max_kw"):
        _forces(dict(VP, traction_max_kw=None), 10.0)


def test_seconds_above_the_cap_are_counted():
    b = pd.DataFrame({"t": [0.0, 1.0, 2.0], "v": 10.0, "a": [1.0, 0.0, 1.0], "theta": 0.0, "x": 0.0, "y": 0.0,
                      "n": 0.0, "dist_m": 0.0, "stand": 0, "terminus": 0})
    s = energy.add_forces(b, TYPE, dict(VP, traction_max_kw=100.0), CFG)
    assert int(s["above_cap"].sum()) == 2


# ---- VBZ loads ------------------------------------------------------------------------------

def vbz_table():
    names1 = ["Zürich, Bahnhof", "Zürich, Paradeplatz", "Bern, Mitte", "Basel SBB"]
    rows = []
    for seq, name, l8, l10 in zip([1, 2, 3, 4], names1, [10, 12, 14, 7], [20, 22, 24, 17]):
        rows.append(("83", 1, seq, name, 8, 5, l8))
        rows.append(("83", 1, seq, name, 10, 4, l10))
    for seq, name, l8 in zip([1, 2, 3, 4], reversed(names1), [1, 2, 3, 4]):
        rows.append(("83", 2, seq, name, 8, 3, l8))
    rows.append(("83", 1, 1, "Zürich, Bahnhof", 12, 0, 99.0))           # no trips: ignored
    rows.append(("31", 1, 1, "Zürich, Bahnhof", 8, 5, 77.0))            # another line
    return pd.DataFrame(rows, columns=loads.VBZ_COLUMNS)


def test_normalise_and_lcs():
    assert loads.normalise_name("Zürich, Bahnhof-Str. 5") == "zürichbahnhofstr5"
    assert loads.lcs_length(list("abcde"), list("xaczde")) == 4


def test_vbz_loads_matching_hours_and_unmatched_stops():
    route_stops = {"RA": [(0, "a1", "Zürich Bahnhof"), (1, "a2", "Zürich, Paradeplatz"), (2, "a3", "Unknown X"),
                          (3, "a4", "Basel-SBB")],
                   "RB": [(0, "b1", "Basel SBB"), (1, "b2", "Bern Mitte"), (2, "b3", "Zürich Paradeplatz"),
                          (3, "b4", "Zürich Bahnhof")]}
    trips = pd.DataFrame({"route_id": ["RA", "RA", "RA", "RB"], "dep_s": [8 * 3600 + 5, 9 * 3600 + 30, 11 * 3600,
                                                                          8 * 3600 + 7]})
    df, info = loads.vbz_loads(vbz_table(), "83", route_stops, trips)
    assert info["directions"] == {"RA": "1", "RB": "2"}                     # by the longest common subsequence
    assert info["matched"] == 7 and info["total"] == 8
    t = df.set_index(["route", "stop_order", "hour"])
    assert set(df["source"]) == {"vbz"}
    # hour 8: the loads of the direction 1; the unmatched stop takes the load of the previous matched stop
    assert [t.loc[("RA", o, 8), "mean"] for o in range(4)] == [10, 12, 12, 7]
    # hour 9 has no trips in the VBZ table: hours 8 and 10 are equally near, the earlier one is taken
    assert [t.loc[("RA", o, 9), "mean"] for o in range(3)] == [10, 12, 12]
    # hour 11: the nearest hour is 10
    assert [t.loc[("RA", o, 11), "mean"] for o in range(4)] == [20, 22, 22, 17]
    assert [t.loc[("RB", o, 8), "mean"] for o in range(4)] == [1, 2, 3, 4]
    assert t.loc[("RA", 0, 8), "departures"] == 1


def test_vbz_stop_before_the_first_match_has_load_zero():
    route_stops = {"RA": [(0, "a0", "Nowhere"), (1, "a1", "Zürich Bahnhof"), (2, "a2", "Zürich Paradeplatz")]}
    trips = pd.DataFrame({"route_id": ["RA"], "dep_s": [8 * 3600]})
    df, info = loads.vbz_loads(vbz_table(), "83", route_stops, trips)
    assert list(df["mean"]) == [0.0, 10.0, 12.0] and info["matched"] == 2


def test_loads_run_takes_the_vbz_table_without_passenger_events(tmp_path):
    d = tmp_path / "line83"
    d.mkdir()
    pd.DataFrame({"departure_id": ["d1"], "route_id": ["RA"], "dep_s": [8 * 3600]}).to_csv(d / "trips.csv",
                                                                                          index=False)
    pd.DataFrame({"route_id": "RA", "order": [0, 1], "stop_id": ["a1", "a2"], "link_id": ["L1", "L2"],
                  "dist_m": [100.0, 200.0]}).to_csv(d / "stops.csv", index=False)
    vbz_file = tmp_path / "vbz.csv"
    vbz_table().to_csv(vbz_file, index=False)
    cfg = {"line": "83", "line_dir": str(d), "max_events": 0, "vbz_loads_csv": str(vbz_file)}
    sched = {"line_ids": ["L"], "facilities": {"a1": {"name": "Zürich Bahnhof"}, "a2": {"name": "Zürich Paradeplatz"}}}
    out = loads.run(cfg, sched)
    assert list(out["source"]) == ["vbz", "vbz"] and list(out["mean"]) == [10.0, 12.0]
    assert pd.read_csv(d / "loads.csv")["source"].tolist() == ["vbz", "vbz"]
    report = (d / "report.md").read_text(encoding="utf-8")
    assert "source of the loads: vbz" in report and "2 of 2 (100.0 %)" in report


def test_twin_loads_have_source_twin():
    fix = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures_step56")
    from simulator import twin
    ev = twin.read_line_events(os.path.join(fix, "events.xml"), ["L7"])
    assert loads.has_passenger_events(ev) and not loads.has_passenger_events(None)
    trips = pd.DataFrame({"departure_id": ["d1", "d2"], "route_id": ["RA"] * 2, "dep_s": [100, 200]})
    stops = pd.DataFrame({"route_id": ["RA"] * 3, "order": [0, 1, 2], "stop_id": ["S1", "S2", "S3"]})
    assert set(loads.loads_table(ev, trips, stops, 0.5)["source"]) == {"twin"}


def test_schedule_reader_keeps_the_stop_name(tmp_path):
    from simulator import twin
    p = tmp_path / "schedule.xml"
    p.write_text('<transitSchedule><transitStops><stopFacility id="f1" x="1" y="2" name="Mitte, Platz" '
                 'linkRefId="l1"/><stopFacility id="f2" x="3" y="4" linkRefId="l2"/></transitStops>'
                 '</transitSchedule>', encoding="utf-8")
    fac = twin.read_schedule(str(p), "83")["facilities"]
    assert fac["f1"]["name"] == "Mitte, Platz" and fac["f2"]["name"] == ""


# ---- depot returns --------------------------------------------------------------------------

def trip(t0, rows=3):
    return pd.DataFrame({"t": [float(t0 + k) for k in range(rows)], "v": 10.0, "a": 0.0, "theta": 0.0,
                         "x": 300.0, "y": 400.0, "n": 0.0, "terminus": 0})


def test_depot_return_in_a_long_gap_rows_energy_soc_and_km():
    # trips t = 0..2 and 303..305 at (300, 400), 500 m from the depot: runs of 0.5 km at 36 km/h last 50 s each;
    # the gap of 300 s (rows 3..302) exceeds 60 s and 100 s: 50 rows of run, 200 of stay, 50 of run
    s = energy.assemble_block([trip(0), trip(303)], 1.0, CFG)
    assert len(s) == 306
    assert list(s.columns) == energy.BASE_COLUMNS
    assert (s["depot"] == 1).sum() == 200 and (s["depot"].iloc[53:253] == 1).all()
    assert (s["dh_km"] > 0).sum() == 100 and s["dh_km"].sum() == pytest.approx(1.0)
    assert (s["terminus"] == 0).all() and (s["stand"].iloc[3:303] == 1).all()
    assert energy.count_depot_returns(s["depot"]) == 1
    assert s["dist_m"].iloc[-1] == pytest.approx(60.0)
    s["Ptr"] = np.where(s["v"] > 0, 10.0, 0.0)
    # trip rows: P^b = 10 + 5 + 4.8 = 19.8 kW, 6 s: 0.033 kWh over 0.06 km, e_bar = 0.55 kWh/km;
    # each run of 0.5 km takes 0.275 kWh (19.8 kW for 50 s); start and end deadhead 0.275 kWh each
    r = energy.block_energy(s, VP, 10.0, CFG, TYPE)
    pb = r["pb"]
    assert np.allclose(pb[53:253], 0.0)                                   # no auxiliary and no HVAC in the depot
    assert np.allclose(pb[3:53], 19.8) and np.allclose(pb[253:303], 19.8)
    assert r["km"] == pytest.approx(0.06 + 1.0 + 1.0)
    assert r["E_kwh"] == pytest.approx(0.033 + 4 * 0.275)
    # SOC: usable 650 kWh; before the stay 0.275 + 3 * 19.8 / 3600 + 0.275 kWh are gone, the depot (100 kW,
    # efficiency 0.9, 0.025 kWh a second) fills the battery to 1 in 23 s and holds it there
    gone = 0.275 + 3 * 19.8 / 3600 + 0.275
    assert r["soc"][52] == pytest.approx(1.0 - gone / 650.0)
    assert r["soc"][53 + 22] == pytest.approx(1.0) and r["soc"][252] == pytest.approx(1.0)
    assert r["soc"][-1] == pytest.approx(1.0 - (0.275 + 3 * 19.8 / 3600) / 650.0)
    assert r["soc_end"] == pytest.approx(1.0 - gone / 650.0)
    assert r["soc_min"] == pytest.approx(1.0 - gone / 650.0)
    assert r["charge_h"] == pytest.approx(gone / (0.9 * 100.0))
    # without the depot return the same gap is spent at the terminus, with HVAC and aux
    plain = energy.assemble_block([trip(0), trip(303)], 1.0, dict(CFG, depot_return_gap_min=None))
    assert plain["depot"].sum() == 0 and (plain["terminus"].iloc[3:303] == 1).all()


def test_no_depot_return_in_a_short_gap_or_one_shorter_than_the_runs():
    short = energy.assemble_block([trip(0), trip(33)], 1.0, CFG)           # 30 s: below depot_return_gap_min
    assert short["depot"].sum() == 0 and (short["terminus"].iloc[3:33] == 1).all()
    tight = energy.assemble_block([trip(0), trip(93)], 1.0, CFG)           # 90 s: above 60 s, below 2 x 50 s
    assert tight["depot"].sum() == 0 and tight["dh_km"].sum() == 0
    assert energy.count_depot_returns([0, 1, 1, 0, 1, 0]) == 2
    assert energy.count_depot_returns([1, 1, 0]) == 1


def test_depot_columns_reach_the_blockseries_and_blocks_km(tmp_path):
    s = energy.assemble_block([trip(0), trip(303)], 1.0, CFG)
    series = energy.add_forces(s, TYPE, VP, CFG)
    assert list(series.columns) == energy.SERIES_COLUMNS
    assert int(series["depot"].sum()) == 200 and series["dh_km"].sum() == pytest.approx(1.0)


# ---- --set and --tag ------------------------------------------------------------------------

def _paths(tmp_path):
    p = tmp_path / "paths.yaml"
    d = str(tmp_path).replace("\\", "/")
    p.write_text("twin_data: '%s'\nout_dir: '%s'\n" % (d, d), encoding="utf-8")
    return str(p)


def test_set_values_are_yaml_scalars():
    got = config.parse_overrides(["hvac_standing=false", "soc_min=0.3", "depot_return_gap_min=45", "line=70",
                                  "terminus_charge_kw={83: 50}"])
    assert got == {"hvac_standing": False, "soc_min": 0.3, "depot_return_gap_min": 45, "line": 70,
                   "terminus_charge_kw": {83: 50}}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        config.parse_overrides(["nokey"])


def test_set_overrides_sim_yaml_and_unknown_key_is_an_error(tmp_path):
    cfg = config.load("83", paths_yaml=_paths(tmp_path), overrides={"hvac_standing": False, "soc_min": 0.3})
    assert cfg["hvac_standing"] is False and cfg["soc_min"] == 0.3 and cfg["deadhead_detour"] == 1.3
    assert cfg["overrides"] == {"hvac_standing": False, "soc_min": 0.3}
    with pytest.raises(KeyError, match="no_such_key"):
        config.load("83", paths_yaml=_paths(tmp_path), overrides={"no_such_key": 1})


def test_tag_folder_and_fallback_to_the_untagged_outputs(tmp_path):
    cfg = config.load("83", paths_yaml=_paths(tmp_path), tag="nohvac")
    assert cfg["line_dir"] == os.path.join(cfg["out_dir"], "line83_nohvac") and os.path.isdir(cfg["line_dir"])
    assert cfg["base_line_dir"] == os.path.join(cfg["out_dir"], "line83")
    os.makedirs(cfg["base_line_dir"], exist_ok=True)
    with open(os.path.join(cfg["base_line_dir"], "blocks.csv"), "w") as f:
        f.write("x\n")
    assert config.in_path(cfg, "blocks.csv") == os.path.join(cfg["base_line_dir"], "blocks.csv")
    with open(os.path.join(cfg["line_dir"], "blocks.csv"), "w") as f:
        f.write("y\n")
    assert config.in_path(cfg, "blocks.csv") == os.path.join(cfg["line_dir"], "blocks.csv")
    assert config.in_path(cfg, "none.csv") == os.path.join(cfg["line_dir"], "none.csv")
    untagged = config.load("83", paths_yaml=_paths(tmp_path))
    assert untagged["line_dir"] == untagged["base_line_dir"]


def test_cli_passes_set_and_tag_and_reports_them(tmp_path, monkeypatch):
    from simulator import __main__ as cli
    from simulator import loads as loads_mod
    monkeypatch.setattr(config, "PATHS_YAML", _paths(tmp_path))
    seen = {}
    monkeypatch.setattr(loads_mod, "run", lambda cfg: seen.update(cfg=cfg))
    assert cli.main(["loads", "--line", "83", "--set", "hvac_standing=false", "--set", "soc_min=0.3",
                     "--tag", "x"]) == 0
    cfg = seen["cfg"]
    assert cfg["hvac_standing"] is False and cfg["soc_min"] == 0.3 and cfg["line_dir"].endswith("line83_x")
    text = open(os.path.join(cfg["line_dir"], "report.md"), encoding="utf-8").read()
    assert "tag: x" in text and "hvac_standing = False" in text and "soc_min = 0.3" in text


# ---- check57 --------------------------------------------------------------------------------

def test_check57_has_the_new_quantities_with_the_load_source(tmp_path):
    from simulator import damage
    lw = damage.laws()
    key = lw.type_key(lw.types_for_line("83")[0])
    rows = []
    for k, b in enumerate("abc"):
        rows.append(dict(block=b, type=key, week=3, km=100.0, dmu_cyc=1e-4, dmu_cal=1e-5, wear_steer_mm=1.0,
                         wear_drive1_mm=1.0, wear_drive2_mm=1.0, inv_D=1e-7, inv_dTmax=10.0 * (k + 1),
                         e_kwh_per_km=1.5, soc_min=0.3, flagged=0, max_load=20.0 + 10 * k, depot_returns=k,
                         s_above_cap=5.0 * k))
    tab = compare.check_table(pd.DataFrame(rows), "83", np.nan, lw, "vbz")
    get = lambda q: tab[tab["quantity"] == q].iloc[0]
    assert get("max_hourly_load")["median"] == 30.0 and get("max_hourly_load")["p10"] == pytest.approx(22.0)
    assert get("max_hourly_load")["note"] == "vbz"
    assert get("depot_returns")["median"] == 1.0 and get("depot_returns")["p90"] == pytest.approx(1.8)
    assert get("s_above_cap")["median"] == 5.0
    assert get("inv_dTmax")["median"] == 20.0 and get("inv_dTmax")["p90"] == pytest.approx(28.0)
    compare.write_md(tab, "83", str(tmp_path / "c.md"), (3,))
    md = (tmp_path / "c.md").read_text(encoding="utf-8")
    assert "largest hourly load (passengers) (source: vbz)" in md and "depot returns" in md
    assert "seconds above the traction cap" in md and "junction-temperature swing" in md
