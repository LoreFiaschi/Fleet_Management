"""Tests of step 4 (SUMO). Synthetic files only (fixtures_step4/ and a toy network written by the tests)."""

import gzip
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from simulator import config
from simulator import sumo_build as sb
from simulator import sumo_run as sr

FIX = Path(__file__).parent / "fixtures_step4"

with open(config.SIM_YAML, "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)
CFG["line"] = "T"


@pytest.fixture
def line_dir(tmp_path):
    d = tmp_path / "lineT"
    d.mkdir()
    for f in FIX.glob("*.csv"):
        shutil.copy(f, d / f.name)
    return d


def _sumo_cfg():
    return dict(CFG)


def _delay(line_dir):
    inp = sb.read_inputs(line_dir)
    return inp, sb.twin_extra_delay(inp["link_times"], inp["dwell_times"], inp["trips"], inp["stops"],
                                    inp["segments"])


# ---- plain XML --------------------------------------------------------------------------

def test_nodes_edges_connections(line_dir):
    inp = sb.read_inputs(line_dir)
    seg = inp["segments"]
    out = line_dir / "sumo"
    out.mkdir()
    assert sb.write_nodes(seg, out / "nodes.nod.xml", {"n1"}) == 5
    assert sb.write_edges(seg, {"L1": 7.5}, out / "edges.edg.xml") == 4
    n_con = sb.write_connections(seg, out / "connections.con.xml")

    nodes = {n.get("id"): n for n in ET.parse(out / "nodes.nod.xml").getroot().findall("node")}
    assert float(nodes["n0"].get("z")) == 400.0 and float(nodes["n1"].get("z")) == 410.0
    assert float(nodes["n4"].get("z")) == 404.5
    assert nodes["n1"].get("type") == "traffic_light"            # the node of a light is marked
    assert all(n.get("type") is None for k, n in nodes.items() if k != "n1")

    edges = {e.get("id"): e for e in ET.parse(out / "edges.edg.xml").getroot().findall("edge")}
    assert set(edges) == {"L1", "L2", "L3", "L4"}
    assert edges["L1"].get("allow") == "bus" and edges["L1"].get("from") == "n0"
    assert float(edges["L4"].get("length")) == 8.0
    assert float(edges["L1"].get("speed")) == 7.5                # a given speed
    assert float(edges["L2"].get("speed")) == pytest.approx(13.89)   # else the free speed

    # consecutive pairs: L1-L2 (both routes, once), L2-L3, L2-L4
    cons = [(c.get("from"), c.get("to")) for c in ET.parse(out / "connections.con.xml").getroot()]
    assert n_con == 3
    assert sorted(cons) == [("L1", "L2"), ("L2", "L3"), ("L2", "L4")]


def test_stops_on_rounded_net_lane(line_dir, tmp_path):
    """The CSV length has three decimals, the net lane length is rounded to two: endPos stays on the lane."""
    inp = sb.read_inputs(line_dir)
    seg = inp["segments"].copy()
    seg["length_m"] = seg["length_m"].astype(float)
    seg.loc[seg["link_id"].astype(str) == "L1", "length_m"] = 28.331
    net = tmp_path / "net.net.xml"
    net.write_text('<net><edge id=":j0" function="internal"><lane id=":j0_0" length="5.00"/></edge>'
                   '<edge id="L1"><lane id="L1_0" length="28.33"/></edge>'
                   '<edge id="L2"><lane id="L2_0" length="400.00"/></edge>'
                   '<edge id="L3"><lane id="L3_0" length="300.00"/></edge>'
                   '<edge id="L4"><lane id="L4_0" length="8.00"/></edge></net>', encoding="utf-8")
    lanes = sb.read_lane_lengths(net)
    assert ":j0_0" not in lanes and lanes["L1_0"] == 28.33
    out = tmp_path / "stops.add.xml"
    sb.write_stops(inp["stops"], seg, 12.0, out, lanes)
    bs = {b.get("id"): b for b in ET.parse(out).getroot()}
    s1 = bs["bs_S1_L1"]
    assert float(s1.get("endPos")) <= 28.33 and abs(float(s1.get("endPos")) - 28.32) < 1e-9
    assert abs(float(s1.get("startPos")) - 16.32) < 1e-9
    for b in bs.values():
        assert float(b.get("endPos")) <= lanes[b.get("lane")]
        assert 0.0 <= float(b.get("startPos")) < float(b.get("endPos"))


def test_stops_placement(line_dir):
    inp = sb.read_inputs(line_dir)
    out = line_dir / "sumo"
    out.mkdir()
    assert sb.write_stops(inp["stops"], inp["segments"], 12.0, out / "stops.add.xml") == 3
    bs = {b.get("id"): b for b in ET.parse(out / "stops.add.xml").getroot()}
    s1 = bs["bs_S1_L1"]
    assert s1.get("lane") == "L1_0" and float(s1.get("endPos")) == 500.0 and float(s1.get("startPos")) == 488.0
    s3 = bs["bs_S3_L4"]   # edge of 8 m, shorter than the bus
    assert float(s3.get("startPos")) == 0.0 and float(s3.get("endPos")) == 8.0


# ---- extra delay, red time, remainder, speed ----------------------------------------------

def test_extra_delay_of_a_link(line_dir):
    """Hand values. Free-flow time of a 500 m link at 13.89 m/s: 500 / 13.89 = 35.9971 s.
    L1: driving times 60 - 20 (dwell at S1), 60 - 30 (dwell), 62: mean 44.
    L2: 55, 55, 60: mean 56.667.  L3: 50 - 10 (dwell at S2), 50: mean 45.  L4 (8 m at 8.33 m/s): 15."""
    _, delay = _delay(line_dir)
    d = dict(zip(delay["link_id"], delay["delta_s"]))
    n = dict(zip(delay["link_id"], delay["n"]))
    ff = 500 / 13.89
    assert d["L1"] == pytest.approx(44 - ff) and n["L1"] == 3
    assert d["L2"] == pytest.approx(170 / 3 - ff) and n["L2"] == 3
    assert d["L3"] == pytest.approx(45 - ff) and n["L3"] == 2
    assert d["L4"] == pytest.approx(15 - 8 / 8.33) and n["L4"] == 1
    assert d["L1"] == pytest.approx(8.003, abs=1e-3) and d["L2"] == pytest.approx(20.670, abs=1e-3)


def test_extra_delay_is_at_least_zero(line_dir):
    inp = sb.read_inputs(line_dir)
    lt = inp["link_times"].copy()
    lt["t_leave_s"] = lt["t_enter_s"] + 0.5        # faster than the free-flow time
    delay = sb.twin_extra_delay(lt, inp["dwell_times"], inp["trips"], inp["stops"], inp["segments"])
    assert (delay["delta_s"] == 0.0).all()


def test_red_time_and_cap():
    # delta 4, C 60: R = sqrt(2 * 60 * 4) = sqrt(480) = 21.909
    assert sb.red_time(4.0, 60, 30) == pytest.approx(21.9089, abs=1e-4)
    # delta 8: sqrt(960) = 30.98 is above the cap 30
    assert sb.red_time(8.0, 60, 30) == 30.0
    assert sb.red_time(0.0, 60, 30) == 0.0


def _plan(line_dir, cfg=CFG, drop_delay=()):
    inp, delay = _delay(line_dir)
    delay = delay[~delay["link_id"].isin(drop_delay)]
    return inp, sb.edge_plan(inp["segments"], delay, cfg, inp["link_hour_times"]).set_index("link_id")


def test_lights_only_at_marked_links(line_dir):
    """L2 and L4 are marked. L1 (delay 8.0 s) and L3 (9.0 s) have a large delay and no mark: no light.
    R of L2 and L4: sqrt(120 * 20.67) = 49.8 and sqrt(120 * 14.04) = 41.0, both capped at 30."""
    inp, plan = _plan(line_dir)
    assert list(plan["light"]) == [False, True, False, True]
    assert plan.loc["L2", "red_s"] == 30.0 and plan.loc["L4", "red_s"] == 30.0
    assert plan.loc["L1", "red_s"] == 0.0 and plan.loc["L3", "red_s"] == 0.0
    assert sb.light_nodes(plan.reset_index()) == {"n2": 30.0, "n4": 30.0}


def test_red_below_the_cap_and_default_without_traversals(line_dir):
    inp, delay = _delay(line_dir)
    d = delay.copy()
    d.loc[d["link_id"] == "L2", "delta_s"] = 4.0                 # R = 21.909
    plan = sb.edge_plan(inp["segments"], d[d["link_id"] != "L4"], CFG, inp["link_hour_times"]).set_index("link_id")
    assert plan.loc["L2", "red_s"] == pytest.approx(21.9089, abs=1e-4)
    assert plan.loc["L4", "light"] and plan.loc["L4", "red_s"] == 15.0          # signal_red_default_s
    assert sb.light_nodes(plan.reset_index()) == {"n2": pytest.approx(21.9089, abs=1e-4), "n4": 15.0}


def test_edges_keep_the_free_speed(line_dir):
    inp, plan = _plan(line_dir)
    assert list(plan["free_speed"]) == pytest.approx([13.89, 13.89, 13.89, 8.33])
    out = line_dir / "sumo"
    out.mkdir()
    sb.write_edges(inp["segments"], dict(zip(plan.index, plan["free_speed"])), out / "edges.edg.xml")
    edges = {e.get("id"): float(e.get("speed")) for e in ET.parse(out / "edges.edg.xml").getroot()}
    assert edges["L1"] == pytest.approx(13.89) and edges["L4"] == pytest.approx(8.33)


def test_congested_link_hours(line_dir):
    """Free-flow time of 500 m at 13.89 m/s: 35.997 s; limits 1.2 x = 43.197 s and + 5 = 40.997 s.
    L1 h1 (n 12, median 60) and h2 (n 10, median 62) qualify: 500 / 60 = 8.333 and 500 / 62 = 8.065 m/s.
    L1 h3: 3 traversals only. L2 has a light. L3 h1 (50 s) qualifies: 10 m/s; L3 h2 (40 s) is below 43.197.
    L4 is 8 m long (and has a light)."""
    inp, plan = _plan(line_dir)
    cong = sb.congested_hours(inp["link_hour_times"], inp["segments"], plan.reset_index(), CFG)
    got = {(r.link_id, r.hour): r.speed_mps for r in cong.itertuples(index=False)}
    assert set(got) == {("L1", 1), ("L1", 2), ("L3", 1)}
    assert got[("L1", 1)] == pytest.approx(500 / 60) and got[("L1", 2)] == pytest.approx(500 / 62)
    assert got[("L3", 1)] == pytest.approx(10.0)
    assert list(plan["lowered"]) == [True, False, True, False] and plan["congested_hours"].sum() == 3


def test_congestion_thresholds_and_floor(line_dir):
    inp, plan = _plan(line_dir)
    seg = inp["segments"]
    h = pd.DataFrame({"link_id": ["L1", "L1", "L3"], "hour": [1, 2, 1], "n": [10, 9, 10],
                      "median_drive_s": [43.0, 1000.0, 41.5]})
    # 43 s: below 1.2 x 35.997; 9 traversals: too few; 41.5 s: above free-flow + 5 but below 1.2 x
    assert len(sb.congested_hours(h, seg, plan.reset_index(), CFG)) == 0
    h["median_drive_s"] = [44.0, 1000.0, 41.5]
    assert list(sb.congested_hours(h, seg, plan.reset_index(), CFG)["link_id"]) == ["L1"]
    # 1000 s would give 0.5 m/s: the floor
    h["n"] = 10
    cong = sb.congested_hours(h, seg, plan.reset_index(), CFG)
    assert cong.loc[cong["hour"] == 2, "speed_mps"].iloc[0] == 0.5
    # a larger absolute margin drops the 44 s link-hour (44 < 35.997 + 10)
    assert 44.0 not in list(sb.congested_hours(h, seg, plan.reset_index(), dict(CFG, congestion_abs_s=10))["median_drive_s"])


def test_speed_signs_file(line_dir):
    inp, plan = _plan(line_dir)
    cong = sb.congested_hours(inp["link_hour_times"], inp["segments"], plan.reset_index(), CFG)
    out = line_dir / "sumo"
    out.mkdir()
    assert sb.write_speeds(plan.reset_index(), cong, out / "speeds.add.xml") == 2
    vss = {v.get("id"): v for v in ET.parse(out / "speeds.add.xml").getroot()}
    assert vss["vss_L1"].get("lanes") == "L1_0"
    steps = [(float(s.get("time")), float(s.get("speed"))) for s in vss["vss_L1"]]
    assert [t for t, _ in steps] == [3600.0, 7200.0, 10800.0]       # hours 1 and 2 follow each other, then free
    assert steps[0][1] == pytest.approx(500 / 60, abs=1e-4) and steps[1][1] == pytest.approx(500 / 62, abs=1e-4)
    assert steps[2][1] == pytest.approx(13.89)
    steps3 = [(float(s.get("time")), float(s.get("speed"))) for s in vss["vss_L3"]]
    assert [t for t, _ in steps3] == [3600.0, 7200.0] and steps3[1][1] == pytest.approx(13.89)


def test_tllogic_has_green_yellow_red(line_dir, tmp_path):
    inp, plan = _plan(line_dir)
    tl_links = {"n2": ["L2", "L9"], "n4": ["L4"]}
    path = tmp_path / "tls.tll.xml"
    assert sb.write_tllogic(tl_links, plan.reset_index(), CFG, path) == 2
    logics = {t.get("id"): t for t in ET.parse(path).getroot()}
    ph = [(float(p.get("duration")), p.get("state")) for p in logics["n2"].findall("phase")]
    # C 60, R 30, Y 3: green 27, yellow 3, red 30; the link L9 of the node is not a light link
    assert ph == [(27.0, "gg"), (3.0, "yg"), (30.0, "rg")]
    assert [(float(p.get("duration")), p.get("state")) for p in logics["n4"].findall("phase")] == \
        [(27.0, "g"), (3.0, "y"), (30.0, "r")]
    assert sum(d for d, _ in ph) == 60.0


def test_light_shared_by_links_takes_the_largest_red():
    seg = pd.DataFrame({"route_id": ["R", "R", "Q", "Q"], "order": [0, 1, 0, 1],
                        "link_id": ["A", "B", "C", "B"], "length_m": [400.0] * 4, "freespeed_mps": [13.89] * 4,
                        "traffic_light": [True, False, True, False], "to_node": ["m", "k", "m", "k"]})
    delay = pd.DataFrame({"link_id": ["A", "C"], "n": [1, 1], "delta_s": [4.0, 8.0]})
    plan = sb.edge_plan(seg, delay, CFG)
    assert sb.light_nodes(plan) == {"m": 30.0}                    # R of A is 21.9, R of C is 30


# ---- stops, vehicle type ------------------------------------------------------------------

def test_stops_carry_until_and_min_dwell(line_dir):
    inp = sb.read_inputs(line_dir)
    out = line_dir / "sumo"
    out.mkdir()
    counts = sb.write_routes(inp["trips"], inp["segments"], inp["stops"], inp["dwell_times"], CFG,
                             out / "routes.rou.xml")
    assert counts["vehicles"] == 3
    root = ET.parse(out / "routes.rou.xml").getroot()
    veh = {v.get("id"): v for v in root.findall("vehicle")}
    assert [float(veh[k].get("depart")) for k in ("d1", "d2", "d3")] == [3600.0, 3900.0, 7300.0]
    for v in veh.values():
        for s in v.findall("stop"):
            assert float(s.get("duration")) == 4.0                 # min_dwell_s
    # until = the twin's departure time from the stop; none where the twin has none (d3: no dwell times at all)
    assert [s.get("until") for s in veh["d1"].findall("stop")] == ["3660.00", None]
    assert [s.get("until") for s in veh["d2"].findall("stop")] == ["3970.00", None]
    assert [s.get("until") for s in veh["d3"].findall("stop")] == [None, None]
    assert counts["stops_with_until"] == 2 and counts["stops_without_until"] == 4


def test_connections_from_every_lane():
    pairs = [("A", "B"), ("B", "C"), ("C", "D")]
    cons = sb.lane_connections(pairs, {"A": 1, "B": 2, "C": 1, "D": 3})
    assert cons == [("A", "B", 0, 0), ("B", "C", 0, 0), ("B", "C", 1, 0), ("C", "D", 0, 0)]
    assert sb.lane_connections([("X", "Y")], {"X": 3, "Y": 2}) == [("X", "Y", 0, 0), ("X", "Y", 1, 1), ("X", "Y", 2, 1)]


def test_written_connections_use_lane_counts(line_dir):
    inp = sb.read_inputs(line_dir)
    seg = inp["segments"].copy()
    seg.loc[seg["link_id"] == "L2", "lanes"] = 2          # L1 (one lane) -> L2 (two lanes) -> L3, L4 (one lane)
    out = line_dir / "sumo"
    out.mkdir()
    assert sb.write_connections(seg, out / "connections.con.xml") == 3
    cons = sorted((c.get("from"), c.get("to"), c.get("fromLane"), c.get("toLane"))
                  for c in ET.parse(out / "connections.con.xml").getroot())
    assert cons == [("L1", "L2", "0", "0"), ("L2", "L3", "0", "0"), ("L2", "L3", "1", "0"),
                    ("L2", "L4", "0", "0"), ("L2", "L4", "1", "0")]


def test_teleport_option_is_passed(tmp_path, monkeypatch):
    seen = []

    class R:
        returncode, stdout, stderr = 0, "Teleports: 2 (Jam: 2, Wrong Lane: 0)\n", "Warning: x\n"

    monkeypatch.setattr(sr.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or R())
    warnings, text = sr.run_sumo("sumo", tmp_path, 100, 1.0, 1, 600)
    cmd = seen[0]
    assert cmd[cmd.index("--time-to-teleport") + 1] == "600"
    assert "--duration-log.statistics" in cmd
    assert warnings == ["Warning: x"] and sr.parse_teleports(text) == 2


def test_parse_teleports_and_skipped_stops():
    text = ("Statistics (avg of 12):\n Teleports: 5 (Jam: 3, Wrong Lane: 2)\n Vehicles: 12\n")
    assert sr.parse_teleports(text) == 5
    assert sr.parse_teleports("Vehicles: 12\n") == 0
    w = ["Warning: Vehicle 'a' skips stop on lane 'L1_0' with ending time 3.", "Warning: Teleporting vehicle 'b'",
         "Warning: Vehicle 'c' aborts stop at busStop 'bs'."]
    assert sr.count_skipped_stops(w) == 2


def test_mean_depart_delay(tmp_path):
    p = tmp_path / "tripinfo.xml"
    p.write_text('<tripinfos><tripinfo id="a" departDelay="2.0"/><tripinfo id="b" departDelay="4.0"/></tripinfos>')
    assert sr.mean_depart_delay(p) == 3.0


def test_vtype_constant_and_profile():
    vt = ET.fromstring(sb.vtype_line(CFG, False))
    assert vt.get("vClass") == "bus" and float(vt.get("length")) == 12.0
    assert float(vt.get("accel")) == 1.1 and float(vt.get("decel")) == 1.3
    assert float(vt.get("emergencyDecel")) == 7.0 and float(vt.get("sigma")) == 0.5
    assert vt.get("speedTable") is None and vt.get("desAccelProfile") is None
    vp = ET.fromstring(sb.vtype_line(CFG, True))
    assert [round(float(x), 3) for x in vp.get("speedTable").split()] == [0.0, 6.944, 11.111, 13.889]
    assert [float(x) for x in vp.get("desAccelProfile").split()] == [1.1, 1.1, 0.7, 0.5]


def test_accel_profile_only_for_sumo_1_23_and_later():
    assert not sb.accel_profile_supported((1, 22))     # Euler
    assert sb.accel_profile_supported((1, 23)) and sb.accel_profile_supported((1, 29))
    assert not sb.accel_profile_supported(None)


def test_stop_plan(line_dir):
    inp = sb.read_inputs(line_dir)
    plan = sb.stop_plan(inp["trips"], inp["stops"], inp["dwell_times"])
    # the last stop of a trip has no until (the twin's departure from it is the layover)
    assert plan["d1"] == [("S1", "L1", 3660.0), ("S2", "L3", None)]
    assert plan["d2"] == [("S1", "L1", 3970.0), ("S3", "L4", None)]
    assert plan["d3"] == [("S1", "L1", None), ("S2", "L3", None)]


# ---- checks on SUMO output ------------------------------------------------------------------

def test_signal_stops_are_counted_outside_bus_stop_time():
    plan = pd.DataFrame({"link_id": ["A", "B"], "length_m": [400.0, 400.0], "light": [True, False]})
    rows = []
    for t in range(0, 12):   # bus v1: halts 5 s at 395 m of A, outside a stop interval [0, 3)
        rows.append(("v1", float(t), 0.0 if 3 <= t < 8 else 5.0, 0.0, "A", 395.0 if 3 <= t < 8 else 300.0))
    for t in range(0, 6):    # bus v2: halts at 395 m of A, but the halt is its stop [0, 6)
        rows.append(("v2", float(t), 0.0, 0.0, "A", 395.0))
    for t in range(0, 6):    # bus v3: halts on B, which has no light
        rows.append(("v3", float(t), 0.0, 0.0, "B", 395.0))
    for t in range(0, 6):    # bus v4: halts on A far from the stop line
        rows.append(("v4", float(t), 0.0, 0.0, "A", 100.0))
    fcd = pd.DataFrame(rows, columns=["vehicle", "t", "speed", "acceleration", "edge", "pos"])
    stopinfo = pd.DataFrame([("v2", "bs", 0.0, 6.0)], columns=["vehicle", "bus_stop", "started", "ended"])
    assert dict(sr.signal_stops(fcd, stopinfo, plan)) == {"v1": 1}


# ---- full run ------------------------------------------------------------------------------

def _toy(line_dir):
    """Toy line: edges A, B, C of 400 m in a row, a light at the end of A (the twin marks A with traffic_light;
    its driving time is 40 s against a free-flow time of 28.8 s), stops S1 at the end of B and S2 at the end
    of C, two buses departing at 0 and 30 s. The twin leaves bus d1 at S1 at 300 s, long after it arrives.
    B is congested in hour 0 (10 traversals, median driving time 50 s: a speed of 8 m/s)."""
    seg = []
    xs = [0.0, 400.0, 800.0, 1200.0]
    zs = [0.0, 4.0, 4.0, 4.0]
    for i, link in enumerate("ABC"):
        seg.append(("R", i, link, 400.0, 13.89, 1.0, link == "A", 1, "n%d" % i, "n%d" % (i + 1), xs[i], 0.0, zs[i],
                    xs[i + 1], 0.0, zs[i + 1], (zs[i + 1] - zs[i]) / 400.0, False))
    pd.DataFrame(seg, columns=["route_id", "order", "link_id", "length_m", "freespeed_mps", "speed_factor", "traffic_light", "lanes",
                               "from_node", "to_node", "x_from", "y_from", "z_from", "x_to", "y_to", "z_to", "grade",
                               "z_missing"]).to_csv(line_dir / "segments.csv", index=False)
    pd.DataFrame([("R", 1, "S1", "B", 800.0, 70, 80), ("R", 2, "S2", "C", 1200.0, 130, 140)],
                 columns=["route_id", "order", "stop_id", "link_id", "dist_m", "arr_offset_s",
                          "dep_offset_s"]).to_csv(line_dir / "stops.csv", index=False)
    pd.DataFrame([("d1", "R", "S1", "S2", 0.0, 400.0, "events", "events"),
                  ("d2", "R", "S1", "S2", 30.0, 450.0, "events", "events")],
                 columns=["departure_id", "route_id", "first_stop", "last_stop", "dep_s", "arr_s", "dep_source",
                          "arr_source"]).to_csv(line_dir / "trips.csv", index=False)
    lt = []
    for dep, t0 in (("d1", 0.0), ("d2", 30.0)):
        lt.append((dep, "R", 0, "A", t0, t0 + 40.0))
        lt.append((dep, "R", 1, "B", t0 + 40.0, t0 + 40.0 + 400 / 13.89))
        lt.append((dep, "R", 2, "C", t0 + 120.0, t0 + 120.0 + 400 / 13.89))
    pd.DataFrame(lt, columns=["departure_id", "route_id", "order", "link_id", "t_enter_s",
                              "t_leave_s"]).to_csv(line_dir / "link_times.csv", index=False)
    pd.DataFrame([("A", 0, 10, 40.0, 40.0, 28.8), ("B", 0, 10, 50.0, 50.0, 28.8), ("C", 0, 3, 40.0, 40.0, 28.8)],
                 columns=["link_id", "hour", "n", "median_drive_s", "median_link_s", "freeflow_s"]).to_csv(
        line_dir / "link_hour_times.csv", index=False)
    pd.DataFrame([("d1", "S1", 70.0, 300.0), ("d1", "S2", 380.0, 400.0), ("d2", "S2", 440.0, 450.0)],
                 columns=["departure_id", "stop_id", "t_arrive_s", "t_depart_s"]).to_csv(
        line_dir / "dwell_times.csv", index=False)


def test_full_run_toy(line_dir):
    cfg = _sumo_cfg()
    cfg["n_seeds"] = 2
    if sr.find_binary("sumo", cfg) is None or sr.find_binary("netconvert", cfg) is None:
        pytest.skip("SUMO not installed")
    _toy(line_dir)
    cfg["line_dir"] = line_dir
    cfg["twin_data"] = "unused"
    cfg["out_dir"] = line_dir.parent
    (line_dir / "report.md").write_text("# Report\n", encoding="utf-8")

    res = sr.run_step4(cfg)

    sumo = line_dir / "sumo"
    for name in ("nodes.nod.xml", "edges.edg.xml", "connections.con.xml", "net.net.xml", "routes.rou.xml",
                 "stops.add.xml", "tls.tll.xml", "seed1/net.net.xml", "seed1/fcd.xml.gz",
                 "seed2/net.net.xml", "seed2/tls.tll.xml", "seed2/fcd.xml.gz", "seed2/stops_out.xml"):
        assert (sumo / name).is_file(), name
    assert not (sumo / "seed3").exists() and res["seeds"] == 2
    assert (sumo / "speeds.add.xml").is_file()
    assert res["unfinished"] == 0 and res["lights"] == 1 and res["congested_link_hours"] == 1

    # the light: one program, the bus routes still pass its node
    net = ET.parse(sumo / "net.net.xml").getroot()
    logics = net.findall("tlLogic")
    assert len(logics) == 1 and logics[0].get("id") == "n1"
    assert [float(p.get("duration")) for p in logics[0].findall("phase")] == [27.0, 3.0, 30.0]
    assert any(c.get("from") == "A" and c.get("to") == "B" and c.get("tl") == "n1" for c in net.findall("connection"))

    # each seed has its own light offset, drawn from the seed (one light: the first draw of the generator)
    for sd in (1, 2):
        lg = ET.parse(sumo / ("seed%d" % sd) / "net.net.xml").getroot().findall("tlLogic")
        assert len(lg) == 1 and int(float(lg[0].get("offset"))) == int(np.random.default_rng(sd).integers(0, 60))

    # the variable speed sign of B: 400 / 50 = 8 m/s in hour 0, then the free speed
    vss = ET.parse(sumo / "speeds.add.xml").getroot().findall("variableSpeedSign")
    assert [v.get("id") for v in vss] == ["vss_B"]
    assert [(float(s.get("time")), round(float(s.get("speed")), 3)) for s in vss[0]] == [(0.0, 8.0), (3600.0, 13.89)]

    # floating car data: speed, acceleration, slope
    with gzip.open(sumo / "seed1" / "fcd.xml.gz", "rt", encoding="utf-8") as f:
        text = f.read(200000)
    part = text[text.index("<vehicle"):text.index("<vehicle") + 400]
    for attr in ("speed=", "acceleration=", "slope=", "z=", "lane=", "pos="):
        assert attr in part, attr

    # a bus is held at the stop: d1 stays until the twin's departure time 300 s, d2 leaves after min_dwell_s
    info = sr.parse_stopinfo(sumo / "seed1" / "stops_out.xml")
    s1 = info[info["bus_stop"] == "bs_S1_B"].set_index("vehicle")
    assert s1.loc["d1", "ended"] - s1.loc["d1", "started"] > CFG["min_dwell_s"] + 10
    assert s1.loc["d1", "ended"] == pytest.approx(300.0, abs=1.5)
    assert s1.loc["d2", "ended"] - s1.loc["d2", "started"] < 3 * CFG["min_dwell_s"] + 100   # waits behind d1 only

    # a bus halts before the light: seen in the floating car data and counted by the check
    fcd = sr.parse_fcd(sumo / "seed1" / "fcd.xml.gz")
    # on B the sign holds the buses below the free speed (up to the speed factor of the bus), not on C
    assert fcd.loc[fcd["edge"] == "B", "speed"].max() < 11.0
    assert fcd.loc[fcd["edge"] == "C", "speed"].max() > fcd.loc[fcd["edge"] == "B", "speed"].max()
    at_light = fcd[(fcd["edge"] == "A") & (fcd["pos"] > 370.0) & (fcd["speed"] < 0.1)]
    assert len(at_light) >= 2
    check = pd.read_csv(line_dir / "check.csv")
    assert list(check.columns) == ["departure_id", "route_id", "dep_s", "arr_twin_s", "arr_sumo_s", "diff_s",
                                   "diff_share", "finished", "signal_stops", "seed"]
    assert len(check) == 4 and sorted(check["seed"]) == [1, 1, 2, 2]     # 2 trips x 2 seeds
    assert check["finished"].all() and check["arr_sumo_s"].notna().all()
    assert check["signal_stops"].sum() >= 1
    assert fcd["acceleration"].notna().all() and fcd["acceleration"].max() > 0.0

    md = (line_dir / "check.md").read_text(encoding="utf-8")
    assert "## Pooled over 2 seeds" in md and "## Seed 1" in md and "## Seed 2" in md
    for word in ("Late departures", "Traffic lights: 1", "Signal stops per trip", "Acceleration quantiles",
                 "Congested link-hours", "Edges with a lowered speed", "did not finish", "SUMO warnings"):
        assert word in md, word
    assert "Step 4" in (line_dir / "report.md").read_text(encoding="utf-8")


# ---- a tagged run reads the earlier outputs from the untagged line folder ---------------------

def test_tagged_step_4_build_reads_the_untagged_folder(tmp_path, line_dir):
    paths = tmp_path / "paths.yaml"
    paths.write_text("twin_data: '%s'\nout_dir: '%s'\n" % (tmp_path.as_posix(), tmp_path.as_posix()), encoding="utf-8")
    base = tmp_path / "lineT"                                   # the fixture folder holds the outputs of steps 1 to 3
    cfg = config.load("T", paths_yaml=str(paths), tag="x", overrides={"signal_red_max_s": 25})
    assert Path(cfg["line_dir"]) == tmp_path / "lineT_x" and cfg["signal_red_max_s"] == 25
    assert not (Path(cfg["line_dir"]) / "trips.csv").exists()
    inp = sb.read_inputs(cfg["line_dir"], cfg)                  # falls back to lineT for every file
    assert set(inp) == {"trips", "segments", "stops", "link_times", "dwell_times", "link_hour_times"}
    assert len(inp["trips"]) > 0
    # a file present in the tagged folder wins
    pd.read_csv(base / "trips.csv").head(1).to_csv(Path(cfg["line_dir"]) / "trips.csv", index=False)
    assert len(sb.read_inputs(cfg["line_dir"], cfg)["trips"]) == 1
    (Path(cfg["line_dir"]) / "trips.csv").unlink()
    netconvert = sr.find_binary("netconvert", cfg) or str(tmp_path / "no_netconvert")
    try:
        sb.build_static(cfg["line_dir"], cfg, netconvert)
    except (RuntimeError, OSError):
        pass                                                    # without SUMO the build stops at netconvert
    tagged_sumo = Path(cfg["line_dir"]) / "sumo"
    for name in ("nodes.nod.xml", "edges.edg.xml", "connections.con.xml"):
        assert (tagged_sumo / name).is_file(), name             # every write goes to the tagged folder
    assert not (base / "sumo").exists()
    # step 3 reads segments.csv the same way
    from simulator import times
    assert Path(config.in_path(cfg, "segments.csv")) == base / "segments.csv"
    assert times.config.in_path is config.in_path
