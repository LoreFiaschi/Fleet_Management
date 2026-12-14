"""Tests of steps 1 to 3 on the synthetic files in fixtures/ (no data of the twin)."""
import gzip
import math
import os
import shutil
import sys

import pandas as pd
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import blocks, config, segments, times, twin  # noqa: E402
from simulator.__main__ import main  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

try:
    import zstandard
except ImportError:  # pragma: no cover
    zstandard = None


def _gz(src, dst):
    with open(src, "rb") as f, gzip.open(dst, "wb") as g:
        g.write(f.read())


def _zst(src, dst):
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(zstandard.ZstdCompressor().compress(f.read()))


def make_twin(base, events_format):
    scen = os.path.join(base, "twin", "zurich_scenario")
    os.makedirs(os.path.join(scen, "simulation_output"))
    _gz(os.path.join(FIX, "network.xml"), os.path.join(scen, "zurich_network.xml.gz"))
    _gz(os.path.join(FIX, "schedule.xml"), os.path.join(scen, "zurich_transit_schedule.xml.gz"))
    ev = os.path.join(scen, "simulation_output")
    if events_format == "zst":
        _zst(os.path.join(FIX, "events.xml"), os.path.join(ev, "output_events.xml.zst"))
    else:
        _gz(os.path.join(FIX, "events.xml"), os.path.join(ev, "output_events.xml.gz"))
    return os.path.join(base, "twin")


@pytest.fixture(params=["gz"] + (["zst"] if zstandard else []))
def cfg(tmp_path, request):
    twin_dir = make_twin(str(tmp_path), request.param)
    paths = tmp_path / "paths.local.yaml"
    paths.write_text(yaml.safe_dump({"twin_data": twin_dir, "out_dir": str(tmp_path / "out")}))
    sim = tmp_path / "sim.yaml"
    sim.write_text(yaml.safe_dump({"line": "7", "terminus_radius_m": 400, "min_layover_s": 300}))
    return config.load(sim_yaml=str(sim), paths_yaml=str(paths))


# ---------------------------------------------------------------------------- config

def test_config_missing_file_names_template(tmp_path):
    sim = tmp_path / "sim.yaml"
    sim.write_text("line: '7'\n")
    with pytest.raises(FileNotFoundError, match="paths.local.yaml.example"):
        config.load(sim_yaml=str(sim), paths_yaml=str(tmp_path / "none.yaml"))


def test_config_missing_key_names_template(tmp_path):
    sim = tmp_path / "sim.yaml"
    sim.write_text("line: '7'\n")
    p = tmp_path / "p.yaml"
    p.write_text("twin_data: x\n")
    with pytest.raises(KeyError, match="out_dir.*paths.local.yaml.example"):
        config.load(sim_yaml=str(sim), paths_yaml=str(p))


def test_config_keys_and_line_dir(cfg):
    assert cfg["line"] == "7"
    assert cfg["line_dir"] == os.path.join(cfg["out_dir"], "line7")
    assert os.path.isdir(cfg["line_dir"])
    assert cfg["terminus_radius_m"] == 400


def test_committed_sim_yaml_has_the_spec_parameters():
    sim = yaml.safe_load(open(config.SIM_YAML, encoding="utf-8"))
    steps_1_4 = {"line": "83", "terminus_radius_m": 400, "min_layover_s": 300, "bus_length_m": 12.0,
                   "accel": 1.1, "accel_profile": {"kmh": [0, 25, 40, 50], "mps2": [1.1, 1.1, 0.7, 0.5]},
                   "decel": 1.3, "emergency_decel": 7.0, "sigma": 0.5, "min_dwell_s": 4,
                   "signal_cycle_s": 60, "signal_yellow_s": 3, "signal_red_max_s": 30, "signal_red_default_s": 15,
                   "congestion_min_length_m": 30, "congestion_min_traversals": 10, "congestion_rel": 0.2,
                   "congestion_abs_s": 5, "seed": 1, "time_to_teleport_s": 900,
                   "fcd_period_s": 1, "min_speed_mps": 0.5}
    assert {k: sim[k] for k in steps_1_4} == steps_1_4      # the keys of steps 5 and 6 are tested in test_step_5_6.py


# ---------------------------------------------------------------------------- readers

def test_parse_hms():
    assert twin.parse_hms("08:30:15") == 30615
    assert twin.parse_hms("25:00:00") == 90000
    assert twin.parse_hms(None) is None


def test_read_network(cfg):
    nodes, links = twin.read_network(twin.network_path(cfg))
    assert len(nodes) == 10 and len(links) == 9
    assert nodes["n1"] == (1000.0, 0.0, 410.0)
    assert nodes["n4"][2] is None
    assert links["l3"]["permlanes"] == 0.5 and links["l3"]["length"] == 500.0


def test_read_schedule_filters_line_and_mode(cfg):
    s = twin.read_schedule(twin.schedule_path(cfg), "7")
    assert s["line_ids"] == ["L7"]
    assert sorted(s["routes"]) == ["R1", "R2"]          # the tram route and line 8 are out
    assert len(s["departures"]) == 6
    assert s["routes"]["R1"]["profile"][1] == ("fM1", 180, 210)
    assert s["routes"]["R2"]["links"] == ["l5", "l6", "l7", "l8"]
    assert len(s["facilities"]) == 7
    assert s["facilities"]["fM2"]["link"] == "l6"


def test_events_reader_keeps_only_line_vehicles(cfg):
    sched = twin.line_data(cfg)
    ev = twin.read_line_events(twin.events_path(cfg), sched["line_ids"])
    assert ev["n_events"] == 68
    assert ev["n_line_events"] == 60
    assert sorted(ev["deps"]) == ["R1_08:00:00", "R1_08:30:00", "R2_08:20:00", "R2_08:50:00", "R2_09:30:00"]
    d = ev["deps"]["R1_08:00:00"]
    assert d["arrivals"][-1] == ("fB1", 29280.0)
    assert d["links"] == [("l2", 28820.0, 28935.0), ("l3", 28935.0, 29000.0)]


def test_events_reader_max_events(cfg):
    sched = twin.line_data(cfg)
    ev = twin.read_line_events(twin.events_path(cfg), sched["line_ids"], max_events=10)
    assert ev["n_events"] == 10
    assert list(ev["deps"]) == ["R1_08:00:00"]


@pytest.mark.skipif(shutil.which("zstd") is None or zstandard is None, reason="needs zstd and zstandard")
def test_events_reader_zstd_subprocess(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "zstandard", None)   # forces the fallback through `zstd -dc`
    sched = twin.line_data(cfg)
    path = twin.events_path(cfg)
    if not path.endswith(".zst"):
        pytest.skip("fixture without .zst")
    ev = twin.read_line_events(path, sched["line_ids"])
    assert ev["n_events"] == 68 and len(ev["deps"]) == 5


# ---------------------------------------------------------------------------- step 2

def test_segments_grades_and_stop_distances(cfg):
    sched = twin.line_data(cfg)
    nodes, links = twin.read_network(twin.network_path(cfg))
    seg, stops, counts = segments.build(sched, nodes, links)
    assert list(seg.columns) == segments.SEGMENT_COLUMNS
    assert list(stops.columns) == segments.STOP_COLUMNS
    g = seg.set_index(["route_id", "link_id"])
    assert g.loc[("R1", "l1"), "grade"] == pytest.approx(0.01)
    assert g.loc[("R1", "l2"), "grade"] == pytest.approx(-5 / 800)
    assert g.loc[("R1", "l3"), "grade"] == 0
    # n4 has no height and is the end of the route: it takes the height of the nearest node with one (n3: 405)
    assert g.loc[("R1", "l4"), "z_to"] == 405 and g.loc[("R1", "l4"), "grade"] == 0
    assert g.loc[("R1", "l4"), "z_missing"] == 1
    assert g.loc[("R1", "l1"), "z_missing"] == 0
    assert g.loc[("R2", "l5"), "grade"] == pytest.approx(0.01)
    assert g.loc[("R2", "l6"), "grade"] == pytest.approx(-0.005)
    assert g.loc[("R2", "l8"), "grade"] == pytest.approx(0.01)
    assert g.loc[("R1", "l1"), "lanes"] == 2 and g.loc[("R1", "l3"), "lanes"] == 1   # permlanes 0.5 -> 1
    assert g.loc[("R1", "l2"), "freespeed_mps"] == 8 and g.loc[("R1", "l2"), "speed_factor"] == 1.0
    # link attributes: l4 speedFactor 0.5 (7 -> 3.5) and traffic_light true; l5 factor 1.2 (10 -> 12), light false
    assert g.loc[("R1", "l4"), "freespeed_mps"] == 3.5 and g.loc[("R1", "l4"), "speed_factor"] == 0.5
    assert g.loc[("R2", "l5"), "freespeed_mps"] == pytest.approx(12.0)
    assert list(g.loc[[("R1", "l1"), ("R1", "l2"), ("R1", "l4"), ("R2", "l5")], "traffic_light"]) == [False, False, True, False]
    assert links["l4"]["freespeed"] == 7 and links["l1"]["speed_factor"] == 1.0
    assert list(seg[seg.route_id == "R1"]["order"]) == [0, 1, 2, 3]
    s = stops.set_index(["route_id", "stop_id"])
    assert s.loc[("R1", "fA1"), "dist_m"] == 1000
    assert s.loc[("R1", "fM1"), "dist_m"] == 1800
    assert s.loc[("R1", "fB1"), "dist_m"] == 3000
    assert s.loc[("R2", "fB2"), "dist_m"] == 600
    assert s.loc[("R2", "fM2"), "dist_m"] == 1000
    assert s.loc[("R2", "fA2"), "dist_m"] == 2400
    assert s.loc[("R1", "fM1"), "arr_offset_s"] == 180 and s.loc[("R1", "fM1"), "dep_offset_s"] == 210
    assert counts["routes"] == 2 and counts["rows with an interpolated height at an end node"] == 1
    assert counts["links absent from the network (skipped)"] == 0
    # share: l4 (700 m) of the 2700 + 3 * ... route length (R1: 3000 m, R2: 2400 m)
    key = "share of route length with an interpolated height (links with an interpolated end node)"
    assert counts[key] == "%.4f" % (700 / 5400)
    assert counts["longest interpolated stretch (m, consecutive such links of one route)"] == "700.0"


def _synthetic_route(heights, lengths):
    n = len(lengths)
    nodes = {"n%d" % i: (float(i), 0.0, heights[i]) for i in range(n + 1)}
    links = {"k%d" % i: {"from": "n%d" % i, "to": "n%d" % (i + 1), "length": float(lengths[i]), "freespeed": 5.0,
                         "permlanes": 1.0, "modes": "bus"} for i in range(n)}
    sched = {"routes": {"R": {"links": ["k%d" % i for i in range(n)], "profile": []}}, "facilities": {}}
    return sched, nodes, links


def test_height_interpolation_gap_in_the_middle_and_at_the_start():
    # node positions along the route: 0, 100, 200, 400, 500, 600 m
    sched, nodes, links = _synthetic_route([None, 10.0, None, None, 30.0, 34.0], [100, 100, 200, 100, 100])
    seg, _, counts = segments.build(sched, nodes, links)
    # n0 (start): nearest known is n1 -> 10; n2 at 200 m: 10 + 20 * 100/400 = 15; n3 at 400 m: 10 + 20 * 300/400 = 25
    assert list(seg["z_from"]) == pytest.approx([10, 10, 15, 25, 30])
    assert list(seg["z_to"]) == pytest.approx([10, 15, 25, 30, 34])
    assert list(seg["grade"]) == pytest.approx([0.0, 0.05, 0.05, 0.05, 0.04])
    assert list(seg["z_missing"]) == [1, 1, 1, 1, 0]
    assert counts["share of route length with an interpolated height (links with an interpolated end node)"] == "%.4f" % (500 / 600)
    assert counts["longest interpolated stretch (m, consecutive such links of one route)"] == "500.0"


def test_height_interpolation_gap_at_the_end_and_no_gap():
    sched, nodes, links = _synthetic_route([5.0, 7.0, None], [100, 300])
    seg, _, counts = segments.build(sched, nodes, links)
    assert list(seg["z_to"]) == pytest.approx([7.0, 7.0])            # the end node takes the nearest height
    assert list(seg["grade"]) == pytest.approx([0.02, 0.0])
    sched, nodes, links = _synthetic_route([1.0, 2.0, 4.0], [100, 100])
    seg, _, counts = segments.build(sched, nodes, links)
    assert list(seg["z_missing"]) == [0, 0]
    assert counts["longest interpolated stretch (m, consecutive such links of one route)"] == "0.0"


def test_stop_on_a_link_visited_twice_follows_the_route():
    sched = {"routes": {"R": {"links": ["a", "b", "a", "c"], "profile": [("s1", 0, 0), ("sb", 30, 30), ("s2", 60, 60)]}},
             "facilities": {"s1": {"x": 0, "y": 0, "link": "a"}, "sb": {"x": 0, "y": 0, "link": "b"},
                            "s2": {"x": 0, "y": 0, "link": "a"}}}
    nodes = {"n": (0.0, 0.0, 0.0)}
    links = {k: {"from": "n", "to": "n", "length": 10.0, "freespeed": 5.0, "permlanes": 1.0, "modes": "bus"}
             for k in "abc"}
    _, stops, _ = segments.build(sched, nodes, links)
    assert list(stops["dist_m"]) == [10.0, 20.0, 30.0]


# ---------------------------------------------------------------------------- step 1

def test_terminus_clustering_radius():
    pts = {"fA1": (0, 0), "fA2": (0, 100), "fB1": (4000, 0), "fB2": (4000, 100)}
    lab = blocks.cluster_termini(pts, 400)
    assert lab["fA1"] == lab["fA2"] and lab["fB1"] == lab["fB2"] and lab["fA1"] != lab["fB1"]
    assert len(set(lab.values())) == 2
    assert len(set(blocks.cluster_termini(pts, 50).values())) == 4          # radius below the 100 m gap
    chain = {"a": (0, 0), "b": (300, 0), "c": (600, 0)}                       # single linkage chains a-b-c
    assert len(set(blocks.cluster_termini(chain, 400).values())) == 1


def test_trips_use_events_and_fall_back_to_schedule(cfg):
    sched = twin.line_data(cfg)
    ev = twin.read_line_events(twin.events_path(cfg), sched["line_ids"])
    trips, c = blocks.build_trips(sched, ev)
    t = trips.set_index("departure_id")
    assert list(trips.columns) == blocks.TRIP_COLUMNS
    assert len(trips) == 6
    assert (t.loc["R1_08:00:00", "dep_s"], t.loc["R1_08:00:00", "arr_s"]) == (28800.0, 29280.0)
    assert t.loc["R1_08:30:00", "dep_s"] == 30300.0 and t.loc["R1_08:30:00", "dep_source"] == "events"
    # no events: scheduled departure, plus the arrival offset (8 min) of the last stop
    assert (t.loc["R1_09:00:00", "dep_s"], t.loc["R1_09:00:00", "arr_s"]) == (32400, 32880)
    assert t.loc["R1_09:00:00", "dep_source"] == "schedule" and t.loc["R1_09:00:00", "arr_source"] == "schedule"
    assert t.loc["R1_08:00:00", "first_stop"] == "fA1" and t.loc["R1_08:00:00", "last_stop"] == "fB1"
    assert c == {"dep_from_events": 5, "arr_from_events": 5}


def test_blocks_hand_built_chaining(cfg):
    rep = blocks.run(cfg)
    b = pd.read_csv(os.path.join(cfg["line_dir"], "blocks.csv"))
    assert list(b.columns) == blocks.BLOCK_COLUMNS
    assert rep["buses"] == 2 and rep["max_concurrent"] == 2 and rep["termini"] == 2
    by_bus = {k: list(g["departure_id"]) for k, g in b.groupby("bus")}
    assert by_bus == {1: ["R1_08:00:00", "R2_08:20:00", "R1_09:00:00", "R2_09:30:00"],
                      2: ["R1_08:30:00", "R2_08:50:00"]}
    assert list(b[b.bus == 1]["order"]) == [0, 1, 2, 3]
    lay = b.set_index("departure_id")["layover_before_s"]
    assert math.isnan(lay["R1_08:00:00"]) and math.isnan(lay["R1_08:30:00"])
    assert lay["R2_08:20:00"] == 720 and lay["R2_08:50:00"] == 1020
    assert lay["R1_09:00:00"] == 1920 and lay["R2_09:30:00"] == 1380
    tt = b.set_index("departure_id")
    assert tt.loc["R1_08:00:00", "from_terminus"] != tt.loc["R1_08:00:00", "to_terminus"]
    assert tt.loc["R2_08:20:00", "from_terminus"] == tt.loc["R1_08:00:00", "to_terminus"]
    trips = pd.read_csv(os.path.join(cfg["line_dir"], "trips.csv"))
    assert list(trips.columns) == blocks.TRIP_COLUMNS
    assert "buses: 2" in open(os.path.join(cfg["line_dir"], "report.md"), encoding="utf-8").read()


def test_blocks_layover_blocks_reuse(cfg):
    """With a layover of 1 h, no bus is ready again in time except through the later trips."""
    cfg["min_layover_s"] = 3600
    blocks.run(cfg)
    b = pd.read_csv(os.path.join(cfg["line_dir"], "blocks.csv"))
    # d1 arrives 29280 (ready 32880): e1 (30000) needs a new bus; d2 (30300) a third; ...
    assert b["bus"].nunique() > 2


def test_blocks_without_events(cfg):
    cfg["max_events"] = 0
    rep = blocks.run(cfg)
    trips = pd.read_csv(os.path.join(cfg["line_dir"], "trips.csv"))
    assert set(trips["dep_source"]) == {"schedule"}
    assert rep["trips"] == 6


# ---------------------------------------------------------------------------- step 3

def test_step3_times(cfg):
    segments.run(cfg)
    times.run(cfg)
    d = cfg["line_dir"]
    lt = pd.read_csv(os.path.join(d, "link_times.csv"))
    assert list(lt.columns) == times.LINK_COLUMNS
    assert len(lt) == 10
    row = lt[(lt.departure_id == "R1_08:00:00") & (lt.link_id == "l2")].iloc[0]
    assert (row["order"], row["t_enter_s"], row["t_leave_s"]) == (1, 28820, 28935)
    row = lt[(lt.departure_id == "R2_09:30:00") & (lt.link_id == "l7")].iloc[0]
    assert (row["order"], row["t_enter_s"], row["t_leave_s"]) == (2, 34400, 34480)
    assert set(lt.link_id) == {"l2", "l3", "l6", "l7"}           # first and last links have no pair
    dw = pd.read_csv(os.path.join(d, "dwell_times.csv"))
    assert list(dw.columns) == times.DWELL_COLUMNS
    assert len(dw) == 10
    r = dw[(dw.departure_id == "R1_08:00:00") & (dw.stop_id == "fM1")].iloc[0]
    assert (r["t_arrive_s"], r["t_depart_s"]) == (28900, 28930)
    assert not ((dw.departure_id == "R1_08:00:00") & (dw.stop_id == "fB1")).any()   # arrival only
    hr = pd.read_csv(os.path.join(d, "link_hour_times.csv"))
    assert list(hr.columns) == times.HOUR_COLUMNS
    h = hr.set_index(["link_id", "hour"])
    assert len(hr) == 6
    # l2 and l6 hold a stop with a dwell of 30 s: driving time = time on the link - 30 s
    # l2: link 115, 95 -> median 105; driving 85, 65 -> 75
    assert (h.loc[("l2", 8), "n"], h.loc[("l2", 8), "median_drive_s"], h.loc[("l2", 8), "median_link_s"],
            h.loc[("l2", 8), "freeflow_s"]) == (2, 75, 105, 100)
    assert (h.loc[("l3", 8), "n"], h.loc[("l3", 8), "median_drive_s"], h.loc[("l3", 8), "median_link_s"],
            h.loc[("l3", 8), "freeflow_s"]) == (2, 75, 75, 100)                      # no stop: the two agree
    assert (h.loc[("l6", 8), "n"], h.loc[("l6", 8), "median_drive_s"], h.loc[("l6", 8), "median_link_s"],
            h.loc[("l6", 8), "freeflow_s"]) == (2, 80, 110, 50)
    assert (h.loc[("l6", 9), "n"], h.loc[("l6", 9), "median_drive_s"], h.loc[("l6", 9), "median_link_s"]) == (1, 70, 100)
    assert (h.loc[("l7", 8), "n"], h.loc[("l7", 8), "median_drive_s"], h.loc[("l7", 9), "n"]) == (2, 80, 1)
    assert lt.set_index(["departure_id", "link_id"]).loc[("R1_08:00:00", "l2"), "dwell_s"] == 30
    rep = open(os.path.join(d, "report.md"), encoding="utf-8").read()
    assert "no entry event for the first link" in rep


def test_driving_time_is_link_time_minus_dwell_at_the_stops_on_the_link():
    events = {"deps": {"d": {
        "route_id": "R", "links": [("a", 0.0, 100.0), ("b", 100.0, 160.0), ("a", 200.0, 250.0)],
        "arrivals": [("fa", 70.0), ("fb", 120.0), ("fa", 210.0)],
        "departs": [("fa", 90.0), ("fb", 130.0), ("fa", 215.0)]}}}
    facilities = {"fa": {"link": "a"}, "fb": {"link": "b"}, "fz": {"link": "z"}}
    links, _ = times.link_rows(events, {"R": {"links": ["a", "b", "a"]}}, facilities)
    assert list(links["dwell_s"]) == [20.0, 10.0, 5.0]               # per traversal, only the stops on that link
    seg = pd.DataFrame({"link_id": ["a", "b"], "length_m": [100.0, 60.0], "freespeed_mps": [10.0, 10.0]})
    h = times.hour_rows(links, seg).set_index("link_id")
    assert h.loc["a", "n"] == 2
    assert h.loc["a", "median_link_s"] == 75.0                        # 100 and 50
    assert h.loc["a", "median_drive_s"] == 62.5                       # 80 and 45
    assert h.loc["b", "median_drive_s"] == 50.0 and h.loc["b", "median_link_s"] == 60.0

def test_step3_needs_segments(cfg):
    with pytest.raises(FileNotFoundError, match="step 2"):
        times.run(cfg)


def test_events_cache_is_reused_and_keyed(cfg):
    sched = twin.line_data(cfg)
    a = twin.load_line_events(cfg, sched["line_ids"])
    assert os.path.isfile(os.path.join(cfg["line_dir"], twin.EVENTS_CACHE))
    b = twin.load_line_events(cfg, sched["line_ids"])
    assert a == b
    cfg["max_events"] = 10
    c = twin.load_line_events(cfg, sched["line_ids"])
    assert c["n_events"] == 10


# ---------------------------------------------------------------------------- command line

def test_main_runs_steps_and_report(tmp_path, monkeypatch):
    twin_dir = make_twin(str(tmp_path), "zst" if zstandard else "gz")
    p = tmp_path / "paths.local.yaml"
    p.write_text(yaml.safe_dump({"twin_data": twin_dir, "out_dir": str(tmp_path / "out")}))
    monkeypatch.setattr(config, "PATHS_YAML", str(p))
    for step in ("blocks", "segments", "times"):
        assert main([step, "--line", "7"]) == 0
    rep = open(os.path.join(str(tmp_path / "out"), "line7", "report.md"), encoding="utf-8").read()
    for title in ("## Step 1: blocks", "## Step 2: segments", "## Step 3: travel and dwell times"):
        assert rep.count(title) == 1
    assert main(["segments", "--line", "7"]) == 0                     # a section is replaced, not repeated
    rep = open(os.path.join(str(tmp_path / "out"), "line7", "report.md"), encoding="utf-8").read()
    assert rep.count("## Step 2: segments") == 1
