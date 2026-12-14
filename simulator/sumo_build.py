"""Step 4, build part: SUMO plain XML, traffic lights, routes, bus stops and variable speed signs.

Reads only the CSV outputs of steps 1 to 3 in the line folder. Writes under <line_dir>/sumo.
Uses features of SUMO 1.22: plain XML nodes (type traffic_light), edges and connections, a tllogic
file for netconvert, busStop additionals, vehicles with stops (duration, until). The speed-dependent
acceleration of the vehicle type (speedTable, desAccelProfile) is written only for SUMO 1.23 and later
(see accel_profile_supported).
"""

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pandas as pd

from . import config

MIN_STOP_LENGTH_M = 0.1  # shortest bus stop that SUMO accepts
LANE_MARGIN_M = 0.01     # a bus stop ends this far before the end of its lane in the net
MIN_EDGE_SPEED_MPS = 1.0  # lowest free speed written to an edge (the twin has links with a lower one)
ACCEL_PROFILE_FROM = (1, 23)   # first SUMO version with speedTable and desAccelProfile for the Krauss model


def read_inputs(line_dir, cfg=None):
    """The CSV outputs of steps 1 to 3. With `cfg`, a file missing in a tagged line folder is read from line<L>."""
    line_dir = Path(line_dir)
    names = ["trips", "segments", "stops", "link_times", "dwell_times", "link_hour_times"]
    out = {}
    for name in names:
        path = config.in_path(cfg, name + ".csv") if cfg is not None else line_dir / (name + ".csv")
        out[name] = pd.read_csv(path, dtype={
            "departure_id": str, "route_id": str, "link_id": str, "stop_id": str,
            "from_node": str, "to_node": str, "first_stop": str, "last_stop": str})
    return out


def _q(value):
    return quoteattr(str(value))


def _write(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def link_table(segments):
    """One row per link used by the line, in order of first use."""
    seg = segments.sort_values(["route_id", "order"], kind="stable")
    return seg.drop_duplicates("link_id").reset_index(drop=True)


def route_edges(segments):
    """Dict route_id -> list of link ids in route order."""
    out = {}
    for route_id, g in segments.sort_values("order", kind="stable").groupby("route_id", sort=False):
        out[str(route_id)] = [str(x) for x in g["link_id"]]
    return out


# ---- extra delay, red time, congested link-hours ---------------------------------------------

def twin_extra_delay(link_times, dwell_times, trips, stops, segments):
    """DataFrame (link_id, n, delta_s): per link with twin traversals, the mean over its traversals of
    the twin driving time minus the free-flow time length / free speed, and at least 0.

    The twin driving time of a traversal is the time on the link minus the dwell time of the departure at
    the stops that lie on that link (a stop is served before the bus leaves its link)."""
    d = dwell_times.copy()
    d["dwell"] = (d["t_depart_s"] - d["t_arrive_s"]).clip(lower=0.0)
    d = d.merge(trips[["departure_id", "route_id"]], on="departure_id")
    d = d.merge(stops[["route_id", "stop_id", "link_id"]], on=["route_id", "stop_id"])
    dl = d.groupby(["departure_id", "link_id"], as_index=False)["dwell"].sum()
    lt = link_times.merge(dl, on=["departure_id", "link_id"], how="left")
    lt["dwell"] = lt["dwell"].fillna(0.0)
    links = link_table(segments)[["link_id", "length_m", "freespeed_mps"]]
    lt = lt.merge(links, on="link_id", how="inner")
    lt["extra"] = lt["t_leave_s"] - lt["t_enter_s"] - lt["dwell"] - lt["length_m"] / lt["freespeed_mps"]
    g = lt.groupby("link_id", sort=False)["extra"]
    out = pd.DataFrame({"link_id": [str(k) for k in g.mean().index], "n": g.size().to_numpy(),
                        "delta_s": g.mean().clip(lower=0.0).to_numpy()})
    return out.reset_index(drop=True)


def red_time(delta, cycle_s, red_max_s):
    """R = min(sqrt(2 C delta), R_max): the mean wait of a bus arriving at random in a cycle C with red R
    is R^2 / (2 C)."""
    return float(min(np.sqrt(2.0 * cycle_s * delta), red_max_s))


def congested_hours(hours, segments, plan, cfg):
    """DataFrame (link_id, hour, n, median_drive_s, freeflow_s, speed_mps): the congested link-hours.

    A link-hour is congested when the link has no light, is at least congestion_min_length_m long, has at
    least congestion_min_traversals twin traversals in that hour, and its median twin driving time t
    exceeds both (1 + congestion_rel) x its free-flow time and its free-flow time + congestion_abs_s. The
    speed of the variable speed sign for that hour is max(length / t, min_speed_mps). The free-flow time is
    length / free speed (segments.csv, the speed factor included)."""
    cols = ["link_id", "hour", "n", "median_drive_s", "freeflow_s", "speed_mps"]
    if hours is None or len(hours) == 0:
        return pd.DataFrame(columns=cols)
    lmin = float(cfg["congestion_min_length_m"])
    nmin = int(cfg["congestion_min_traversals"])
    rel, ab = float(cfg["congestion_rel"]), float(cfg["congestion_abs_s"])
    vmin = float(cfg["min_speed_mps"])
    info = {}
    for r in link_table(segments).itertuples(index=False):
        info[str(r.link_id)] = (float(r.length_m), float(r.length_m) / float(r.freespeed_mps))
    lit = set(plan.loc[plan["light"], "link_id"])
    rows = []
    for r in hours.itertuples(index=False):
        lid = str(r.link_id)
        if lid not in info or lid in lit:
            continue
        length, ff = info[lid]
        t = float(r.median_drive_s)
        if length < lmin or int(r.n) < nmin:
            continue
        if t > (1.0 + rel) * ff and t > ff + ab:
            rows.append((lid, int(r.hour), int(r.n), t, ff, float(max(length / t, vmin))))
    return pd.DataFrame(rows, columns=cols)


def edge_plan(segments, delay, cfg, hours=None):
    """DataFrame, one row per link of the network: link_id, to_node, length_m, free_speed, delta_s (NaN
    without twin traversals), light (the twin marks the link with traffic_light: a light at its end node),
    red_s (R of the link, 0 without a light), congested_hours (number of congested link-hours of the link),
    lowered (the link has a congested hour). `hours` is link_hour_times.csv."""
    cycle, rmax = float(cfg["signal_cycle_s"]), float(cfg["signal_red_max_s"])
    rdef = float(cfg["signal_red_default_s"])
    dmap = dict(zip(delay["link_id"], delay["delta_s"]))
    has_flag = "traffic_light" in segments.columns
    rows = []
    for r in link_table(segments).itertuples(index=False):
        fs = max(float(r.freespeed_mps), MIN_EDGE_SPEED_MPS)
        delta = float(dmap.get(str(r.link_id), np.nan))
        light = bool(r.traffic_light) if has_flag else False
        if not light:
            red = 0.0
        elif np.isnan(delta):
            red = rdef
        else:
            red = red_time(delta, cycle, rmax)
        rows.append((str(r.link_id), str(r.to_node), float(r.length_m), fs, delta, light, red))
    plan = pd.DataFrame(rows, columns=["link_id", "to_node", "length_m", "free_speed", "delta_s", "light",
                                       "red_s"])
    cong = congested_hours(hours, segments, plan, cfg)
    cnt = cong.groupby("link_id").size() if len(cong) else pd.Series(dtype=int)
    plan["congested_hours"] = [int(cnt.get(l, 0)) for l in plan["link_id"]]
    plan["lowered"] = plan["congested_hours"] > 0
    return plan


def light_nodes(plan):
    """Dict node -> red time: the largest R of the light links that end at the node."""
    out = {}
    for r in plan[plan["light"]].itertuples(index=False):
        out[r.to_node] = max(out.get(r.to_node, 0.0), r.red_s)
    return out


# ---- plain XML ----------------------------------------------------------------------------

def write_nodes(segments, path, lights=()):
    """nodes.nod.xml; the nodes in `lights` get type traffic_light."""
    lights = set(lights)
    nodes = {}
    for r in segments.itertuples(index=False):
        for nid, x, y, z in ((r.from_node, r.x_from, r.y_from, r.z_from),
                             (r.to_node, r.x_to, r.y_to, r.z_to)):
            if nid not in nodes:
                nodes[nid] = (x, y, z)
    lines = ["<nodes>"]
    for nid, (x, y, z) in nodes.items():
        zz = 0.0 if pd.isna(z) else float(z)
        typ = ' type="traffic_light"' if nid in lights else ""
        lines.append('    <node id=%s x="%.3f" y="%.3f" z="%.3f"%s/>' % (_q(nid), x, y, zz, typ))
    lines.append("</nodes>")
    _write(path, lines)
    return len(nodes)


def write_edges(segments, speeds, path):
    """edges.edg.xml; speeds: dict link_id -> speed of the edge (the free speed)."""
    links = link_table(segments)
    lines = ["<edges>"]
    for r in links.itertuples(index=False):
        speed = speeds.get(str(r.link_id), max(float(r.freespeed_mps), MIN_EDGE_SPEED_MPS))
        lines.append('    <edge id=%s from=%s to=%s numLanes="%d" speed="%.4f" length="%.3f" allow="bus"/>'
                     % (_q(r.link_id), _q(r.from_node), _q(r.to_node), max(int(r.lanes), 1),
                        speed, float(r.length_m)))
    lines.append("</edges>")
    _write(path, lines)
    return len(links)


def write_speeds(plan, cong, path):
    """speeds.add.xml: one variable speed sign per link with congested link-hours. The sign sets the
    congested speed from the start of the hour and the free speed again when the next hour is not
    congested; the edge itself has the free speed. Returns the number of signs."""
    free = dict(zip(plan["link_id"], plan["free_speed"]))
    lines = ["<additional>"]
    n = 0
    for lid, g in cong.groupby("link_id", sort=False):
        hrs = dict(zip(g["hour"], g["speed_mps"]))
        steps = []
        for h in sorted(hrs):
            steps.append((h * 3600, hrs[h]))
            if (h + 1) not in hrs:
                steps.append(((h + 1) * 3600, free[lid]))
        lines.append('    <variableSpeedSign id=%s lanes=%s>' % (_q("vss_" + lid), _q(lid + "_0")))
        for t, v in steps:
            lines.append('        <step time="%d" speed="%.4f"/>' % (t, v))
        lines.append("    </variableSpeedSign>")
        n += 1
    lines.append("</additional>")
    _write(path, lines)
    return n


def connection_pairs(segments):
    """Ordered unique pairs (from link, to link) of consecutive links of any route."""
    pairs = []
    seen = set()
    for edges in route_edges(segments).values():
        for a, b in zip(edges[:-1], edges[1:]):
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
    return pairs


def lane_connections(pairs, lanes):
    """List of (from link, to link, from lane, to lane): from every lane i of the first link to lane
    min(i, n - 1) of the second, n its number of lanes. lanes: dict link id -> number of lanes."""
    out = []
    for a, b in pairs:
        na, nb = max(int(lanes.get(a, 1)), 1), max(int(lanes.get(b, 1)), 1)
        for i in range(na):
            out.append((a, b, i, min(i, nb - 1)))
    return out


def write_connections(segments, path):
    """connections.con.xml; returns the number of pairs of consecutive links."""
    pairs = connection_pairs(segments)
    links = link_table(segments)
    lanes = dict(zip(links["link_id"].astype(str), links["lanes"]))
    lines = ["<connections>"]
    for a, b, i, j in lane_connections(pairs, lanes):
        lines.append('    <connection from=%s to=%s fromLane="%d" toLane="%d"/>' % (_q(a), _q(b), i, j))
    lines.append("</connections>")
    _write(path, lines)
    return len(pairs)


# ---- traffic light programs ------------------------------------------------------------------

def read_tl_links(net_path):
    """Dict tl id -> list of the from-edges of its links, by link index, read from net.net.xml."""
    out = {}
    for _, el in ET.iterparse(str(net_path), events=("end",)):
        if el.tag == "connection" and el.get("tl") is not None and not el.get("from", ":").startswith(":"):
            out.setdefault(el.get("tl"), {})[int(el.get("linkIndex"))] = el.get("from")
    return {tl: [m[i] for i in sorted(m)] for tl, m in out.items()}


def write_tllogic(tl_links, plan, cfg, path):
    """tls.tll.xml: one fixed-time program per light that netconvert built (read_tl_links).

    Three phases in the order green (C - R - Y), yellow (Y), red (R): the links of the light edges that
    end at the node (R: the largest R of its light edges) show the colour, the other links of the node stay
    green. The offset of each light is drawn from the seed. Lowercase green: a bus yields to a conflicting
    one as at any junction. Returns the number of programs."""
    cycle = int(round(float(cfg["signal_cycle_s"])))
    yellow = float(cfg["signal_yellow_s"])
    red_of = light_nodes(plan)
    qual = {}
    for r in plan[plan["light"]].itertuples(index=False):
        qual.setdefault(r.to_node, set()).add(r.link_id)
    rng = np.random.default_rng(int(cfg["seed"]))
    lines = ["<tlLogics>"]
    n = 0
    for tl, froms in tl_links.items():
        red = red_of.get(tl, 0.0)
        offset = int(rng.integers(0, cycle))
        lit = [e in qual.get(tl, ()) for e in froms]
        st_green = "g" * len(froms)
        st_yellow = "".join("y" if x else "g" for x in lit)
        st_red = "".join("r" if x else "g" for x in lit)
        lines.append('    <tlLogic id=%s type="static" programID="0" offset="%d">' % (_q(tl), offset))
        lines.append('        <phase duration="%.1f" state="%s"/>' % (cycle - red - yellow, st_green))
        lines.append('        <phase duration="%.1f" state="%s"/>' % (yellow, st_yellow))
        lines.append('        <phase duration="%.1f" state="%s"/>' % (red, st_red))
        lines.append("    </tlLogic>")
        n += 1
    lines.append("</tlLogics>")
    _write(path, lines)
    return n


# ---- stops and routes ---------------------------------------------------------------------

def bus_stop_ids(stops):
    """Dict (route_id, stop_id) -> bus stop id. One bus stop per (stop facility, link)."""
    ids = {}
    for r in stops.itertuples(index=False):
        ids[(str(r.route_id), str(r.stop_id))] = "bs_%s_%s" % (r.stop_id, r.link_id)
    return ids


def read_lane_lengths(net_path):
    """Dict lane id -> length in metres, read from net.net.xml (non-internal lanes only).
    netconvert rounds these lengths to two decimals."""
    out = {}
    for _, el in ET.iterparse(str(net_path), events=("end",)):
        if el.tag == "edge":
            if el.get("function") != "internal":
                for lane in el.findall("lane"):
                    out[lane.get("id")] = float(lane.get("length"))
            el.clear()
    return out


def write_stops(stops, segments, bus_length_m, path, lane_lengths=None):
    """Bus stops at the end of their edge. The stop is as long as the bus, or as the edge if shorter.

    lane_lengths (from the net, see read_lane_lengths): the stop ends LANE_MARGIN_M before the end of
    its lane in the net, so that it lies on the lane after the rounding of netconvert."""
    length = {str(r.link_id): float(r.length_m) for r in link_table(segments).itertuples(index=False)}
    ids = bus_stop_ids(stops)
    done = {}
    for r in stops.itertuples(index=False):
        bid = ids[(str(r.route_id), str(r.stop_id))]
        if bid in done:
            continue
        L = length[str(r.link_id)]
        if lane_lengths is not None:
            L = lane_lengths[str(r.link_id) + "_0"] - LANE_MARGIN_M
        end = L
        start = max(0.0, L - bus_length_m)
        if end - start < MIN_STOP_LENGTH_M:
            start = 0.0
            end = max(L, MIN_STOP_LENGTH_M)
        done[bid] = (str(r.link_id), start, end)
    lines = ["<additional>"]
    for bid, (link, start, end) in done.items():
        lines.append('    <busStop id=%s lane=%s startPos="%.3f" endPos="%.3f"/>'
                     % (_q(bid), _q(link + "_0"), start, end))
    lines.append("</additional>")
    _write(path, lines)
    return len(done)


def stop_plan(trips, stops, dwell_times):
    """Dict departure_id -> list of (stop_id, link_id, until), in route order.

    until: the twin's departure time from the stop (step 3), or None if the twin has none for that
    departure and stop, and for the last stop of a trip (the twin's departure from it is the layover). Trips whose route has no stops get an empty list."""
    twin = {}
    for r in dwell_times.itertuples(index=False):
        twin.setdefault((str(r.departure_id), str(r.stop_id)), float(r.t_depart_s))
    stops_of = {}
    for route_id, g in stops.sort_values(["order", "dist_m"], kind="stable").groupby("route_id", sort=False):
        stops_of[str(route_id)] = [(str(s), str(l)) for s, l in zip(g["stop_id"], g["link_id"])]
    plan = {}
    for t in trips.itertuples(index=False):
        dep = str(t.departure_id)
        items = stops_of.get(str(t.route_id), [])
        plan[dep] = [(sid, lid, None if k == len(items) - 1 else twin.get((dep, sid)))
                     for k, (sid, lid) in enumerate(items)]
    return plan


def accel_profile_supported(version):
    """True if the SUMO version (a tuple (major, minor)) accepts speedTable and desAccelProfile for the
    Krauss model. The ChangeLog of SUMO lists that support for all car-following models in 1.23.0."""
    return version is not None and tuple(version[:2]) >= ACCEL_PROFILE_FROM


def vtype_line(cfg, with_profile):
    """The vType element. with_profile: add the speed-dependent acceleration (cfg accel_profile)."""
    attrs = 'id="bus" vClass="bus" length="%.2f" accel="%.3f" decel="%.3f" emergencyDecel="%.3f" sigma="%.3f"' % (
        float(cfg["bus_length_m"]), float(cfg["accel"]), float(cfg["decel"]), float(cfg["emergency_decel"]),
        float(cfg["sigma"]))
    if with_profile:
        prof = cfg["accel_profile"]
        attrs += ' speedTable="%s" desAccelProfile="%s"' % (
            " ".join("%.4f" % (float(v) / 3.6) for v in prof["kmh"]),
            " ".join("%.3f" % float(a) for a in prof["mps2"]))
    return "    <vType %s/>" % attrs


def write_routes(trips, segments, stops, dwell_times, cfg, path, with_profile=False):
    """routes.rou.xml: one vType, one route per route id, one vehicle per departure with its stops.

    Each stop has duration min_dwell_s and, where the twin has a departure time from that stop, until that
    time: the bus leaves at the later of the two. The last stop of a trip has no until."""
    redges = route_edges(segments)
    ids = bus_stop_ids(stops)
    plan = stop_plan(trips, stops, dwell_times)
    counts = {"vehicles": 0, "stops_with_until": 0, "stops_without_until": 0, "skipped_trips": 0}
    lines = ["<routes>", vtype_line(cfg, with_profile)]
    for route_id, edges in redges.items():
        lines.append('    <route id=%s edges=%s/>' % (_q(route_id), _q(" ".join(edges))))
    for t in trips.sort_values(["dep_s", "departure_id"], kind="stable").itertuples(index=False):
        rid = str(t.route_id)
        if rid not in redges:
            counts["skipped_trips"] += 1
            continue
        counts["vehicles"] += 1
        lines.append('    <vehicle id=%s type="bus" route=%s depart="%.2f">'
                     % (_q(t.departure_id), _q(rid), float(t.dep_s)))
        for sid, lid, until in plan[str(t.departure_id)]:
            if until is None:
                counts["stops_without_until"] += 1
                extra = ""
            else:
                counts["stops_with_until"] += 1
                extra = ' until="%.2f"' % until
            lines.append('        <stop busStop=%s duration="%.2f"%s/>'
                         % (_q(ids[(rid, sid)]), float(cfg["min_dwell_s"]), extra))
        lines.append("    </vehicle>")
    lines.append("</routes>")
    _write(path, lines)
    return counts


# ---- network ----------------------------------------------------------------------------------

def run_netconvert(netconvert, sumo_dir, tllogic=None, log_path=None, src_dir=None):
    """netconvert in sumo_dir. With src_dir, the nodes, edges and connections are read from that folder (the run
    folder of a seed reads the shared ones of sumo/) and net.net.xml is written in sumo_dir."""
    sumo_dir = Path(sumo_dir)
    pre = "" if src_dir is None else str(Path(src_dir).resolve()) + os.sep
    cmd = [str(netconvert),
           "--node-files", pre + "nodes.nod.xml", "--edge-files", pre + "edges.edg.xml",
           "--connection-files", pre + "connections.con.xml", "-o", "net.net.xml",
           "--offset.disable-normalization", "true", "--no-turnarounds", "true"]
    if tllogic is not None:
        cmd += ["--tllogic-files", str(tllogic)]
    res = subprocess.run(cmd, cwd=str(sumo_dir), capture_output=True, text=True)
    if log_path is not None:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError("netconvert failed (exit %d): %s" % (res.returncode, (res.stderr or res.stdout)[-2000:]))
    return res.stdout + res.stderr


def build_static(line_dir, cfg, netconvert, with_profile=False):
    """Writes nodes, edges, connections, the net with its lights, stops and routes.

    The net is built twice when there are lights: first with traffic_light nodes, so that netconvert gives
    the link indices of each light; then with the program of tls.tll.xml. Returns (inputs, plan, counts, congested link-hours)."""
    line_dir = Path(line_dir)
    sumo_dir = line_dir / "sumo"
    sumo_dir.mkdir(parents=True, exist_ok=True)
    if float(cfg["signal_red_max_s"]) + float(cfg["signal_yellow_s"]) >= float(cfg["signal_cycle_s"]):
        raise ValueError("signal_red_max_s + signal_yellow_s must be smaller than signal_cycle_s")
    inp = read_inputs(line_dir, cfg)
    seg = inp["segments"]
    delay = twin_extra_delay(inp["link_times"], inp["dwell_times"], inp["trips"], inp["stops"], seg)
    plan = edge_plan(seg, delay, cfg, inp["link_hour_times"])
    cong = congested_hours(inp["link_hour_times"], seg, plan, cfg)
    lights = light_nodes(plan)
    counts = {}
    counts["nodes"] = write_nodes(seg, sumo_dir / "nodes.nod.xml", lights)
    counts["edges"] = write_edges(seg, dict(zip(plan["link_id"], plan["free_speed"])), sumo_dir / "edges.edg.xml")
    counts["speed_signs"] = write_speeds(plan, cong, sumo_dir / "speeds.add.xml")
    counts["congested_link_hours"] = len(cong)
    counts["connections"] = write_connections(seg, sumo_dir / "connections.con.xml")
    run_netconvert(netconvert, sumo_dir, None, sumo_dir / "netconvert.log")
    counts["lights_requested"] = len(lights)
    counts["lights"] = 0
    if lights:
        tl_links = read_tl_links(sumo_dir / "net.net.xml")
        counts["lights"] = write_tllogic(tl_links, plan, cfg, sumo_dir / "tls.tll.xml")
        if counts["lights"]:
            run_netconvert(netconvert, sumo_dir, "tls.tll.xml", sumo_dir / "netconvert.log")
    lane_lengths = read_lane_lengths(sumo_dir / "net.net.xml")   # bus stops are placed on the net's lane lengths
    counts["bus_stops"] = write_stops(inp["stops"], seg, float(cfg["bus_length_m"]), sumo_dir / "stops.add.xml",
                                      lane_lengths)
    counts.update(write_routes(inp["trips"], seg, inp["stops"], inp["dwell_times"], cfg,
                               sumo_dir / "routes.rou.xml", with_profile))
    return inp, plan, counts, cong
