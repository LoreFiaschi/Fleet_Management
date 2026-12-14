"""Step 5, passenger loads: the number on board after each stop, from the twin's boarding events.

For each departure, the events PersonEntersVehicle and PersonLeavesVehicle of its vehicle (without the
driver) give the number on board after each stop, multiplied by 1/sigma (sigma: sample size of the twin's
population). The load n_{r,s,h} is the mean over the departures of route r with departure hour h, after stop s.
"""
import hashlib
import os
import re

import numpy as np
import pandas as pd

from . import config, twin

LOAD_COLUMNS = ["route", "stop", "hour", "departures", "mean", "maximum", "stop_order", "source"]


def onboard_after_stops(dep, route_stops, sigma):
    """Number on board after each served stop of one departure, scaled by 1/sigma.

    dep: an entry of events["deps"] (departs=[(facility, t)], persons=[(t, +1 or -1)]).
    route_stops: list of (stop_order, stop_id) of the route in route order.
    Returns a list of (stop_order, stop_id, n). The k-th departure from a facility is matched to the first stop
    of the route, from the previous match on, with that facility. n is the number of persons that entered
    minus those that left, up to the departure time (never below 0).
    """
    persons = sorted(dep.get("persons", []), key=lambda p: p[0])
    times = np.array([p[0] for p in persons], dtype=float)
    cum = np.cumsum([p[1] for p in persons]) if persons else np.zeros(0)
    out = []
    ptr = 0
    for fac, t in dep["departs"]:
        j = next((i for i in range(ptr, len(route_stops)) if route_stops[i][1] == fac), None)
        if j is None:
            continue
        ptr = j + 1
        k = int(np.searchsorted(times, t, side="right"))
        n = float(cum[k - 1]) if k > 0 else 0.0
        out.append((route_stops[j][0], route_stops[j][1], max(n, 0.0) / sigma))
    return out


def loads_table(events, trips, stops, sigma):
    """DataFrame loads.csv: route, stop, hour, departures, mean, maximum (+ stop_order).

    events: result of twin.read_line_events; trips: trips.csv (departure hour = floor(dep_s / 3600));
    stops: stops.csv (route stops in order).
    """
    route_stops = {}
    for r, g in stops.sort_values(["route_id", "order"], kind="stable").groupby("route_id", sort=False):
        route_stops[str(r)] = [(int(o), str(s)) for o, s in zip(g["order"], g["stop_id"])]
    hour_of = {str(d): int(np.floor(t / 3600.0)) for d, t in zip(trips["departure_id"], trips["dep_s"])}
    route_of = {str(d): str(r) for d, r in zip(trips["departure_id"], trips["route_id"])}
    acc = {}
    for did, dep in events["deps"].items():
        did = str(did)
        if did not in hour_of:
            continue
        r = route_of[did]
        for order, sid, n in onboard_after_stops(dep, route_stops.get(r, []), sigma):
            acc.setdefault((r, order, sid, hour_of[did]), []).append(n)
    rows = [{"route": r, "stop": sid, "hour": h, "departures": len(v), "mean": float(np.mean(v)),
             "maximum": float(np.max(v)), "stop_order": order, "source": "twin"}
            for (r, order, sid, h), v in sorted(acc.items())]
    return pd.DataFrame(rows, columns=LOAD_COLUMNS)


def load_factor(seed, dep_id, nbar, sigma):
    """Load factor f of a departure and a seed (spec 0.10, step 5): Gamma law with mean 1 and squared coefficient of
    variation sigma^2 + 1/nbar; f = 1 when nbar = 0 or sigma = 0. The generator is seeded by (seed, departure id)
    through a SHA-256 hash, so the value does not change between Python runs."""
    if not nbar > 0 or not sigma > 0:
        return 1.0
    cv2 = float(sigma) ** 2 + 1.0 / float(nbar)
    h = int.from_bytes(hashlib.sha256(("%d|%s" % (int(seed), dep_id)).encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng([int(seed), h])
    return float(rng.gamma(1.0 / cv2, cv2))


class LoadLookup:
    """Load of a departure after each stop of its route: n_{r,s,h}, or the mean of the route over all hours."""

    def __init__(self, loads, stops):
        self.stops = {}
        for r, g in stops.sort_values(["route_id", "order"], kind="stable").groupby("route_id", sort=False):
            g = g[g["dist_m"].notna()]
            self.stops[str(r)] = (g["order"].to_numpy(int), g["dist_m"].to_numpy(float))
        self.by_hour = {}
        self.by_route = {}
        for r in loads.itertuples(index=False):
            key = (str(r.route), int(r.hour))
            self.by_hour.setdefault(key, {})[int(r.stop_order)] = (float(r.mean), int(r.departures))
            acc = self.by_route.setdefault(str(r.route), {}).setdefault(int(r.stop_order), [0.0, 0])
            acc[0] += float(r.mean) * int(r.departures)
            acc[1] += int(r.departures)

    def after_stops(self, route, hour):
        """Array n after each stop (aligned with the route's stops that have a distance); zeros without data."""
        orders, _ = self.stops[route]
        n = np.zeros(len(orders))
        data = self.by_hour.get((route, hour))
        if data is not None:
            for i, o in enumerate(orders):
                if int(o) in data:
                    n[i] = data[int(o)][0]
        elif route in self.by_route:
            for i, o in enumerate(orders):
                if int(o) in self.by_route[route]:
                    s, c = self.by_route[route][int(o)]
                    n[i] = s / c
        return n

    def mean_over_stops(self, route, hour):
        """nbar: the mean of n_{r,s,h} over the stops of the route (0 without stops)."""
        n = self.after_stops(route, hour)
        return float(np.mean(n)) if len(n) else 0.0

    def at_distance(self, route, hour, dist_m):
        """Load on board at the distances `dist_m` along the route: n after the last stop passed, 0 before the
        first stop and after the last one."""
        orders, sd = self.stops[route]
        n = self.after_stops(route, hour)
        if len(n):
            n = n.copy()
            n[-1] = 0.0
        idx = np.searchsorted(sd, np.asarray(dist_m, dtype=float), side="right") - 1
        return np.where(idx >= 0, n[np.clip(idx, 0, max(len(n) - 1, 0))] if len(n) else 0.0, 0.0)


# ---------------------------------------------------------------------------------- VBZ loads

VBZ_TABLE = os.path.join("case_study", "data", "vbz_stop_hour_loads.csv")
VBZ_COLUMNS = ["line", "direction", "seq", "stop_name", "hour", "n_trips", "mean_load"]


def normalise_name(name):
    """Lower case, spaces and punctuation removed ('Zürich, Bahnhof-Str.' -> 'zürichbahnhofstr')."""
    return re.sub(r"[\W_]+", "", str(name).lower())


def lcs_length(a, b):
    """Length of the longest common subsequence of two sequences."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def vbz_path(cfg):
    """The VBZ table: cfg['vbz_loads_csv'] if set, else case_study/data/vbz_stop_hour_loads.csv of the repository."""
    p = cfg.get("vbz_loads_csv")
    return str(p) if p else os.path.join(config.REPO_ROOT, VBZ_TABLE)


def vbz_loads(vbz, line, route_stops, trips):
    """Loads of the routes of `line` from the VBZ table, in the rows of loads.csv (source 'vbz').

    vbz: DataFrame with the columns VBZ_COLUMNS; route_stops: route -> [(stop_order, stop_id, stop_name)] in route
    order; trips: trips.csv (route_id, dep_s). Each route takes the VBZ direction whose normalised stop names have
    the longest common subsequence with the route's; each stop takes the VBZ stop of that direction with the same
    normalised name (the first one after the previous match if the name occurs twice). The load of a route stop
    and hour h is the mean load of its VBZ stop in h, or in the nearest hour with trips (the earlier one on a tie);
    a stop without a match takes the load of the previous matched stop (0 before the first).
    Returns (DataFrame LOAD_COLUMNS + source, info dict with matched, total stops and the direction of each route).
    """
    v = vbz[vbz["line"].astype(str) == str(line)].copy()
    v = v[v["n_trips"] > 0]
    v["norm"] = v["stop_name"].map(normalise_name)
    dirs = {}
    for d, g in v.groupby(v["direction"].astype(str), sort=True):
        order = g.drop_duplicates("seq").sort_values("seq")
        dirs[d] = (order["seq"].astype(int).tolist(), order["norm"].tolist())
    load = {(str(d), int(s), int(h)): float(m)
            for d, s, h, m in zip(v["direction"], v["seq"], v["hour"], v["mean_load"])}
    hours_of = {}
    for (d, s, h) in load:
        hours_of.setdefault((d, s), []).append(h)
    trips = trips.copy()
    trips["hour"] = np.floor(trips["dep_s"].astype(float) / 3600.0).astype(int)
    rows = []
    matched_n = total_n = 0
    route_dir = {}
    for route, stops in route_stops.items():
        names = [normalise_name(n) for _, _, n in stops]
        best, best_len = None, 0
        for d, (_, dn) in dirs.items():
            k = lcs_length(names, dn)
            if k > best_len:
                best, best_len = d, k
        route_dir[route] = best
        total_n += len(stops)
        match = [None] * len(stops)
        if best is not None:
            seqs, dn = dirs[best]
            last = -1
            for i, nm in enumerate(names):
                cand = [k for k, x in enumerate(dn) if x == nm]
                after = [k for k in cand if k > last]
                k = after[0] if after else (cand[0] if cand else None)
                if k is not None:
                    match[i] = seqs[k]
                    last = k
        matched_n += sum(m is not None for m in match)
        tr = trips[trips["route_id"].astype(str) == route]
        for h, cnt in tr.groupby("hour").size().items():
            h = int(h)
            prev = 0.0
            for (order, sid, _), seq in zip(stops, match):
                if seq is not None:
                    hs = hours_of.get((best, seq), [])
                    if hs:
                        hh = min(hs, key=lambda x: (abs(x - h), x))
                        prev = load[(best, seq, hh)]
                rows.append({"route": route, "stop": sid, "hour": h, "departures": int(cnt), "mean": prev,
                             "maximum": prev, "stop_order": int(order), "source": "vbz"})
    df = pd.DataFrame(rows, columns=LOAD_COLUMNS)
    return df, {"matched": matched_n, "total": total_n, "directions": route_dir}


def has_passenger_events(events):
    """True when some departure of the line has a passenger event."""
    return events is not None and any(d.get("persons") for d in events["deps"].values())


def run(cfg, sched=None):
    """Write loads.csv: the twin's loads where the line has passenger events, else the VBZ loads."""
    trips = pd.read_csv(config.in_path(cfg, "trips.csv"), dtype=str).astype({"dep_s": float})
    stops = pd.read_csv(config.in_path(cfg, "stops.csv"), dtype={"route_id": str, "stop_id": str, "link_id": str})
    sched = sched or twin.line_data(cfg)
    events = twin.load_line_events(cfg, sched["line_ids"])
    lines = []
    if has_passenger_events(events):
        sigma = twin.sample_size(cfg)
        loads = loads_table(events, trips, stops, sigma)
        loads["source"] = "twin"
        lines += ["source of the loads: twin", "sample size sigma: %s" % sigma]
    else:
        fac = sched["facilities"]
        route_stops = {}
        for r, g in stops.sort_values(["route_id", "order"], kind="stable").groupby("route_id", sort=False):
            route_stops[str(r)] = [(int(o), str(s), fac.get(str(s), {}).get("name", ""))
                                   for o, s in zip(g["order"], g["stop_id"])]
        p = vbz_path(cfg)
        if not os.path.isfile(p):
            raise FileNotFoundError("The line has no passenger events in the twin and the VBZ table %s is missing "
                                    "(copy case_study/data/vbz_stop_hour_loads.csv there, or set vbz_loads_csv)." % p)
        loads, info = vbz_loads(pd.read_csv(p), cfg["line"], route_stops, trips)
        share = info["matched"] / info["total"] if info["total"] else 0.0
        lines += ["source of the loads: vbz (no passenger events in the twin)",
                  "stops matched to a VBZ stop: %d of %d (%.1f %%)" % (info["matched"], info["total"], 100 * share)]
    loads.to_csv(config.out_path(cfg, "loads.csv"), index=False)
    if len(loads):
        lines += ["rows of loads.csv: %d" % len(loads),
                  "largest mean load after a stop (persons): %.1f" % loads["mean"].max(),
                  "largest load of one departure (persons): %.1f" % loads["maximum"].max()]
    config.append_report(cfg, "Step 5: loads", lines or ["no load rows"])
    return loads
