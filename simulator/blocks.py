"""Step 1: trips, termini and the chaining of trips into blocks (buses)."""
import math

import pandas as pd

from . import config, twin

TRIP_COLUMNS = ["departure_id", "route_id", "first_stop", "last_stop", "dep_s", "arr_s", "dep_source", "arr_source"]
BLOCK_COLUMNS = ["bus", "order", "departure_id", "route_id", "dep_s", "arr_s", "from_terminus", "to_terminus",
                 "layover_before_s"]


def build_trips(sched, events):
    """One trip per departure of the schedule. `events` is the result of twin.read_line_events or None."""
    deps_ev = events["deps"] if events else {}
    rows = []
    n_dep_ev = n_arr_ev = 0
    for d in sched["departures"]:
        route = sched["routes"].get(d["route_id"])
        if route is None or not route["profile"]:
            continue
        first, last = route["profile"][0][0], route["profile"][-1][0]
        arr_off = route["profile"][-1][1]
        if arr_off is None:
            arr_off = route["profile"][-1][2] or 0
        dep_s, dep_src = d["time_s"], "schedule"
        arr_s, arr_src = d["time_s"] + arr_off, "schedule"
        ev = deps_ev.get(d["id"])
        if ev is not None:
            if ev["departs"]:
                dep_s, dep_src = ev["departs"][0][1], "events"
                n_dep_ev += 1
            if ev["arrivals"]:
                arr_s, arr_src = ev["arrivals"][-1][1], "events"
                n_arr_ev += 1
        rows.append({"departure_id": d["id"], "route_id": d["route_id"], "first_stop": first, "last_stop": last,
                     "dep_s": dep_s, "arr_s": arr_s, "dep_source": dep_src, "arr_source": arr_src})
    trips = pd.DataFrame(rows, columns=TRIP_COLUMNS)
    return trips, {"dep_from_events": n_dep_ev, "arr_from_events": n_arr_ev}


def cluster_termini(coords, radius_m):
    """Single-linkage clusters of points closer than radius_m.

    coords: facility id -> (x, y). Returns facility id -> label 'T1', 'T2', ...; labels follow the
    smallest facility id of each cluster, so they are reproducible.
    """
    ids = sorted(coords)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(ids)):
        xa, ya = coords[ids[a]]
        for b in range(a + 1, len(ids)):
            xb, yb = coords[ids[b]]
            if math.hypot(xa - xb, ya - yb) < radius_m:
                ra, rb = find(ids[a]), find(ids[b])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    roots = sorted({find(i) for i in ids})
    label = {r: "T%d" % (k + 1) for k, r in enumerate(roots)}
    return {i: label[find(i)] for i in ids}


def chain(trips, terminus, min_layover_s):
    """Chain trips into buses.

    trips: DataFrame as from build_trips. terminus: facility id -> terminus label.
    Returns the blocks DataFrame (rows ordered by bus, then by order in the block).
    """
    order = trips.sort_values(["dep_s", "departure_id"], kind="mergesort")
    at = {}           # terminus -> list of [ready_s, bus]
    last_arr = {}     # bus -> arrival time of its last trip
    n_buses = 0
    seq = {}          # bus -> number of trips so far
    rows = []
    for t in order.itertuples(index=False):
        t_from, t_to = terminus[t.first_stop], terminus[t.last_stop]
        free = [x for x in at.get(t_from, []) if x[0] <= t.dep_s]
        if free:
            free.sort(key=lambda x: (x[0], x[1]))
            ready, bus = free[0]
            at[t_from].remove(free[0])
            layover = t.dep_s - last_arr[bus]
        else:
            n_buses += 1
            bus = n_buses
            layover = math.nan
        seq[bus] = seq.get(bus, -1) + 1
        rows.append({"bus": bus, "order": seq[bus], "departure_id": t.departure_id, "route_id": t.route_id,
                     "dep_s": t.dep_s, "arr_s": t.arr_s, "from_terminus": t_from, "to_terminus": t_to,
                     "layover_before_s": layover})
        last_arr[bus] = t.arr_s
        at.setdefault(t_to, []).append([t.arr_s + min_layover_s, bus])
    blocks = pd.DataFrame(rows, columns=BLOCK_COLUMNS)
    return blocks.sort_values(["bus", "order"], kind="mergesort").reset_index(drop=True)


def max_concurrent(trips):
    """Largest number of trips under way at the same time (a lower bound of the number of buses)."""
    ev = []
    for t in trips.itertuples(index=False):
        ev.append((t.dep_s, 1))
        ev.append((t.arr_s, -1))
    ev.sort(key=lambda x: (x[0], x[1]))   # at equal time, arrivals (-1) first
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def run(cfg, sched=None):
    sched = sched or twin.line_data(cfg)
    if not sched["departures"]:
        raise ValueError("No departure for the line named '%s' in the transit schedule" % cfg["line"])
    events = twin.load_line_events(cfg, sched["line_ids"])
    trips, ev_counts = build_trips(sched, events)
    coords = {}
    for s in set(trips["first_stop"]) | set(trips["last_stop"]):
        f = sched["facilities"][s]
        coords[s] = (f["x"], f["y"])
    terminus = cluster_termini(coords, cfg["terminus_radius_m"])
    blocks = chain(trips, terminus, cfg["min_layover_s"])
    trips.to_csv(config.out_path(cfg, "trips.csv"), index=False)
    blocks.to_csv(config.out_path(cfg, "blocks.csv"), index=False)
    lines = [
        "trips (departures of the line): %d" % len(trips),
        "routes with departures: %d" % trips["route_id"].nunique(),
        "events read: %s (kept for the line's vehicles: %s; max_events=%s)" % (
            events["n_events"] if events else "none", events["n_line_events"] if events else "none",
            cfg.get("max_events")),
        "trips with departure time from events: %d; arrival time from events: %d" % (
            ev_counts["dep_from_events"], ev_counts["arr_from_events"]),
        "termini (radius %s m): %d" % (cfg["terminus_radius_m"], len(set(terminus.values()))),
        "buses: %d" % blocks["bus"].nunique(),
        "largest number of trips under way at the same time: %d" % max_concurrent(trips),
    ]
    config.append_report(cfg, "Step 1: blocks", lines)
    return {"trips": len(trips), "buses": int(blocks["bus"].nunique()), "events": events,
            "ev_counts": ev_counts, "termini": len(set(terminus.values())), "max_concurrent": max_concurrent(trips)}
