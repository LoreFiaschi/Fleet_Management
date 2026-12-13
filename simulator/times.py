"""Step 3: travel and dwell times from the events of the line's vehicles."""
import math
import os

import pandas as pd

from . import config, twin

LINK_COLUMNS = ["departure_id", "route_id", "order", "link_id", "t_enter_s", "t_leave_s", "dwell_s"]
DWELL_COLUMNS = ["departure_id", "stop_id", "t_arrive_s", "t_depart_s"]
HOUR_COLUMNS = ["link_id", "hour", "n", "median_drive_s", "median_link_s", "freeflow_s"]


def link_rows(events, routes, facilities=None):
    """Rows of link_times.csv. `order` is the index of the link in the route (forward match; -1 if none).

    `dwell_s` is the dwell time at the stops that lie on the link (facilities whose link is this one),
    taken from the arrival and departure events inside the traversal.
    """
    facilities = facilities or {}
    rows = []
    unmatched = 0
    for did in sorted(events["deps"]):
        d = events["deps"][did]
        route_links = routes.get(d["route_id"], {}).get("links", [])
        dw = dwell_rows({"deps": {did: d}})
        stops_dwell = [(facilities.get(r["stop_id"], {}).get("link"), r["t_arrive_s"], r["t_depart_s"])
                       for r in dw.to_dict("records")]
        pos = 0
        for lid, t0, t1 in d["links"]:
            order = -1
            for j in range(pos, len(route_links)):
                if route_links[j] == lid:
                    order = j
                    pos = j + 1
                    break
            if order < 0:
                unmatched += 1
            dwell = sum(max(0.0, min(b, t1) - max(a, t0)) for sl, a, b in stops_dwell if sl == lid)
            rows.append({"departure_id": did, "route_id": d["route_id"], "order": order, "link_id": lid,
                         "t_enter_s": t0, "t_leave_s": t1, "dwell_s": dwell})
    return pd.DataFrame(rows, columns=LINK_COLUMNS), unmatched


def dwell_rows(events):
    """Rows of dwell_times.csv: an arrival at a facility paired with the next departure from it."""
    rows = []
    for did in sorted(events["deps"]):
        d = events["deps"][did]
        stream = [(t, 0, f) for f, t in d["arrivals"]] + [(t, 1, f) for f, t in d["departs"]]
        stream.sort(key=lambda x: (x[0], x[1]))
        pending = {}
        for t, kind, f in stream:
            if kind == 0:
                pending[f] = t
            elif f in pending:
                rows.append({"departure_id": did, "stop_id": f, "t_arrive_s": pending.pop(f), "t_depart_s": t})
    return pd.DataFrame(rows, columns=DWELL_COLUMNS)


def hour_rows(links, segments):
    """Rows of link_hour_times.csv: per link and hour of entry, n, median driving time, median time on the link,
    free-flow time. Driving time = time on the link minus the dwell time at the stops on it."""
    if len(links) == 0:
        return pd.DataFrame(columns=HOUR_COLUMNS)
    seg = segments.drop_duplicates("link_id").set_index("link_id")
    df = links.copy()
    df["hour"] = (df["t_enter_s"] // 3600).astype(int)
    df["tt"] = df["t_leave_s"] - df["t_enter_s"]
    df["drive"] = df["tt"] - df["dwell_s"]
    g = df.groupby(["link_id", "hour"]).agg(n=("tt", "size"), median_drive_s=("drive", "median"),
                                            median_link_s=("tt", "median")).reset_index()
    ff = []
    for lid in g["link_id"]:
        if lid in seg.index:
            ff.append(seg.at[lid, "length_m"] / seg.at[lid, "freespeed_mps"])
        else:
            ff.append(math.nan)
    g["freeflow_s"] = ff
    return g[HOUR_COLUMNS]


def run(cfg, sched=None):
    sched = sched or twin.line_data(cfg)
    events = twin.load_line_events(cfg, sched["line_ids"])
    if events is None:
        raise FileNotFoundError("No events file in %s (or max_events is 0): step 3 needs the events." % cfg["twin_data"])
    seg_path = config.out_path(cfg, "segments.csv")
    if not os.path.isfile(seg_path):
        raise FileNotFoundError("segments.csv not found in %s: run step 2 first." % cfg["line_dir"])
    segments = pd.read_csv(seg_path, dtype={"link_id": str, "route_id": str})
    links, unmatched = link_rows(events, sched["routes"], sched["facilities"])
    dwell = dwell_rows(events)
    hours = hour_rows(links, segments)
    links.to_csv(config.out_path(cfg, "link_times.csv"), index=False)
    dwell.to_csv(config.out_path(cfg, "dwell_times.csv"), index=False)
    hours.to_csv(config.out_path(cfg, "link_hour_times.csv"), index=False)
    lines = [
        "events read: %d (kept for the line's vehicles: %d; max_events=%s)" % (
            events["n_events"], events["n_line_events"], cfg.get("max_events")),
        "departures with events: %d of %d" % (len(events["deps"]), len(sched["departures"])),
        "link traversals: %d (not matched to a route link: %d)" % (len(links), unmatched),
        "the twin writes no entry event for the first link of a trip and no exit event for its last: "
        "these links have no traversal (first and last links of the trips are absent from link_times.csv)",
        "traversals with a stop on the link (dwell removed from the driving time): %d" % int((links["dwell_s"] > 0).sum()),
        "dwell rows: %d" % len(dwell),
        "link-hours: %d (links: %d)" % (len(hours), hours["link_id"].nunique() if len(hours) else 0),
        "link-hours without a free-flow time (link not in segments.csv): %d" % int(hours["freeflow_s"].isna().sum()),
    ]
    config.append_report(cfg, "Step 3: travel and dwell times", lines)
    return {"traversals": len(links), "dwell": len(dwell), "link_hours": len(hours)}
