"""Step 2: segments of the routes of the line, with grades, and the stops with their distances."""
import numpy as np
import pandas as pd

from . import config, twin

SEGMENT_COLUMNS = ["route_id", "order", "link_id", "length_m", "freespeed_mps", "speed_factor", "traffic_light", "lanes", "from_node", "to_node",
                   "x_from", "y_from", "z_from", "x_to", "y_to", "z_to", "grade", "z_missing"]
STOP_COLUMNS = ["route_id", "order", "stop_id", "link_id", "dist_m", "arr_offset_s", "dep_offset_s"]


def build(sched, nodes, links):
    """Return (segments DataFrame, stops DataFrame, counts dict) from the schedule and the network."""
    seg_rows, stop_rows = [], []
    missing_links, missing_nodes, stops_unplaced, zero_length = set(), set(), 0, 0
    total_len, interp_len, longest_interp, routes_without_z = 0.0, 0.0, 0.0, 0
    for rid in sorted(sched["routes"]):
        route = sched["routes"][rid]
        cum_end = []
        total = 0.0
        recs = []   # one record per link found in the network: [row, start position, end position, z_from, z_to]
        for k, lid in enumerate(route["links"]):
            lk = links.get(lid)
            if lk is None:
                missing_links.add(lid)
                cum_end.append(total)
                continue
            n0, n1 = nodes.get(lk["from"]), nodes.get(lk["to"])
            if n0 is None or n1 is None:
                missing_nodes.add(lid)
                n0 = n0 or (np.nan, np.nan, None)
                n1 = n1 or (np.nan, np.nan, None)
            length = lk["length"]
            if length <= 0:
                zero_length += 1
            start = total
            total += length
            cum_end.append(total)
            recs.append([{
                "route_id": rid, "order": k, "link_id": lid, "length_m": length,
                "freespeed_mps": twin.effective_freespeed(lk),
                "speed_factor": lk.get("speed_factor", 1.0), "traffic_light": bool(lk.get("traffic_light", False)),
                "lanes": max(1, int(round(lk["permlanes"]))),
                "from_node": lk["from"], "to_node": lk["to"],
                "x_from": n0[0], "y_from": n0[1], "x_to": n1[0], "y_to": n1[1]},
                start, total, n0[2], n1[2]])
        # heights: a node without one takes the height interpolated linearly along the distance of the route
        known = {}
        for _, p0, p1, z0, z1 in recs:
            if z0 is not None:
                known[p0] = z0
            if z1 is not None:
                known[p1] = z1
        kp = sorted(known)
        kz = [known[p] for p in kp]
        if not kp:
            routes_without_z += 1
        run_len = 0.0
        for row, p0, p1, z0, z1 in recs:
            interp = z0 is None or z1 is None
            if not kp:
                zf, zt = np.nan, np.nan
            else:
                zf = z0 if z0 is not None else float(np.interp(p0, kp, kz))
                zt = z1 if z1 is not None else float(np.interp(p1, kp, kz))
            if np.isnan(zf) or row["length_m"] <= 0:
                grade = 0.0
            else:
                grade = (zt - zf) / row["length_m"]
            row.update({"z_from": zf, "z_to": zt, "grade": grade, "z_missing": int(interp)})
            seg_rows.append(row)
            total_len += row["length_m"]
            if interp:
                interp_len += row["length_m"]
                run_len += row["length_m"]
                longest_interp = max(longest_interp, run_len)
            else:
                run_len = 0.0
        # stops: a stop whose link occurs more than once takes the first occurrence at or after the previous stop
        pos = 0
        for k, (sid, arr, dep) in enumerate(route["profile"]):
            fac = sched["facilities"].get(sid)
            if fac is None:
                raise KeyError("Stop facility %s of route %s is not in the transit schedule" % (sid, rid))
            lid = fac["link"]
            found = None
            for j in range(pos, len(route["links"])):
                if route["links"][j] == lid:
                    found = j
                    break
            if found is None:
                for j in range(0, len(route["links"])):
                    if route["links"][j] == lid:
                        found = j
                        break
            if found is None:
                stops_unplaced += 1
                dist = np.nan
            else:
                dist = cum_end[found]
                pos = found
            stop_rows.append({"route_id": rid, "order": k, "stop_id": sid, "link_id": lid, "dist_m": dist,
                              "arr_offset_s": arr, "dep_offset_s": dep})
    seg = pd.DataFrame(seg_rows, columns=SEGMENT_COLUMNS)
    stops = pd.DataFrame(stop_rows, columns=STOP_COLUMNS)
    counts = {
        "routes": len(sched["routes"]),
        "route-link rows": len(seg),
        "distinct links": int(seg["link_id"].nunique()) if len(seg) else 0,
        "stops (route profile rows)": len(stops),
        "distinct stop facilities": int(stops["stop_id"].nunique()) if len(stops) else 0,
        "rows with an interpolated height at an end node": int(seg["z_missing"].sum()) if len(seg) else 0,
        "share of route length with an interpolated height (links with an interpolated end node)":
            "%.4f" % (interp_len / total_len if total_len > 0 else 0.0),
        "longest interpolated stretch (m, consecutive such links of one route)": "%.1f" % longest_interp,
        "routes without any node height (grade 0)": routes_without_z,
        "links absent from the network (skipped)": len(missing_links),
        "links with an end node absent": len(missing_nodes),
        "stops not found on the route": stops_unplaced,
        "links of length 0": zero_length,
    }
    return seg, stops, counts


def run(cfg, sched=None):
    sched = sched or twin.line_data(cfg)
    if not sched["routes"]:
        raise ValueError("No bus route for the line named '%s' in the transit schedule" % cfg["line"])
    nodes, links = twin.read_network(twin.network_path(cfg))
    seg, stops, counts = build(sched, nodes, links)
    seg.to_csv(config.out_path(cfg, "segments.csv"), index=False)
    stops.to_csv(config.out_path(cfg, "stops.csv"), index=False)
    config.append_report(cfg, "Step 2: segments", ["%s: %s" % (k, v) for k, v in counts.items()])
    return counts
