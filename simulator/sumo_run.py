"""Step 4, run part: one SUMO run per seed, the check and the report.

One run per seed (no calibration), each in sumo/seed<s>/. Outputs of SUMO read here: the stop output (arrival and end of each stop of each
bus), the trip information (the vehicles that finished) and the floating car data (fcd.xml.gz).
"""

import gzip
import importlib.util
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import sumo_build as sb

FCD_ATTRIBUTES = "x,y,z,speed,acceleration,slope,lane,pos"
SIGNAL_ZONE_M = 30.0      # a halt counts as a signal stop within this distance before the end of the edge
HALT_SPEED_MPS = 0.1      # a bus halts when its speed is below this value
SIGNAL_HALT_MIN_S = 2.0   # shortest halt that counts as a signal stop


# ---- finding SUMO -------------------------------------------------------------------

def find_binary(name, cfg=None):
    """Path of a SUMO binary: cfg['sumo_bin'], then SUMO_HOME (bin, share/sumo/bin), then the Python package
    `sumo` (its SUMO_HOME), then PATH. None if absent."""
    cfg = cfg or {}
    homes = []
    if os.environ.get("SUMO_HOME"):
        homes.append(Path(os.environ["SUMO_HOME"]))
    try:
        spec = importlib.util.find_spec("sumo")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        homes.append(Path(list(spec.submodule_search_locations)[0]))
    dirs = []
    if cfg.get("sumo_bin"):
        dirs.append(Path(cfg["sumo_bin"]))
    for h in homes:
        dirs += [h / "bin", h / "share" / "sumo" / "bin"]
    for d in dirs:
        for cand in (d / name, d / (name + ".exe")):
            if cand.is_file():
                return str(cand)
    return shutil.which(name)


def sumo_version(sumo):
    """(major, minor) of the SUMO binary, from the first line of `sumo --version`; None if not found."""
    res = subprocess.run([str(sumo), "--version"], capture_output=True, text=True)
    m = re.search(r"(\d+)\.(\d+)\.\d+", res.stdout + res.stderr)
    return (int(m.group(1)), int(m.group(2))) if m else None


# ---- SUMO output ----------------------------------------------------------------------

def _normalise_warning(line):
    line = re.sub(r"'[^']*'", "'X'", line)
    return re.sub(r"\d+(\.\d+)?", "N", line.strip())


def run_sumo(sumo, sumo_dir, end_s, fcd_period_s=1.0, seed=1, time_to_teleport_s=900, shared_dir=None):
    """One run in sumo_dir. Writes fcd_raw.xml, stops_out.xml and tripinfo.xml.

    net.net.xml is read from sumo_dir; the routes and the additional files from shared_dir (a path relative to
    sumo_dir, for example ".."; None: sumo_dir). Returns (the warning lines, the text that SUMO printed). A vehicle
    that cannot move for time_to_teleport_s is teleported by SUMO; the statistics output
    (--duration-log.statistics) reports the teleports."""
    pre = "" if shared_dir is None else shared_dir.rstrip("/") + "/"
    base = [str(sumo), "-n", "net.net.xml", "-r", pre + "routes.rou.xml",
            "-a", pre + "stops.add.xml," + pre + "speeds.add.xml",
            "--step-length", "1", "--begin", "0", "--end", str(int(end_s)), "--seed", str(seed),
            "--no-step-log", "true", "--fcd-output", "fcd_raw.xml",
            "--stop-output", "stops_out.xml", "--tripinfo-output", "tripinfo.xml",
            "--time-to-teleport", str(int(time_to_teleport_s)), "--duration-log.statistics", "true"]
    if abs(float(fcd_period_s) - 1.0) > 1e-9:
        base += ["--device.fcd.period", str(fcd_period_s)]
    variants = [["--fcd-output.attributes", FCD_ATTRIBUTES],
                ["--fcd-output.acceleration", "true"]]   # fallback for a SUMO without the attributes option
    res = None
    for extra in variants:
        res = subprocess.run(base + extra, cwd=str(sumo_dir), capture_output=True, text=True)
        if res.returncode == 0:
            break
        if "fcd-output.attributes" not in (res.stderr + res.stdout):
            break
    if res.returncode != 0:
        raise RuntimeError("sumo failed (exit %d): %s" % (res.returncode, (res.stderr or res.stdout)[-2000:]))
    text = res.stderr + "\n" + res.stdout
    return [ln.strip() for ln in text.splitlines() if ln.strip().startswith("Warning")], text


def parse_teleports(text):
    """Number of teleports in SUMO's statistics text ("Teleports: N (Jam: a, Wrong Lane: b)"); 0 if absent."""
    m = re.search(r"Teleports:\s*(\d+)", text)
    return int(m.group(1)) if m else 0


def count_skipped_stops(warnings):
    """Number of SUMO warnings that say a vehicle skips or aborts a stop."""
    return sum(1 for w in warnings if re.search(r"\b(skips|skipped|aborts|aborted)\b.*\bstop\b", w, re.I))


def gzip_fcd(sumo_dir):
    raw = Path(sumo_dir) / "fcd_raw.xml"
    out = Path(sumo_dir) / "fcd.xml.gz"
    with open(raw, "rb") as fi, gzip.open(out, "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    os.remove(raw)   # the plain copy made by this run
    return out


def parse_stopinfo(path):
    """DataFrame (vehicle, bus_stop, started, ended): one row per stop of a bus, in the order of the output."""
    rows = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "stopinfo":
            rows.append((el.get("id"), el.get("busStop"), float(el.get("started")), float(el.get("ended"))))
            el.clear()
    return pd.DataFrame(rows, columns=["vehicle", "bus_stop", "started", "ended"])


def parse_finished(path):
    """Set of the ids of the vehicles that reached the end of their route."""
    out = set()
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "tripinfo":
            out.add(el.get("id"))
            el.clear()
    return out


def mean_depart_delay(path):
    """Mean departDelay (s) over the vehicles of tripinfo.xml; nan if there are none."""
    vals = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "tripinfo":
            vals.append(float(el.get("departDelay", "nan")))
            el.clear()
    return float(np.nanmean(vals)) if vals and not np.all(np.isnan(vals)) else float("nan")


def parse_fcd(path):
    """DataFrame (vehicle, t, speed, acceleration, edge, pos) of the floating car data (a .gz or a plain file)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    t = 0.0
    with opener(path, "rb") as f:
        for ev, el in ET.iterparse(f, events=("start", "end")):
            if ev == "start" and el.tag == "timestep":
                t = float(el.get("time"))
            elif ev == "end" and el.tag == "vehicle":
                lane = el.get("lane", "")
                rows.append((el.get("id"), t, float(el.get("speed")), float(el.get("acceleration", "nan")),
                             lane.rsplit("_", 1)[0], float(el.get("pos", "nan"))))
                el.clear()
    return pd.DataFrame(rows, columns=["vehicle", "t", "speed", "acceleration", "edge", "pos"])


# ---- check ------------------------------------------------------------------------------

def signal_stops(fcd, stopinfo, plan, period_s=1.0):
    """Counter vehicle -> number of signal stops.

    A signal stop is a halt (speed below HALT_SPEED_MPS for at least SIGNAL_HALT_MIN_S) of a bus on an
    edge with a light at its end, within SIGNAL_ZONE_M before the end of the edge, outside the time of its
    stops at bus stops (from the start of the stop to its end)."""
    lengths = dict(zip(plan["link_id"], plan["length_m"]))
    lit = set(plan.loc[plan["light"], "link_id"])
    out = Counter()
    if len(fcd) == 0 or not lit:
        return out
    stops_of = {v: list(zip(g["started"], g["ended"])) for v, g in stopinfo.groupby("vehicle")}
    for v, g in fcd.groupby("vehicle", sort=False):
        g = g.sort_values("t", kind="stable")
        t = g["t"].to_numpy()
        zone = np.array([e in lit and p >= lengths[e] - SIGNAL_ZONE_M for e, p in zip(g["edge"], g["pos"])])
        m = zone & (g["speed"].to_numpy() < HALT_SPEED_MPS)
        for a, b in stops_of.get(v, []):
            m &= ~((t >= a) & (t < b))
        i, n = 0, len(t)
        while i < n:
            if not m[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and m[j + 1] and t[j + 1] - t[j] <= 1.5 * period_s:
                j += 1
            if t[j] - t[i] + period_s >= SIGNAL_HALT_MIN_S:
                out[v] += 1
            i = j + 1
    return out


def trip_check(trips, plan_stops, stopinfo, finished, signal_count):
    """DataFrame (departure_id, route_id, dep_s, arr_twin_s, arr_sumo_s, diff_s, diff_share, finished,
    signal_stops): per trip, the SUMO arrival at the last stop minus the twin arrival, and as a share of the
    twin trip time (arr_twin_s - dep_s)."""
    arrive = {}
    for r in stopinfo.itertuples(index=False):
        arrive.setdefault(r.vehicle, []).append(r.started)
    rows = []
    for t in trips.itertuples(index=False):
        dep = str(t.departure_id)
        n_stops = len(plan_stops.get(dep, []))
        a = arrive.get(dep, [])
        a_sumo = a[n_stops - 1] if n_stops and len(a) >= n_stops else float("nan")
        diff = a_sumo - float(t.arr_s)
        share = diff / (float(t.arr_s) - float(t.dep_s)) if float(t.arr_s) > float(t.dep_s) else float("nan")
        rows.append((dep, str(t.route_id), float(t.dep_s), float(t.arr_s), a_sumo, diff, share,
                     dep in finished, int(signal_count.get(dep, 0))))
    return pd.DataFrame(rows, columns=["departure_id", "route_id", "dep_s", "arr_twin_s", "arr_sumo_s", "diff_s",
                                       "diff_share", "finished", "signal_stops"])


def late_departures(plan_stops, stopinfo):
    """(number of stop departures with a twin time at which the SUMO bus arrived after that time, number of
    such stop departures with a SUMO arrival)."""
    arrive = {}
    for r in stopinfo.itertuples(index=False):
        arrive.setdefault(r.vehicle, []).append(r.started)
    late = total = 0
    for dep, items in plan_stops.items():
        a = arrive.get(dep, [])
        for k, (sid, lid, until) in enumerate(items):
            if until is None or k >= len(a):
                continue
            total += 1
            late += a[k] > until
    return late, total


def _q(series, qs):
    s = series.dropna()
    return [float(s.quantile(q)) if len(s) else float("nan") for q in qs]


# ---- the step ---------------------------------------------------------------------------

def _stat_lines(check, late, total, acc, teleports, skipped, depart_delay, ttt):
    """Bullets of the check for one set of trips (one seed, or all seeds pooled)."""
    d10, d50, d90 = _q(check["diff_s"], (0.1, 0.5, 0.9))
    s10, s50, s90 = _q(check["diff_share"], (0.1, 0.5, 0.9))
    late_share = late / total if total else float("nan")
    accq = _q(pd.Series(acc), (0.01, 0.05, 0.5, 0.95, 0.99))
    sig = check["signal_stops"]
    unfinished = check.loc[~check["finished"]]
    out = ["- Arrival at the last stop, SUMO minus twin, per trip (%d trips): median %.1f s, 10 %% %.1f s, 90 %% %.1f s"
           % (len(check), d50, d10, d90),
           "- Same as a share of the twin trip time: median %.3f, 10 %% %.3f, 90 %% %.3f" % (s50, s10, s90),
           "- Late departures (SUMO arrival after the twin's departure time from the stop): %d of %d stop departures "
           "with a twin time, share %.3f" % (late, total, late_share),
           "- Signal stops per trip (halts of at least %.0f s below %.1f m/s within %.0f m before the end of an edge "
           "with a light, outside the stops at bus stops): mean %.2f, median %.1f, largest %d"
           % (SIGNAL_HALT_MIN_S, HALT_SPEED_MPS, SIGNAL_ZONE_M, float(sig.mean()) if len(sig) else float("nan"),
              float(sig.median()) if len(sig) else float("nan"), int(sig.max()) if len(sig) else 0),
           "- Teleports (a vehicle blocked for %d s): %d; skipped stops: %d" % (int(ttt), teleports, skipped),
           "- Mean departure delay (tripinfo departDelay): %.1f s" % depart_delay,
           "- Acceleration quantiles 1, 5, 50, 95, 99 %% (m/s^2, all samples): %s" % ", ".join("%.2f" % a for a in accq),
           "- Vehicles that did not finish: %d of %d" % (len(unfinished), len(check))]
    if len(unfinished):
        ids = sorted(set(unfinished["departure_id"]))
        out.append("  - " + ", ".join(ids[:20]) + (" ..." if len(ids) > 20 else ""))
    return out


def run_seed(cfg, seed, sumo, netconvert, shared, plan, trips, plan_stops, tl_links, end_s):
    """One SUMO run with the seed `seed` in <shared>/seed<seed>/ and its check.

    The nodes, edges, connections, routes, stops and speed signs are the shared files of `shared` (sumo/). The net
    is built again in the run folder when the net has lights, with the light offsets drawn from the seed; with
    no light the shared net is copied. Returns a dict with the check table (column seed), the late departures,
    the acceleration samples, the teleports, the skipped stops, the mean departure delay and the warnings."""
    shared = Path(shared)
    sdir = shared / config.seed_folder(seed)
    sdir.mkdir(parents=True, exist_ok=True)
    n_lights = 0
    if tl_links:
        n_lights = sb.write_tllogic(tl_links, plan, dict(cfg, seed=int(seed)), sdir / "tls.tll.xml")
    if n_lights:
        sb.run_netconvert(netconvert, sdir, "tls.tll.xml", sdir / "netconvert.log", src_dir=shared)
    else:
        shutil.copyfile(shared / "net.net.xml", sdir / "net.net.xml")
    warnings, text = run_sumo(sumo, sdir, end_s, float(cfg.get("fcd_period_s", 1)), int(seed),
                              float(cfg.get("time_to_teleport_s", 900)), shared_dir="..")
    teleports = parse_teleports(text)
    skipped = count_skipped_stops(warnings)
    depart_delay = mean_depart_delay(sdir / "tripinfo.xml")
    gzip_fcd(sdir)
    stopinfo = parse_stopinfo(sdir / "stops_out.xml")
    finished = parse_finished(sdir / "tripinfo.xml")
    fcd = parse_fcd(sdir / "fcd.xml.gz")
    sig = signal_stops(fcd, stopinfo, plan, float(cfg.get("fcd_period_s", 1)))
    check = trip_check(trips, plan_stops, stopinfo, finished, sig)
    check.insert(len(check.columns), "seed", int(seed))
    late, total = late_departures(plan_stops, stopinfo)
    return {"seed": int(seed), "check": check, "late": late, "total": total,
            "acc": fcd["acceleration"].dropna().to_numpy(dtype=float), "teleports": teleports, "skipped": skipped,
            "depart_delay": depart_delay, "warnings": warnings}


def run_step4(cfg):
    """Step 4: the shared SUMO files once, then one run per seed 1, ..., n_seeds into sumo/seed<s>/."""
    line_dir = Path(cfg["line_dir"])
    sumo_dir = line_dir / "sumo"
    sumo = find_binary("sumo", cfg)
    netconvert = find_binary("netconvert", cfg)
    if not sumo or not netconvert:
        raise RuntimeError("SUMO not found: set SUMO_HOME (module sumo/1.22.0 on Euler), put sumo and "
                           "netconvert on the PATH, or give the key sumo_bin")
    version = sumo_version(sumo)
    with_profile = sb.accel_profile_supported(version)

    inp, plan, counts, cong = sb.build_static(line_dir, cfg, netconvert, with_profile)
    trips = inp["trips"]
    plan_stops = sb.stop_plan(trips, inp["stops"], inp["dwell_times"])
    last = trips["arr_s"].max() if trips["arr_s"].notna().any() else trips["dep_s"].max() + 7200
    end_s = float(last) + 3600.0
    tl_links = sb.read_tl_links(sumo_dir / "net.net.xml") if counts["lights"] else {}
    seeds = config.seeds(cfg)
    runs = []
    for s in seeds:
        print("  SUMO run, seed %d of %d" % (s, len(seeds)), flush=True)
        runs.append(run_seed(cfg, s, sumo, netconvert, sumo_dir, plan, trips, plan_stops, tl_links, end_s))

    check = pd.concat([r["check"] for r in runs], ignore_index=True)
    check.to_csv(line_dir / "check.csv", index=False, float_format="%.4f")
    ttt = float(cfg.get("time_to_teleport_s", 900))
    late = sum(r["late"] for r in runs)
    total = sum(r["total"] for r in runs)
    acc = np.concatenate([r["acc"] for r in runs]) if runs else np.zeros(0)
    teleports = sum(r["teleports"] for r in runs)
    skipped = sum(r["skipped"] for r in runs)
    delays = [r["depart_delay"] for r in runs if not np.isnan(r["depart_delay"])]
    depart_delay = float(np.mean(delays)) if delays else float("nan")
    warnings = [w for r in runs for w in r["warnings"]]
    wc = Counter(_normalise_warning(w) for w in warnings)
    lowered = plan[plan["lowered"]]
    pooled = _stat_lines(check, late, total, acc, teleports, skipped, depart_delay, ttt)
    late_share = late / total if total else float("nan")
    d10, d50, d90 = _q(check["diff_s"], (0.1, 0.5, 0.9))
    unfinished = int((~check["finished"]).sum())
    sig_per_trip = check["signal_stops"]

    md = ["# Step 4 check", "",
          "SUMO %s; acceleration of the vehicle type: %s." % (
              ".".join(str(x) for x in version) if version else "unknown",
              "speed-dependent profile" if with_profile else "constant accel (no speed-dependent profile in this SUMO)"),
          "",
          "- Traffic lights: %d (requested %d)" % (counts["lights"], counts["lights_requested"]),
          "- Congested link-hours (variable speed signs): %d, on %d edges" % (len(cong), len(lowered)),
          "- Edges with a lowered speed: %d of %d" % (len(lowered), len(plan))]
    free = dict(zip(plan["link_id"], plan["free_speed"]))
    worst = cong.assign(excess=cong["median_drive_s"] - cong["freeflow_s"]).sort_values("excess", ascending=False)
    for r in worst.head(20).itertuples(index=False):
        md.append("  - %s, hour %d: %.2f -> %.2f m/s (median driving time %.1f s, free-flow %.1f s, %d traversals)"
                  % (r.link_id, r.hour, free[r.link_id], r.speed_mps, r.median_drive_s, r.freeflow_s, r.n))
    md += ["", "## Pooled over %d seeds (%s)" % (len(seeds), ", ".join(str(s) for s in seeds)), ""] + pooled
    for r in runs:
        md += ["", "## Seed %d" % r["seed"], ""]
        md += _stat_lines(r["check"], r["late"], r["total"], r["acc"], r["teleports"], r["skipped"],
                          r["depart_delay"], ttt)
    md += ["", "## SUMO warnings (all seeds)", ""]
    if wc:
        md += ["- %s (%d times)" % (w, c) for w, c in wc.most_common(20)]
    else:
        md.append("- none")
    (line_dir / "check.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    result = dict(counts)
    result.update({"seeds": len(seeds), "unfinished": unfinished, "median_diff_s": d50, "late_share": late_share,
                   "signal_stops": int(sig_per_trip.sum()), "lowered_edges": len(lowered),
                   "congested_link_hours": len(cong), "teleports": teleports, "skipped_stops": skipped,
                   "mean_depart_delay_s": depart_delay,
                   "accel_quantiles": _q(pd.Series(acc), (0.01, 0.05, 0.5, 0.95, 0.99)), "profile": with_profile,
                   "warnings": sum(wc.values())})
    config.append_report(cfg, "Step 4: drive cycles in SUMO", [
        "nodes %d, edges %d (with a congested hour %d), connections %d, bus stops %d, lights %d, "
        "congested link-hours %d" % (
            counts["nodes"], counts["edges"], len(lowered), counts["connections"], counts["bus_stops"],
            counts["lights"], len(cong)),
        "vehicles %d (stops with until %d, without %d)" % (
            counts["vehicles"], counts["stops_with_until"], counts["stops_without_until"]),
        "SUMO runs: %d (seeds %s, folders sumo/seed<s>/); the figures below pool the seeds" % (
            len(seeds), ", ".join(str(s) for s in seeds)),
        "acceleration of the vehicle type: %s; a light that several light links share has the largest of their red times" % (
            "speed-dependent profile" if with_profile else "constant"),
        "arrival at the last stop, SUMO minus twin: median %.1f s (10 %% %.1f, 90 %% %.1f); late departures %.3f" % (
            d50, d10, d90, late_share),
        "signal stops per trip: mean %.2f; a signal stop is a halt of at least %.0f s below %.1f m/s within %.0f m "
        "before the end of an edge with a light, outside the stops at bus stops" % (
            float(sig_per_trip.mean()) if len(sig_per_trip) else float("nan"), SIGNAL_HALT_MIN_S, HALT_SPEED_MPS,
            SIGNAL_ZONE_M),
        "teleports %d; skipped stops %d; mean departure delay %.1f s" % (teleports, skipped, depart_delay),
        "vehicles not finished %d (of %d trip runs); SUMO warnings %d" % (unfinished, len(check), sum(wc.values()))])
    return result
