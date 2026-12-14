"""Streaming readers of the twin's files: network, transit schedule, events.

The readers use xml.etree.ElementTree.iterparse and free elements as they go. The events reader
decompresses .xml.zst through the module zstandard when it is importable, otherwise through the
command `zstd -dc`.
"""
import contextlib
import gzip
import os
import pickle
import subprocess
import xml.etree.ElementTree as ET

SCENARIO = "zurich_scenario"
NETWORK_FILE = "zurich_network.xml.gz"
SCHEDULE_FILE = "zurich_transit_schedule.xml.gz"
EVENTS_NAMES = ("output_events.xml.zst", "output_events.xml.gz", "output_events.xml")
EVENTS_SUBDIR = "simulation_output"
EVENTS_CACHE = "events_line.pkl"
CLEAR_EVERY = 50000
DRIVER_PREFIX = "pt_"
CACHE_VERSION = 2
OUTPUT_CONFIG = "output_config.xml"


# ---------------------------------------------------------------------------- files

def network_path(cfg):
    return os.path.join(cfg["twin_data"], SCENARIO, NETWORK_FILE)


def schedule_path(cfg):
    return os.path.join(cfg["twin_data"], SCENARIO, SCHEDULE_FILE)


def events_path(cfg):
    """Path of the events file, or None when none of the known names exists."""
    folder = os.path.join(cfg["twin_data"], SCENARIO, EVENTS_SUBDIR)
    for name in EVENTS_NAMES:
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            return p
    return None


@contextlib.contextmanager
def open_binary(path):
    """Binary file object of a plain, .gz or .zst file."""
    if path.endswith(".gz"):
        f = gzip.open(path, "rb")
        try:
            yield f
        finally:
            f.close()
    elif path.endswith(".zst"):
        try:
            import zstandard
        except ImportError:
            zstandard = None
        if zstandard is not None:
            raw = open(path, "rb")
            try:
                reader = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
                yield reader
            finally:
                raw.close()
        else:
            proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
            try:
                yield proc.stdout
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.stdout.close()
                proc.wait()
    else:
        f = open(path, "rb")
        try:
            yield f
        finally:
            f.close()


def parse_hms(text):
    """'HH:MM:SS' (hours may exceed 23) to seconds. None for a missing value."""
    if text is None or text == "":
        return None
    parts = text.split(":")
    h, m = int(parts[0]), int(parts[1])
    s = float(parts[2]) if len(parts) > 2 else 0.0
    sec = h * 3600 + m * 60 + s
    return int(sec) if sec == int(sec) else sec


# ---------------------------------------------------------------------------- iteration

def iter_start(source, tags, containers=()):
    """Yield (tag, attrib) of every element whose tag is in `tags`, at its start tag.

    Elements that hold the matched ones (`containers`) are emptied from time to time, so the memory
    stays small. Child elements of the matched ones are not available (only attributes are).
    """
    held = {}
    n = 0
    for _, elem in ET.iterparse(source, events=("start",)):
        tag = elem.tag
        if tag in containers:
            held[tag] = elem
        elif tag in tags:
            yield tag, dict(elem.attrib)
            n += 1
            if n % CLEAR_EVERY == 0:
                for c in held.values():
                    c.clear()


# ---------------------------------------------------------------------------- network

def read_network(path):
    """Return (nodes, links).

    nodes: id -> (x, y, z) with z None when the node has no height.
    links: id -> dict(from, to, length, freespeed, permlanes, modes, speed_factor, traffic_light).
      freespeed is the attribute as written; speed_factor is the link attribute speedFactor (1.0 if absent);
      traffic_light is the link attribute of that name (False if absent). The twin's effective free speed
      is freespeed * speed_factor (see effective_freespeed).
    The link attributes are <attributes><attribute name="..." class="...">value</attribute></attributes>.
    """
    nodes, links = {}, {}
    held = {}
    cur = None          # attributes of the link being read
    cur_attr = {}
    n = 0
    with open_binary(path) as f:
        for ev, elem in ET.iterparse(f, events=("start", "end")):
            tag = elem.tag
            if ev == "start":
                if tag == "link":
                    cur = dict(elem.attrib)
                    cur_attr = {}
                elif tag in ("nodes", "links"):
                    held[tag] = elem
                continue
            if tag == "attribute":
                if cur is not None and elem.get("name") in ("speedFactor", "traffic_light"):
                    cur_attr[elem.get("name")] = (elem.text or "").strip()
            elif tag == "node":
                z = elem.get("z")
                nodes[elem.get("id")] = (float(elem.get("x")), float(elem.get("y")),
                                         float(z) if z not in (None, "") else None)
                elem.clear()
            elif tag == "link":
                a = cur
                sf = cur_attr.get("speedFactor")
                links[a["id"]] = {
                    "from": a["from"], "to": a["to"],
                    "length": float(a["length"]),
                    "freespeed": float(a["freespeed"]),
                    "permlanes": float(a.get("permlanes", 1.0)),
                    "modes": a.get("modes", ""),
                    "speed_factor": float(sf) if sf not in (None, "") else 1.0,
                    "traffic_light": cur_attr.get("traffic_light", "").lower() == "true",
                }
                cur = None
                elem.clear()
                n += 1
                if n % CLEAR_EVERY == 0 and "links" in held:
                    held["links"].clear()
    return nodes, links


def effective_freespeed(link):
    """The speed the twin uses on a link: freespeed times speedFactor (1 if absent)."""
    return link["freespeed"] * link.get("speed_factor", 1.0)


# ---------------------------------------------------------------------------- schedule

def read_schedule(path, line_name):
    """Read the stop facilities and the transit line(s) whose name is `line_name`.

    Returns a dict:
      facilities: id -> dict(x, y, link, name)   (name: the attribute `name`, "" if absent)
      line_ids:   list of the ids of the matching transitLine elements
      routes:     route_id -> dict(line_id, mode, profile=[(stop_id, arr_s, dep_s)], links=[link ids])
      departures: list of dict(id, route_id, time_s, vehicle)
    Only routes with transportMode 'bus' are kept.
    """
    facilities = {}
    line_ids, routes, departures = [], {}, []
    with open_binary(path) as f:
        for event, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag
            if tag == "stopFacility":
                facilities[elem.get("id")] = {"x": float(elem.get("x")), "y": float(elem.get("y")),
                                              "link": elem.get("linkRefId"), "name": elem.get("name") or ""}
                elem.clear()
            elif tag == "transitLine":
                if elem.get("name") == line_name:
                    line_ids.append(elem.get("id"))
                    for r in elem.findall("transitRoute"):
                        mode = (r.findtext("transportMode") or "").strip()
                        if mode != "bus":
                            continue
                        rid = r.get("id")
                        profile = []
                        rp = r.find("routeProfile")
                        if rp is not None:
                            for s in rp.findall("stop"):
                                profile.append((s.get("refId"), parse_hms(s.get("arrivalOffset")),
                                                parse_hms(s.get("departureOffset"))))
                        links = []
                        rt = r.find("route")
                        if rt is not None:
                            links = [l.get("refId") for l in rt.findall("link")]
                        routes[rid] = {"line_id": elem.get("id"), "mode": mode, "profile": profile, "links": links}
                        deps = r.find("departures")
                        if deps is not None:
                            for d in deps.findall("departure"):
                                departures.append({"id": d.get("id"), "route_id": rid,
                                                   "time_s": parse_hms(d.get("departureTime")),
                                                   "vehicle": d.get("vehicleRefId")})
                elem.clear()
    return {"facilities": facilities, "line_ids": line_ids, "routes": routes, "departures": departures}


# ---------------------------------------------------------------------------- events

def read_line_events(path, line_ids, max_events=None):
    """Read the events of the vehicles of the line, as a stream.

    A vehicle belongs to the line from its TransitDriverStarts event (transitLineId in `line_ids`) on.
    Returns a dict:
      n_events:      number of events read
      n_line_events: number of events kept (of the line's vehicles, of the five types)
      deps: departure_id -> dict(route_id, vehicle, start_s, arrivals=[(facility, t)],
                                 departs=[(facility, t)], links=[(link, t_enter, t_leave)],
                                 persons=[(t, +1 or -1)])
    persons: the PersonEntersVehicle (+1) and PersonLeavesVehicle (-1) events of the vehicle, in file
    order, without the driver (a person whose id begins with `pt_`).
    Link rows hold complete traversals only: an `entered link` followed by the `left link` of the
    same link. The first and the last link of a trip have no such pair.
    """
    line_ids = set(line_ids)
    veh_dep = {}
    deps = {}
    cur = {}          # vehicle -> (link, t_enter)
    n_events = 0
    n_kept = 0
    root = None
    with open_binary(path) as f:
        for _, elem in ET.iterparse(f, events=("start",)):
            if elem.tag != "event":
                if root is None:
                    root = elem
                continue
            n_events += 1
            a = elem.attrib
            typ = a.get("type")
            if typ == "TransitDriverStarts":
                if a.get("transitLineId") in line_ids:
                    did = a["departureId"]
                    veh_dep[a["vehicleId"]] = did
                    cur.pop(a["vehicleId"], None)
                    deps[did] = {"route_id": a.get("transitRouteId"), "vehicle": a["vehicleId"],
                                 "start_s": float(a["time"]), "arrivals": [], "departs": [], "links": [],
                                 "persons": []}
                    n_kept += 1
            elif typ in ("PersonEntersVehicle", "PersonLeavesVehicle"):
                did = veh_dep.get(a.get("vehicle"))
                if did is not None:
                    n_kept += 1
                    if not a.get("person", "").startswith(DRIVER_PREFIX):
                        deps[did]["persons"].append((float(a["time"]), 1 if typ == "PersonEntersVehicle" else -1))
            elif typ in ("entered link", "left link", "VehicleArrivesAtFacility", "VehicleDepartsAtFacility"):
                veh = a.get("vehicle")
                did = veh_dep.get(veh)
                if did is not None:
                    n_kept += 1
                    t = float(a["time"])
                    d = deps[did]
                    if typ == "entered link":
                        cur[veh] = (a["link"], t)
                    elif typ == "left link":
                        c = cur.pop(veh, None)
                        if c is not None and c[0] == a["link"]:
                            d["links"].append((c[0], c[1], t))
                    elif typ == "VehicleArrivesAtFacility":
                        d["arrivals"].append((a["facility"], t))
                    else:
                        d["departs"].append((a["facility"], t))
            if n_events % CLEAR_EVERY == 0 and root is not None:
                root.clear()
            if max_events is not None and n_events >= max_events:
                break
    return {"n_events": n_events, "n_line_events": n_kept, "deps": deps}


def load_line_events(cfg, line_ids):
    """Events of the line's vehicles, from the cache in the line folder when it matches.

    Returns None when max_events is 0 or the events file does not exist. The cache is
    <line_dir>/events_line.pkl (confidential like every other output).
    """
    max_events = cfg.get("max_events")
    if max_events is not None and int(max_events) == 0:
        return None
    path = events_path(cfg)
    if path is None:
        return None
    st = os.stat(path)
    key = {"version": CACHE_VERSION, "size": st.st_size, "mtime": int(st.st_mtime), "max_events": max_events,
           "line_ids": sorted(line_ids)}
    cache = os.path.join(cfg["line_dir"], EVENTS_CACHE)
    read_from = cache
    if not os.path.isfile(read_from) and cfg.get("base_line_dir"):
        read_from = os.path.join(cfg["base_line_dir"], EVENTS_CACHE)      # a tagged run reads the untagged cache
    if os.path.isfile(read_from):
        try:
            with open(read_from, "rb") as f:
                data = pickle.load(f)
            if data.get("key") == key:
                return data["events"]
        except Exception:
            pass
    ev = read_line_events(path, line_ids, None if max_events is None else int(max_events))
    with open(cache, "wb") as f:
        pickle.dump({"key": key, "events": ev}, f)
    return ev


def line_data(cfg):
    """The transit schedule of the line (facilities, routes, departures)."""
    return read_schedule(schedule_path(cfg), cfg["line"])


def read_sample_size(path):
    """The sample size sigma of the simulated population: parameter sampleSize of the module eqasim.

    `path` is output_config.xml (plain or .gz). Raises a ValueError that names the file if the parameter is missing.
    """
    with open_binary(path) as f:
        root = ET.parse(f).getroot()
    for module in root.iter("module"):
        if module.get("name") == "eqasim":
            for param in module.iter("param"):
                if param.get("name") == "sampleSize":
                    return float(param.get("value"))
    raise ValueError("No parameter sampleSize in the module eqasim of %s" % path)


def sample_size(cfg):
    """sigma from the twin's output_config.xml."""
    return read_sample_size(os.path.join(cfg["twin_data"], SCENARIO, EVENTS_SUBDIR, OUTPUT_CONFIG))
