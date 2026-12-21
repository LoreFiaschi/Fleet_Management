"""Steps 5 and 6: the series of a block, forces, power, energy, state of charge with charging.

Step 5 builds, for each block (bus) and each bus type that may serve the line, the one-second series of the
day from the floating car data of SUMO (blockseries/<block>_<type>_s<seed>.csv.gz) and blocks_km.csv, for each SUMO seed.
Step 6 applies `block_energy` to each series, type and weekly air temperature (energy.csv).
Powers are in kW, forces in N, energies in kWh, times in s.
"""
import functools
import gzip
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import config, laws, loads as loads_mod

SERIES_COLUMNS = ["t", "v", "a", "theta", "x", "y", "n", "F", "Fx", "Pw", "Ptr", "regen_kw", "dist_m", "stand",
                  "terminus", "depot", "dh_km", "above_cap"]
BASE_COLUMNS = ["t", "v", "a", "theta", "x", "y", "n", "dist_m", "stand", "terminus", "depot", "dh_km"]
FORCE_KEYS = ("frontal_area_m2", "cd", "crr", "rot_mass_factor", "eta_drive", "eta_regen", "regen_max_kw",
              "traction_max_kw", "aux_kw", "capacity_pax")
PART_COLUMNS = ["e_drive_kwh", "e_regen_kwh", "e_aux_kwh", "e_hvac_moving_kwh", "e_hvac_standing_kwh", "h_moving", "h_standing"]
ENERGY_COLUMNS = ["block", "type", "seed", "week", "km", "E_kwh", "e_kwh_per_km", "soc_min", "soc_end", "charge_h", "flags"] + PART_COLUMNS
DAY_S = 86400.0


# ---------------------------------------------------------------------------------- floating car data

def read_fcd(path, vehicles=None):
    """DataFrame (vehicle, t, x, y, speed, acceleration, slope, edge, pos) of the floating car data.

    slope is in degrees, as SUMO writes it; edge is the lane id without its index. `vehicles`: a set of
    vehicle ids to keep (None: all).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    t = 0.0
    with opener(path, "rb") as f:
        for ev, el in ET.iterparse(f, events=("start", "end")):
            if ev == "start" and el.tag == "timestep":
                t = float(el.get("time"))
            elif ev == "end" and el.tag == "vehicle":
                vid = el.get("id")
                if vehicles is None or vid in vehicles:
                    lane = el.get("lane", "")
                    rows.append((vid, t, float(el.get("x", "nan")), float(el.get("y", "nan")),
                                 float(el.get("speed")), float(el.get("acceleration", "0")),
                                 float(el.get("slope", "0")), lane.rsplit("_", 1)[0], float(el.get("pos", "nan"))))
                el.clear()
    return pd.DataFrame(rows, columns=["vehicle", "t", "x", "y", "speed", "acceleration", "slope", "edge", "pos"])


def route_distance(edges_cum, edge, pos, v, dt):
    """Distance along the route of floating-car-data rows.

    edges_cum: list of (link_id, distance at the start of the link) in route order. A row on a link of the
    route (searched forward from the last match) has distance start + pos; a row elsewhere (a junction) continues
    the previous distance with speed * dt. The result never decreases.
    """
    d = np.zeros(len(edge))
    ptr = 0
    prev = 0.0
    for i in range(len(edge)):
        j = None
        for k in range(ptr, len(edges_cum)):
            if edges_cum[k][0] == edge[i]:
                j = k
                break
        if j is not None and not math.isnan(pos[i]):
            ptr = j
            prev = max(prev, edges_cum[j][1] + pos[i])
        else:
            prev = prev + v[i] * dt
        d[i] = prev
    return d


# ---------------------------------------------------------------------------------- series of a block

def grade_lookup(seg_route):
    """Function distance along the route (m) -> grade angle theta = arctan(g) (rad) of the link under the bus.

    seg_route: the rows of segments.csv of one route in route order (length_m, and grade g or z_from, z_to).
    A distance before the route takes the first link, one after it the last.
    """
    length = seg_route["length_m"].to_numpy(float)
    if "grade" in seg_route:
        g = seg_route["grade"].to_numpy(float)
    else:
        g = (seg_route["z_to"].to_numpy(float) - seg_route["z_from"].to_numpy(float)) / length
    starts = np.concatenate([[0.0], np.cumsum(length)[:-1]])
    theta = np.arctan(g)

    def at(dist):
        idx = np.searchsorted(starts, np.asarray(dist, dtype=float), side="right") - 1
        return theta[np.clip(idx, 0, len(theta) - 1)]
    return at


def trip_frame(fcd, route_dist, n_loaded, grade_at=None):
    """Base rows of one trip: t, v, a, theta (rad), x, y, n (uncapped), from the rows of its vehicle.

    theta is the grade angle of the link under the bus (`grade_at(route_dist)`, from step 2); SUMO's own slope is
    not used. Without `grade_at` the road is flat.
    """
    n = n_loaded(route_dist) if n_loaded is not None else np.zeros(len(fcd))
    theta = np.asarray(grade_at(route_dist), dtype=float) if grade_at is not None else np.zeros(len(fcd))
    return pd.DataFrame({
        "t": fcd["t"].to_numpy(float), "v": fcd["speed"].to_numpy(float), "a": fcd["acceleration"].to_numpy(float),
        "theta": theta,
        "x": fcd["x"].to_numpy(float), "y": fcd["y"].to_numpy(float), "n": np.asarray(n, dtype=float),
        "terminus": 0})


def depot_split(prev_xy, next_xy, n_rows, cfg, period_s=1.0):
    """Rows of a gap spent on a depot return, or None when the gap is spent standing at the terminus.

    The gap has n_rows rows of `period_s` seconds. It becomes a depot return when it is longer than
    depot_return_gap_min and longer than the two deadhead durations (distance = deadhead_detour times the straight
    line to depot_xy, duration = distance / deadhead_speed_kmh). Returns (n_dh1, n_stay, n_dh2, km1, km2): the rows
    of the run to the depot, of the stay and of the run to the next terminus, and the lengths of the runs (km).
    """
    gap_min = cfg.get("depot_return_gap_min") if cfg else None
    if gap_min is None:
        return None
    speed = float(config.need(cfg, "deadhead_speed_kmh"))
    km1 = deadhead_km(prev_xy[0], prev_xy[1], cfg)
    km2 = deadhead_km(next_xy[0], next_xy[1], cfg)
    d1, d2 = km1 / speed * 3600.0, km2 / speed * 3600.0
    gap_s = n_rows * period_s
    if gap_s <= float(gap_min) * 60.0 or gap_s <= d1 + d2:
        return None
    n1, n2 = int(math.ceil(d1 / period_s - 1e-9)), int(math.ceil(d2 / period_s - 1e-9))
    stay = n_rows - n1 - n2
    if stay < 1:
        return None
    return n1, stay, n2, km1, km2


def assemble_block(trip_frames, period_s=1.0, cfg=None):
    """Series of a block from the base rows of its trips, in order of departure.

    Between two trips the bus stands, v = a = 0, n = 0, at the place where the first trip ended, from its last
    row to the first row of the next trip (rows `terminus` = 1). With `cfg` (depot_return_gap_min, deadhead_speed_kmh,
    depot_xy, deadhead_detour) a gap that `depot_split` turns into a depot return has, in order, the rows of the
    run to the depot (dh_km > 0: the run's km spread evenly over its rows), the stay (depot = 1) and the rows of the
    run to the next terminus; these rows have terminus = 0, v = 0. A row of a trip that is not after the last row
    before it is dropped, so t grows. Adds dist_m (sum of v * period) and stand (v = 0 or a stay or a run).
    Columns: BASE_COLUMNS.
    """
    parts = []
    last_t = None
    for k, f in enumerate(trip_frames):
        if f is None or len(f) == 0:
            continue
        if last_t is not None:
            f = f[f["t"] > last_t]
            if len(f) == 0:
                continue
            tt = np.arange(last_t + period_s, f["t"].iloc[0] - 1e-9, period_s)
            if len(tt):
                prev = parts[-1].iloc[-1]
                gap = pd.DataFrame({"t": tt, "v": 0.0, "a": 0.0, "theta": prev["theta"], "x": prev["x"],
                                    "y": prev["y"], "n": 0.0, "terminus": 1, "depot": 0, "dh_km": 0.0})
                sp = depot_split((prev["x"], prev["y"]), (f["x"].iloc[0], f["y"].iloc[0]), len(tt), cfg, period_s)
                if sp is not None:
                    n1, stay, n2, km1, km2 = sp
                    gap["terminus"] = 0
                    gap.loc[gap.index[:n1], "dh_km"] = km1 / n1 if n1 else 0.0
                    gap.loc[gap.index[n1:n1 + stay], "depot"] = 1
                    gap.loc[gap.index[n1 + stay:], "dh_km"] = km2 / n2 if n2 else 0.0
                parts.append(gap)
        parts.append(f[["t", "v", "a", "theta", "x", "y", "n", "terminus"]].reset_index(drop=True))
        last_t = float(f["t"].iloc[-1])
    if not parts:
        return pd.DataFrame(columns=BASE_COLUMNS)
    s = pd.concat(parts, ignore_index=True)
    for col in ("depot", "dh_km"):
        if col not in s:
            s[col] = 0
    s["depot"] = s["depot"].fillna(0).astype(int)
    s["dh_km"] = s["dh_km"].fillna(0.0).astype(float)
    s["dist_m"] = np.cumsum(s["v"].to_numpy() * period_s)
    idle = (s["terminus"].to_numpy() == 1) | (s["depot"].to_numpy() == 1) | (s["dh_km"].to_numpy() > 0)
    s["stand"] = ((s["v"].to_numpy() <= 1e-9) | idle).astype(int)
    s["terminus"] = s["terminus"].astype(int)
    return s[BASE_COLUMNS]


def count_depot_returns(depot):
    """Number of stays in the depot: the runs of 1 in the column `depot`."""
    d = np.asarray(depot, dtype=int)
    return int(((d[1:] == 1) & (d[:-1] == 0)).sum() + (1 if len(d) and d[0] == 1 else 0))


# ---------------------------------------------------------------------------------- forces and power

def add_forces(base, t, vp, cfg):
    """Series of a block for one bus type: adds F, Fx, Pw, Ptr, regen_kw and caps n at the type's capacity.

    t: the instance's type dict (empty mass `mass`); vp: its vehicle parameters of sim.yaml.
    F = (1 + lambda) m a + m g sin(theta) + crr m g cos(theta) + rho cd A v^2 / 2, m = mass + m_p n;
    Fx = F - crr m g cos(theta); Pw = F v (kW); Ptr = min(Pw, traction_max_kw) / eta_d (Pw >= 0),
    -min(eta_r |Pw|, Pmax) (Pw < 0). above_cap = 1 in a second with Pw > traction_max_kw.
    """
    A = config.need(vp, "frontal_area_m2", "the vehicle parameters")
    cd = config.need(vp, "cd", "the vehicle parameters")
    crr = config.need(vp, "crr", "the vehicle parameters")
    lam = config.need(vp, "rot_mass_factor", "the vehicle parameters")
    eta_d = config.need(vp, "eta_drive", "the vehicle parameters")
    eta_r = config.need(vp, "eta_regen", "the vehicle parameters")
    pmax = config.need(vp, "regen_max_kw", "the vehicle parameters")
    cap_tr = float(config.need(vp, "traction_max_kw", "the vehicle parameters"))
    cap = config.need(vp, "capacity_pax", "the vehicle parameters")
    mp = config.need(cfg, "pax_mass_kg")
    rho = config.need(cfg, "rho_air")
    g = config.need(cfg, "g")
    s = base.copy()
    v = s["v"].to_numpy(float)
    a = s["a"].to_numpy(float)
    th = s["theta"].to_numpy(float)
    n = np.minimum(s["n"].to_numpy(float), float(cap))
    m = float(t["mass"]) + mp * n
    roll = crr * m * g * np.cos(th)
    F = (1.0 + lam) * m * a + m * g * np.sin(th) + roll + 0.5 * rho * cd * A * v ** 2
    Fx = F - roll
    Pw = F * v / 1000.0
    Ptr = np.where(Pw >= 0, np.minimum(Pw, cap_tr) / eta_d, -np.minimum(eta_r * np.abs(Pw), pmax))
    s["n"] = n
    s["F"], s["Fx"], s["Pw"], s["Ptr"] = F, Fx, Pw, Ptr
    s["regen_kw"] = np.where(Ptr < 0, -Ptr, 0.0)
    s["above_cap"] = (Pw > cap_tr).astype(int)
    for col in ("depot", "dh_km"):
        if col not in s:
            s[col] = 0
    return s[SERIES_COLUMNS]


# ---------------------------------------------------------------------------------- step 6

def terminus_kw(cfg):
    """Terminus charging power (kW) of the line; 0 when there is none (null, or a line without an entry)."""
    val = cfg.get("terminus_charge_kw")
    if isinstance(val, dict):
        val = val.get(str(cfg.get("line")), val.get(cfg.get("line")))
    return float(val) if val else 0.0


def deadhead_km(x, y, cfg):
    """Length (km) of a deadhead run from the depot to the point (x, y): detour times the straight line."""
    dx, dy = config.need(cfg, "depot_xy")
    return float(config.need(cfg, "deadhead_detour")) * math.hypot(x - dx, y - dy) / 1000.0


def _soc_path(delta, gain, charging, soc0):
    """SOC_i = SOC_{i-1} + delta_i, and for a charging row with SOC_{i-1} < 1, min(1, ... + gain_i)."""
    n = len(delta)
    if not charging.any():
        return soc0 + np.cumsum(delta)
    soc = np.empty(n)
    prev = soc0
    i = 0
    while i < n:
        j = i
        while j < n and charging[j] == charging[i]:
            j += 1
        if not charging[i]:
            soc[i:j] = prev + np.cumsum(delta[i:j])
            prev = soc[j - 1]
        else:
            for k in range(i, j):
                if prev < 1.0:
                    prev = min(1.0, prev + delta[k] + gain[k])
                else:
                    prev = prev + delta[k]
                soc[k] = prev
        i = j
    return soc


def line_speed_kmh(cfg, t, temp_c):
    """The line's speed v_j (km/h) of the instance generator, only where p_hvac needs it (a MAN type below
    HP_T_DIESEL); None elsewhere."""
    if t.get("name") not in laws.HP_TYPES or temp_c >= laws.HP_T_DIESEL:
        return None
    return float(_lines()[str(cfg["line"])]["v"])


@functools.lru_cache(maxsize=1)
def _lines():
    return laws.read_lines()


def energy_parts(series, ptr, aux, hvac_row, depot, dh, idle, dt, dead_ratio):
    """Split of the block's net battery energy E_kwh (kWh) and of its time (h) into the parts of step 5.

    The rows that carry their own power (not in the depot, not a run to or from it) give e_drive (positive Ptr),
    e_regen (-Ptr while negative, as a positive number), e_aux, and the HVAC energy, e_hvac_moving for v > 0.1 m/s and
    e_hvac_standing otherwise; h_moving and h_standing are the hours of those rows. The energy of the deadhead
    runs is d * e_bar. It is added to the energy parts in the proportion of the trip rows (the rows that are not
    idle: not at a terminus, in the depot or on a run): dead_ratio (the deadhead km over the trip km) times the
    parts of the trip rows. Then
    e_drive - e_regen + e_aux + e_hvac_moving + e_hvac_standing = E_kwh.
    """
    k = dt / 3600.0
    mov = series["v"].to_numpy(float) > 0.1 if "v" in series else series["terminus"].to_numpy(int) != 1   # no v: moving unless at a terminus
    own = ~depot & ~dh
    trip = ~idle
    comp = {"e_drive_kwh": np.maximum(ptr, 0.0), "e_regen_kwh": np.maximum(-ptr, 0.0),
            "e_aux_kwh": np.full(len(ptr), float(aux)), "e_hvac_moving_kwh": np.where(mov, hvac_row, 0.0),
            "e_hvac_standing_kwh": np.where(mov, 0.0, hvac_row)}
    out = {name: float(x[own].sum()) * k + dead_ratio * float(x[trip].sum()) * k for name, x in comp.items()}
    out["h_moving"] = float(mov[own].sum()) * k
    out["h_standing"] = float((~mov)[own].sum()) * k
    return out


def block_energy(series, vparams, temp_c, cfg, t):
    """Step 6 for one block, one bus type and one temperature.

    series: the blockseries DataFrame (SERIES_COLUMNS); vparams: the type's entry of sim.yaml vehicles;
    temp_c: air temperature (C); cfg: sim.yaml values (and `line`); t: the instance's type dict.
    P^b = Ptr + aux + HVAC(T) (HVAC left out while standing at a terminus if hvac_standing is false).
    The deadhead runs at the start and at the end add d * e_bar of energy (e_bar: the block's mean per km over its
    trip rows) and d km. SOC_0 = soc_start, minus the start deadhead; while the bus stands at a terminus and
    SOC < 1 it charges at terminus_charge_kw with the efficiency charge_eff; during a stay in the depot (series
    column `depot`) it has no auxiliary or HVAC power and charges at depot_charge_kw. The rows of a run to or from
    the depot (column `dh_km`, km per row) carry the energy dh_km * e_bar, and their km are added to km.
    The depot-time flag: charge_h exceeds the free time from the return to the depot (last row plus the end deadhead
    run, d_end / deadhead_speed_kmh) to the next start at the depot (first row of the next day less the start run).
    A MAN type below laws.HP_T_DIESEL has the HVAC power of a heat pump, laws.p_hvac(T, name, v_j) (see there).
    Returns dict: pb (kW per row), soc (per row), E_kwh, km, e_kwh_per_km, soc_min, soc_end, charge_h, flags, e_bar
    (the block's mean kWh per km over its trip rows), soc0, d_start_km, d_end_km, and the parts PART_COLUMNS of
    `energy_parts` (E_kwh = e_drive - e_regen + e_aux + e_hvac_moving + e_hvac_standing).
    """
    aux = config.need(vparams, "aux_kw", "the vehicle parameters")
    eta = config.need(cfg, "charge_eff")
    depot_kw = config.need(cfg, "depot_charge_kw")
    soc_start = config.need(cfg, "soc_start")
    soc_lim = config.need(cfg, "soc_min")
    dt = float(cfg.get("fcd_period_s", 1.0))
    eu = laws.USABLE_SHARE * float(t["e_nom"])
    hvac = laws.p_hvac(temp_c, t.get("name"), line_speed_kmh(cfg, t, temp_c))
    term = series["terminus"].to_numpy(int) == 1
    depot = (series["depot"].to_numpy(int) == 1) if "depot" in series else np.zeros(len(series), dtype=bool)
    dhk = series["dh_km"].to_numpy(float) if "dh_km" in series else np.zeros(len(series))
    dh = dhk > 0
    idle = term | depot | dh
    ptr = series["Ptr"].to_numpy(float)
    hvac_on = np.ones(len(series)) if cfg.get("hvac_standing", True) else np.where(term, 0.0, 1.0)
    pb = ptr + aux + hvac * hvac_on
    pb = np.where(depot, 0.0, pb)               # no auxiliary or HVAC power during a stay in the depot

    x = series["x"].to_numpy(float)
    y = series["y"].to_numpy(float)
    t_arr = series["t"].to_numpy(float)
    trip_km = float(series["dist_m"].iloc[-1]) / 1000.0 if len(series) else 0.0
    d_start = deadhead_km(x[0], y[0], cfg) if len(series) else 0.0
    d_end = deadhead_km(x[-1], y[-1], cfg) if len(series) else 0.0
    e_trip = float(pb[~idle].sum()) * dt / 3600.0
    e_bar = e_trip / trip_km if trip_km > 0 else 0.0
    pb = np.where(dh, dhk * e_bar * 3600.0 / dt, pb)     # the energy of a run to or from the depot, d * e_bar, spread over its rows
    e_dead_start, e_dead_end = d_start * e_bar, d_end * e_bar
    e_total = float(pb.sum()) * dt / 3600.0 + e_dead_start + e_dead_end
    km = trip_km + d_start + d_end + float(dhk.sum())
    parts = energy_parts(series, ptr, aux, hvac * hvac_on, depot, dh, idle, dt, (km - trip_km) / trip_km if trip_km > 0 else 0.0)

    soc0 = soc_start - e_dead_start / eu
    p_ch = terminus_kw(cfg)
    delta = -pb * dt / 3600.0 / eu
    term_ch = term if p_ch > 0 else np.zeros(len(series), dtype=bool)
    charging = term_ch | depot
    gain = (np.where(term_ch, eta * p_ch * dt / 3600.0 / eu, 0.0)
            + np.where(depot, eta * depot_kw * dt / 3600.0 / eu, 0.0))
    soc = _soc_path(delta, gain, charging, soc0)
    soc_end = (soc[-1] if len(soc) else soc0) - e_dead_end / eu
    soc_min = float(min(soc0, soc.min() if len(soc) else soc0, soc_end))
    charge_h = max(0.0, eu * (soc_start - soc_end) / (eta * depot_kw))
    flags = []
    if soc_min < soc_lim:
        flags.append("soc_min")
    if len(series):
        v_dh = float(config.need(cfg, "deadhead_speed_kmh"))
        free_h = (t_arr[0] + DAY_S - t_arr[-1]) / 3600.0 - (d_start + d_end) / v_dh   # return to the depot -> next start at the depot
        if charge_h > free_h:
            flags.append("depot_time")
    return {"pb": pb, "soc": soc, "E_kwh": e_total, "km": km,
            "e_kwh_per_km": e_total / km if km > 0 else float("nan"), "soc_min": soc_min,
            "soc_end": float(soc_end), "charge_h": float(charge_h), "flags": flags, "e_bar": e_bar,
            "soc0": float(soc0), "d_start_km": d_start, "d_end_km": d_end, **parts}


# ---------------------------------------------------------------------------------- the steps

def _read_line_tables(cfg):
    d = {"blocks": "blocks.csv", "trips": "trips.csv", "segments": "segments.csv", "stops": "stops.csv"}
    out = {}
    for k, name in d.items():
        p = config.in_path(cfg, name)
        if not os.path.isfile(p):
            raise FileNotFoundError("Missing %s: run the steps blocks, segments (and sumo) first." % p)
        out[k] = pd.read_csv(p, dtype={"departure_id": str, "route_id": str, "link_id": str, "stop_id": str,
                                       "first_stop": str, "last_stop": str})
    return out


def build_trip_frames(cfg, tables=None, lookup=None, fcd=None, seed=1, factors=None):
    """Base rows of every trip of the line for one SUMO seed: dict bus -> list of (departure id, DataFrame) in the
    order of the block (BASE rows of `trip_frame`: t, v, a, theta, x, y, n, terminus). fcd: the floating car data of
    that seed (default: read sumo/seed<seed>/fcd.xml.gz). The loads of a departure are multiplied by its load factor
    (spec 0.10, `loads.load_factor`, sigma = load_spread_sigma); factors: a list that receives one dict
    (FACTOR_COLUMNS) per departure."""
    sigma = config.load_spread_sigma(cfg)
    tb = tables or _read_line_tables(cfg)
    trips, seg, stops, blocks = tb["trips"], tb["segments"], tb["stops"], tb["blocks"]
    if lookup is None:
        lp = config.in_path(cfg, "loads.csv")
        loads = (pd.read_csv(lp, dtype={"route": str, "stop": str}) if os.path.isfile(lp)
                 else pd.DataFrame(columns=loads_mod.LOAD_COLUMNS))
        if "stop_order" not in loads.columns:
            loads["stop_order"] = 0
        lookup = loads_mod.LoadLookup(loads, stops)
    if fcd is None:
        p = config.fcd_path(cfg, seed)
        if not os.path.isfile(p):
            raise FileNotFoundError("Missing %s: run the step sumo first." % p)
        fcd = read_fcd(p, set(blocks["departure_id"].astype(str)))
    period = float(cfg.get("fcd_period_s", 1.0))
    edges = {}
    grade_at = {}
    for r, g in seg.sort_values(["route_id", "order"], kind="stable").groupby("route_id", sort=False):
        cum = np.concatenate([[0.0], np.cumsum(g["length_m"].to_numpy(float))[:-1]])
        edges[str(r)] = list(zip(g["link_id"].astype(str), cum))
        grade_at[str(r)] = grade_lookup(g)
    hour = {str(d): int(math.floor(float(s) / 3600.0)) for d, s in zip(trips["departure_id"], trips["dep_s"])}
    by_dep = {str(k): g.sort_values("t") for k, g in fcd.groupby("vehicle", sort=False)}
    out = {}
    for bus, g in blocks.sort_values(["bus", "order"], kind="stable").groupby("bus", sort=True):
        items = []
        for did, route in zip(g["departure_id"].astype(str), g["route_id"].astype(str)):
            f = by_dep.get(did)
            if f is None or route not in edges:
                continue
            rd = route_distance(edges[route], f["edge"].tolist(), f["pos"].to_numpy(float),
                                f["speed"].to_numpy(float), period)
            h = hour.get(did, 0)
            fac = 1.0
            if route in lookup.stops:
                nbar = lookup.mean_over_stops(route, h)
                fac = loads_mod.load_factor(seed, did, nbar, sigma)
                if factors is not None:
                    factors.append({"departure": did, "seed": seed, "nbar": nbar, "factor": fac})
            items.append((did, trip_frame(f, rd, (lambda d, r=route, h=h, k=fac: k * lookup.at_distance(r, h, d))
                                          if route in lookup.stops else None, grade_at[route])))
        out[int(bus)] = items
    return out


def build_block_series(cfg, tables=None, lookup=None, fcd=None, seed=1, factors=None):
    """Base series (before forces) of every block of the line for one SUMO seed, uncut: dict bus -> DataFrame
    (BASE_COLUMNS). See `build_trip_frames`."""
    period = float(cfg.get("fcd_period_s", 1.0))
    frames = build_trip_frames(cfg, tables, lookup, fcd, seed, factors)
    return {bus: assemble_block([f for _, f in items], period, cfg) for bus, items in frames.items()}


# ---------------------------------------------------------------------------------- blocks longer than the range

SPLIT_COLUMNS = ["type", "part", "block", "trips", "flag"]
FLAG_SINGLE = "single_trip_over_range"


def _first_cut(items, vp, t, cfg, temp_c):
    """Index k of the first trip of `items` (list of (departure id, trip frame), one block in order) after which the
    state of charge, less the deadhead run from the trip's last stop to the depot at the block's mean kWh per km,
    falls below soc_min; None when the block fits. The walk is that of step 6 (depot returns and their charging)."""
    period = float(cfg.get("fcd_period_s", 1.0))
    lim = float(config.need(cfg, "soc_min"))
    eu = laws.USABLE_SHARE * float(t["e_nom"])
    frames = [f for _, f in items]
    s = assemble_block(frames, period, cfg)
    if len(s) == 0:
        return None
    s = add_forces(s, t, vp, cfg)
    r = block_energy(s, vp, temp_c, cfg, t)
    soc = np.asarray(r["soc"], dtype=float)
    runmin = np.minimum.accumulate(soc)
    tt = s["t"].to_numpy(float)
    x, y = s["x"].to_numpy(float), s["y"].to_numpy(float)
    last = -math.inf
    for k, f in enumerate(frames):
        if f is None or len(f) == 0:
            continue
        end = float(f["t"].iloc[-1])
        if end <= last:
            continue                          # the rows of this trip were dropped by assemble_block
        last = end
        i = min(int(np.searchsorted(tt, end)), len(tt) - 1)
        back = deadhead_km(x[i], y[i], cfg) * r["e_bar"] / eu
        if min(runmin[i], soc[i] - back) < lim:
            return k
    return None


def split_block(items, vp, t, cfg, temp_c):
    """The parts of one block for one bus type: list of (items, flagged). The block is cut before the first trip that
    the range does not cover; the trips from the cut on form a new block that starts from the depot with soc_start and
    may be cut again. A first trip that the range does not cover stays alone in a flagged part."""
    parts = []
    rest = list(items)
    while rest:
        k = _first_cut(rest, vp, t, cfg, temp_c)
        if k is None:
            parts.append((rest, False))
            break
        if k == 0:
            parts.append((rest[:1], True))
            rest = rest[1:]
        else:
            parts.append((rest[:k], False))
            rest = rest[k:]
    return parts


def split_temperature(cfg, t, temps=None):
    """The weekly temperature (C) at which the blocks of the bus type `t` are split: the one of the 52 weekly
    temperatures with the largest HVAC power laws.p_hvac(T, name, v_j) of the type on the line (v_j: the line's speed),
    since the temperature enters the energy of a block only through the HVAC power; the coldest of them on a tie."""
    temps = [float(x) for x in (laws.read_weekly_temperature() if temps is None else temps)]
    line = str(cfg.get("line"))
    v = float(_lines()[line]["v"]) if line in _lines() else None
    best = None
    for x in sorted(temps):
        p = laws.p_hvac(x, t.get("name"), v)
        if best is None or p > best[0] + 1e-12:
            best = (p, x)
    return best[1]


def split_temperatures(cfg, types):
    """Dict type key -> the temperature of `split_temperature`, for the report."""
    return {laws.type_key(t): split_temperature(cfg, t) for t in types}


def compute_splits(cfg, trip_frames, types, temp_c=None):
    """blocks_split.csv rows (SPLIT_COLUMNS) for the bus types: every block of `trip_frames` (dict bus -> list of
    (departure id, frame), seed 1) split, for each bus type, at the weekly temperature of its largest HVAC power
    (`split_temperature`), or at `temp_c` for every type when it is given. A block that needs no cut keeps its name
    (the bus number); the parts of a cut block are <block>.1, <block>.2, ... The temperature of each type is in
    ``df.attrs["temp_c"]`` (dict type key -> C)."""
    chosen = {}
    rows = []
    for t in types:
        key = laws.type_key(t)
        vp = config.vehicle(cfg, key)
        tc = float(temp_c) if temp_c is not None else split_temperature(cfg, t)
        chosen[key] = tc
        for bus, items in trip_frames.items():
            items = [(d, f) for d, f in items if f is not None and len(f) > 0]
            if not items:
                continue
            parts = split_block(items, vp, t, cfg, tc)
            for j, (its, flagged) in enumerate(parts, start=1):
                rows.append({"type": key, "part": str(bus) if len(parts) == 1 else "%s.%d" % (bus, j), "block": bus,
                             "trips": ";".join(d for d, _ in its), "flag": FLAG_SINGLE if flagged else ""})
    df = pd.DataFrame(rows, columns=SPLIT_COLUMNS)
    df.attrs["temp_c"] = chosen
    return df


def split_summary(df):
    """Lines of report.md: the number of cuts and of flagged parts per bus type (DataFrame of SPLIT_COLUMNS)."""
    if len(df) == 0:
        return ["blocks_split.csv: no block"]
    out = []
    for key, g in df.groupby("type", sort=True):
        out.append("type %s: %d blocks, %d parts, %d cuts, %d parts with a single trip over the range"
                   % (key, g["block"].nunique(), len(g), len(g) - g["block"].nunique(), int((g["flag"].fillna("") != "").sum())))
    return out


KM_COLUMNS = ["block", "type", "seed", "trip_km", "deadhead_km", "depot_returns", "s_above_cap"]
FACTOR_COLUMNS = ["departure", "seed", "nbar", "factor"]


def factor_summary(df):
    """Mean and coefficient of variation of the load factors (DataFrame of FACTOR_COLUMNS), and a report line."""
    if len(df) == 0:
        return "load factors: none (no departure with load data)"
    f = df["factor"].to_numpy(float)
    m = float(f.mean())
    cv = float(f.std(ddof=1) / m) if len(f) > 1 and m > 0 else float("nan")
    return "load factors (load_factors.csv, %d rows): mean %.3f, coefficient of variation %.3f" % (len(f), m, cv)


def _load_lookup(cfg, tb):
    lp = config.in_path(cfg, "loads.csv")
    loads = (pd.read_csv(lp, dtype={"route": str, "stop": str}) if os.path.isfile(lp)
             else pd.DataFrame(columns=loads_mod.LOAD_COLUMNS))
    if "stop_order" not in loads.columns:
        loads["stop_order"] = 0
    return loads_mod.LoadLookup(loads, tb["stops"])


def iter_seed_series(cfg, tables=None, lookup=None, fcd=None):
    """Step 5, one SUMO seed at a time. Yields (seed, base series, series, km rows) for the seeds 1, ..., n_seeds:
    base series: dict part -> DataFrame (BASE_COLUMNS), the parts of the first bus type; series: list of
    (part, type, DataFrame of SERIES_COLUMNS); km rows: dicts of blocks_km.csv (KM_COLUMNS). A part is a block of
    step 1, or a piece of it when it is longer than the range of the type (`compute_splits`, Step 6 of the spec): the
    cuts come from the trips of seed 1 and hold for every seed; blocks_split.csv is written first. The files
    blockseries/<part>_<type>_s<seed>.csv.gz are written here. fcd: None (read sumo/seed<s>/fcd.xml.gz), a dict
    seed -> DataFrame, or one DataFrame for every seed."""
    line = cfg["line"]
    types = laws.types_for_line(line)
    for t in types:
        vp = config.vehicle(cfg, laws.type_key(t))
        for k in FORCE_KEYS:
            config.need(vp, k, "vehicles.%s of sim.yaml" % laws.type_key(t))
    config.need(cfg, "depot_xy")
    tb = tables or _read_line_tables(cfg)
    lookup = lookup if lookup is not None else _load_lookup(cfg, tb)
    folder = config.out_path(cfg, "blockseries")
    os.makedirs(folder, exist_ok=True)
    period = float(cfg.get("fcd_period_s", 1.0))
    fac_rows = []
    split = None                                  # type -> list of (part, [departure ids])
    for seed in config.seeds(cfg):
        f = fcd.get(seed) if isinstance(fcd, dict) else fcd
        frames = build_trip_frames(cfg, tb, lookup, f, seed, fac_rows)
        if split is None:
            sdf = compute_splits(cfg, frames, types)
            sdf.to_csv(config.out_path(cfg, "blocks_split.csv"), index=False)
            split = {}
            for r in sdf.itertuples(index=False):
                split.setdefault(r.type, []).append((r.part, str(r.trips).split(";")))
        by_dep = {d: fr for items in frames.values() for d, fr in items}
        pd.DataFrame(fac_rows, columns=FACTOR_COLUMNS).to_csv(config.out_path(cfg, "load_factors.csv"), index=False)
        km_rows = []
        series = []
        base = {}
        cache = {}
        for ti, t in enumerate(types):
            key = laws.type_key(t)
            vp = config.vehicle(cfg, key)
            for part, dids in split.get(key, []):
                ck = tuple(dids)
                if ck not in cache:
                    cache[ck] = assemble_block([by_dep.get(d) for d in dids], period, cfg)
                b = cache[ck]
                if len(b) == 0:
                    continue
                if ti == 0:
                    base[part] = b
                s = add_forces(b, t, vp, cfg)
                s.to_csv(os.path.join(folder, "%s_%s_s%d.csv.gz" % (part, key, seed)), index=False)
                d = (deadhead_km(s["x"].iloc[0], s["y"].iloc[0], cfg) + deadhead_km(s["x"].iloc[-1], s["y"].iloc[-1], cfg)
                     + float(s["dh_km"].sum()))
                km_rows.append({"block": part, "type": key, "seed": seed, "trip_km": float(s["dist_m"].iloc[-1]) / 1000.0,
                                "deadhead_km": d, "depot_returns": count_depot_returns(s["depot"]),
                                "s_above_cap": float(s["above_cap"].sum()) * period})
                series.append((part, t, s))
        yield seed, base, series, km_rows


def energy_rows(cfg, series, seed, temps=None):
    """Step 6 rows (dicts of ENERGY_COLUMNS) of the series (bus, type, DataFrame) of one seed, 52 weeks each."""
    temps = laws.read_weekly_temperature() if temps is None else temps
    rows = []
    for bus, t, s in series:
        key = laws.type_key(t)
        vp = config.vehicle(cfg, key)
        for w, temp in enumerate(temps, start=1):
            r = block_energy(s, vp, float(temp), cfg, t)
            rows.append({"block": bus, "type": key, "seed": seed, "week": w, "km": r["km"], "E_kwh": r["E_kwh"],
                         "e_kwh_per_km": r["e_kwh_per_km"], "soc_min": r["soc_min"], "soc_end": r["soc_end"],
                         "charge_h": r["charge_h"], "flags": ";".join(r["flags"]), **{c: r[c] for c in PART_COLUMNS}})
    return rows


def run_series(cfg, tables=None, lookup=None, fcd=None):
    """Step 5: blockseries files and blocks_km.csv for every seed.

    Returns (base, series): base is a dict seed -> (dict bus -> base series); series is the list of
    (bus, type, DataFrame, seed) of all seeds (it holds every series in memory; `run` goes one seed at a time)."""
    base_all = {}
    series_all = []
    km_rows = []
    for seed, base, series, km in iter_seed_series(cfg, tables, lookup, fcd):
        base_all[seed] = base
        series_all += [(bus, t, s, seed) for bus, t, s in series]
        km_rows += km
    pd.DataFrame(km_rows, columns=KM_COLUMNS).to_csv(config.out_path(cfg, "blocks_km.csv"), index=False)
    return base_all, series_all


def run_energy_table(cfg, series):
    """Step 6 over the series (bus, type, DataFrame, seed), the 52 weekly temperatures: energy.csv."""
    temps = laws.read_weekly_temperature()
    rows = []
    for seed in sorted({x[3] for x in series}):
        rows += energy_rows(cfg, [(b, t, s) for b, t, s, sd in series if sd == seed], seed, temps)
    df = pd.DataFrame(rows, columns=ENERGY_COLUMNS)
    df.to_csv(config.out_path(cfg, "energy.csv"), index=False)
    return df


def run(cfg):
    """Steps 5 and 6: the loads (if loads.csv is missing), then for each seed the series and the energy.

    Writes blockseries/, blocks_km.csv and energy.csv (every table has a column seed)."""
    if not os.path.isfile(config.in_path(cfg, "loads.csv")):
        loads_mod.run(cfg)
    temps = laws.read_weekly_temperature()
    km_rows, en_rows = [], []
    n_blocks = 0
    types = set()
    returns = 0
    above = 0
    for seed, base, series, km in iter_seed_series(cfg):
        print("  seed %d: %d blocks" % (seed, len(base)), flush=True)
        km_rows += km
        en_rows += energy_rows(cfg, series, seed, temps)
        if seed == config.seeds(cfg)[0]:
            n_blocks = len(base)
            returns = sum(count_depot_returns(x["depot"]) for _, t, x in series if t is series[0][1])
        types |= {laws.type_key(t) for _, t, _ in series}
        above += sum(int(x["above_cap"].sum()) for _, _, x in series)
    pd.DataFrame(km_rows, columns=KM_COLUMNS).to_csv(config.out_path(cfg, "blocks_km.csv"), index=False)
    df = pd.DataFrame(en_rows, columns=ENERGY_COLUMNS)
    df.to_csv(config.out_path(cfg, "energy.csv"), index=False)
    flagged = df[df["flags"] != ""]
    sp_path = config.out_path(cfg, "blocks_split.csv")
    split_lines = split_summary(pd.read_csv(sp_path, dtype={"part": str, "block": str, "flag": str})) \
        if os.path.isfile(sp_path) else ["blocks_split.csv: none"]
    config.append_report(cfg, "Steps 5 and 6: power, energy, state of charge", [
        "blocks longer than the range, cut with seed 1 at the weekly temperature of the largest HVAC power of each type (%s) (blocks_split.csv):"
        % ", ".join("%s %.2f C" % kv for kv in sorted(split_temperatures(cfg, laws.types_for_line(cfg["line"])).items()))] + split_lines + [
        "seeds: %d; blocks (parts) with a series: %d; bus types: %s" % (len(config.seeds(cfg)), n_blocks, ", ".join(sorted(types))),
        "rows of energy.csv: %d (blocks x types x seeds x 52 weeks)" % len(df),
        "depot returns (seed 1, all blocks, first type): %d; seconds above the traction cap (all blocks, types and seeds): %d"
        % (returns, above),
        "rows with a flag: %d (%s)" % (len(flagged), ", ".join(sorted(set(";".join(flagged["flags"]).split(";")) - {""}))
                                      if len(flagged) else "none"),
        "mean energy per km (kWh/km): %.3f" % df["e_kwh_per_km"].mean() if len(df) else "no block",
        factor_summary(pd.read_csv(config.out_path(cfg, "load_factors.csv")))
        if os.path.isfile(config.out_path(cfg, "load_factors.csv")) else "load factors: none",
    ])
    return df
