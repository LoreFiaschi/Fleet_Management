"""Step 8: the states and the failures of the components of a fleet over one realisation (many runs at once).

A `Model` holds plain arrays: the schedule (x, m, r, r_cycles), the initial and replacement states of the instance (in
percent of each cell's limit), the factor that converts the daily damage of step 7 into the instance's units, the
daily damage tables of step 7 per line and bus type, and the off-mission law of the battery. `model_from_instance`
builds it from the library's config and a schedule; the tests build it by hand.

Cells (components): 0 battery, 1 inverter, 2 steer tires, 3 drive-1 tires, 4 drive-2 tires. Units: one battery, one
inverter, 2 steer tires, 4 tires of drive 1, 4 tires of drive 2 per bus (12 slots; a slot of a cell that does not
exist, the drive-2 axle of a one-drive-axle bus, is not valid).
"""
import csv
import math
from dataclasses import dataclass, field

import numpy as np

BAT, INV, STEER, DRIVE1, DRIVE2 = range(5)
CAL = 5                                                     # slot of the battery's calendar fade in a damage table
KINDS = ("battery", "inverter", "tire_steer", "tire_drive1", "tire_drive2")
N_TIRES = (1, 1, 2, 4, 4)                                   # units of a cell on one bus (n_a for the tires)
UNIT_CELL = np.repeat(np.arange(5), N_TIRES)                # cell of each of the 12 unit slots
UNIT_INDEX = np.concatenate([np.arange(n) for n in N_TIRES])  # position of a slot inside its cell
U = len(UNIT_CELL)
DAYS = 7
WEIBULL_P15 = math.log(1.0 / 0.85)                          # P(S <= 1) = 0.15
DEFAULT_SHAPE = {"Si": 5.0, "SiC": 3.0}


# ---------------------------------------------------------------------------
# The three factor laws
# ---------------------------------------------------------------------------
def draw_gamma_factor(rng, size, cv):
    """Fade-rate factor of a battery: Gamma(shape 1/cv^2, scale cv^2), mean 1, coefficient of variation cv."""
    return rng.gamma(1.0 / cv ** 2, cv ** 2, size)


def draw_ig_factor(rng, size, cv):
    """Wear-rate factor of a tire: inverse Gaussian with mean 1 and shape 1/cv^2 (variance cv^2)."""
    return rng.wald(1.0, 1.0 / cv ** 2, size)


def weibull_cdf(d, k):
    """P(S <= d) = 1 - exp(-ln(1/0.85) d^k), in units of the Miner sum."""
    return 1.0 - np.exp(-WEIBULL_P15 * np.asarray(d, dtype=float) ** k)


def draw_strength(rng, d0, k, size=None):
    """Module strength S in Miner units, conditional on S > d0: inverse of the conditional survival.

    P(S > s | S > d0) = exp(-a (s^k - d0^k)), so S = (d0^k - ln(u) / a)^(1/k) with u uniform on (0, 1].
    """
    d0 = np.asarray(d0, dtype=float)
    shape = np.broadcast(d0, np.empty(size if size is not None else ())).shape
    u = 1.0 - rng.random(shape)
    return (d0 ** k - np.log(u) / WEIBULL_P15) ** (1.0 / k)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
@dataclass
class Model:
    x: np.ndarray                    # (F, M + 1, T) assignment; row 0 is the depot
    m: np.ndarray                    # (F, L, T) repairs
    r: np.ndarray                    # (F, L, T) replacements (transitory phase and cycle 1)
    rc: np.ndarray                   # (F, L, C_max, H2) replacements of every cycle
    cycles: np.ndarray               # (F, L) cycles of every cell
    H1: int
    H2: int
    mu0: np.ndarray                  # (F, L) initial state, percent of the limit
    new: np.ndarray                  # (F, L) state after a replacement
    rho: np.ndarray                  # (F, L) repair: state *= 1 - rho
    conv: np.ndarray                 # (F, L) percent of the limit per physical unit of damage
    unit_valid: np.ndarray           # (F, U) bool
    inv_tau: np.ndarray              # (F,) Miner sum of the inverter's limit (100 percent)
    inv_shape: np.ndarray            # (F,) Weibull shape k
    off_day: np.ndarray              # (F, W) off-mission fade of the battery per day (physical)
    tables: dict                     # (line index j, type name) -> (B, S, W, 6) daily damage (physical), slot CAL apart
    type_name: list                  # (F,) type of every bus
    epsilon: np.ndarray              # (F, L)
    lines: list = field(default_factory=list)
    battery_cv: float = 0.29
    tire_cv: float = 0.30
    n_bus: dict = field(default_factory=dict)   # line index j -> n_j, the buses of the line's demand (k = B / n_j)

    @property
    def F(self):
        return self.x.shape[0]

    @property
    def C_max(self):
        return self.rc.shape[2]

    @property
    def W(self):
        return self.off_day.shape[1]

    @property
    def n_total(self):
        return self.H1 + self.C_max * self.H2


def timeline(model):
    """Per week n of the time line: (repetition, week inside the phase, week of the schedule x, week of the year).

    Repetition 0 is the transitory phase, 1..C_max the operating years.
    """
    H1, H2, W = model.H1, model.H2, model.W
    rep, wk, yk, yr = [], [], [], []
    for n in range(model.n_total):
        if n < H1:
            rep.append(0), wk.append(n), yk.append(n)
        else:
            rep.append((n - H1) // H2 + 1), wk.append((n - H1) % H2), yk.append(H1 + (n - H1) % H2)
        yr.append((n - H1) % W)
    return np.array(rep), np.array(wk), np.array(yk), np.array(yr)


@dataclass
class Result:
    counts: np.ndarray               # (5, n_total) failed units at the end of each week, summed over buses and runs
    n_units: np.ndarray              # (5,) units per run
    n_runs: int
    ever: np.ndarray                 # (5,) units (summed over runs) with at least one failure
    first_n: np.ndarray              # (R, F, U) week of the time line of the first failure, -1 if none
    first_day: np.ndarray            # (R, F, U) day (0..6) of the first failure
    max_ratio: np.ndarray            # (R, F, U, C_max + 1) largest state over the limit of each repetition
    actions: list                    # rows of run 0: (week n, bus, unit slot, action, state over the limit)


class Trace:
    """Daily states of one cell of one bus over the runs, collected by ``run_realisations`` (plot.py).

    ``bus`` is 0-based, ``cell`` one of BAT..DRIVE2. After the runs, ``states()`` is ``(R, n_total, 7)``: the state at
    the end of each day, in the units of the instance (the most worn unit of the cell). ``events`` are the failures of
    run 0 of the first chunk: ``(week n of the time line, day 0..6)``, a failure being a unit that reaches its limit
    while it is not failed (a unit replaced after a failure can fail again). The trace draws no random number."""

    def __init__(self, bus, cell):
        self.bus, self.cell = int(bus), int(cell)
        self.chunks, self.events = [], []

    def states(self):
        return np.concatenate(self.chunks, axis=0)


def _draw_units(model, rng, R, fi, ui, start_pct, fac, limit):
    """New factors (and strengths) for the unit slots (fi, ui) of every run; start_pct is the state they start at."""
    cells = UNIT_CELL[ui]
    for cell in range(5):
        s = cells == cell
        if not s.any():
            continue
        f, u = fi[s], ui[s]
        shape = (R, int(s.sum()))
        if cell == BAT:
            fac[:, f, u] = draw_gamma_factor(rng, shape, model.battery_cv)
        elif cell == INV:
            d0 = start_pct[s] * model.inv_tau[f] / 100.0
            k = model.inv_shape[f]
            limit[:, f, u] = draw_strength(rng, d0[None, :], k[None, :], shape) * 100.0 / model.inv_tau[f][None, :]
        else:
            fac[:, f, u] = draw_ig_factor(rng, shape, model.tire_cv)


def _actions(model, n, yk, rep, h):
    """Planned replacements and repairs of week n: two bool arrays (F, L)."""
    F, L = model.cycles.shape
    if n < model.H1:
        rep_a = model.r[:, :, yk] > 0.5
    else:
        c = rep - 1
        cyc = c % model.cycles
        fi, li = np.arange(F)[:, None], np.arange(L)[None, :]
        multi = model.rc[fi, li, cyc, h] > 0.5
        rep_a = np.where(model.cycles > 1, multi, model.r[:, :, yk] > 0.5)
    rep_m = (model.m[:, :, yk] > 0.5) & ~rep_a
    return rep_a, rep_m


def run_realisations(model, rng, n_runs, record_first=True, trace=None):
    """Step 8 for ``n_runs`` independent runs, vectorised over the runs, the buses and the units.

    Each week: planned replacements (state to its replacement value, new factors, the failed mark cleared) and
    repairs (state times 1 - rho) at its start; then the 7 days add the damage of a bus-day (mission week) or the
    off-mission law of the battery. A bus-day sums the use-dependent damage of K parts, K = floor(k) + Bernoulli(k -
    floor(k)), k = parts of the table / buses n_j of the line, each part a block and seed drawn uniformly, and adds
    the calendar fade once. A unit fails the first day its state reaches its limit
    (100 percent; the strength S for the inverter) and counts as failed until its next replacement.
    ``trace`` (a ``Trace``) records the daily states of one cell of one bus; it changes no draw and no result.
    """
    R, F = n_runs, model.F
    rep_of, wk_of, yk_of, yr_of = timeline(model)
    n_total = model.n_total
    valid = model.unit_valid
    conv_u = model.conv[:, UNIT_CELL] * valid                           # (F, U)
    state = np.broadcast_to(model.mu0[:, UNIT_CELL], (R, F, U)).copy()
    fac = np.ones((R, F, U))
    limit = np.full((R, F, U), 100.0)
    failed = np.zeros((R, F, U), dtype=bool)
    first_n = np.full((R, F, U), -1, dtype=int)
    first_day = np.zeros((R, F, U), dtype=int)
    max_ratio = np.zeros((R, F, U, model.C_max + 1))
    counts = np.zeros((5, n_total), dtype=np.int64)
    actions = []
    types = np.array(model.type_name)
    fi0, ui0 = np.nonzero(valid)
    _draw_units(model, rng, R, fi0, ui0, model.mu0[fi0, UNIT_CELL[ui0]], fac, limit)
    if trace is not None:
        t_slots = np.nonzero(valid[trace.bus] & (UNIT_CELL == trace.cell))[0]
        t_buf = np.zeros((R, n_total, DAYS))
        t_events = []
    off_buses_all = np.arange(F)
    for n in range(n_total):
        rep, yk = int(rep_of[n]), int(yk_of[n])
        h = int(wk_of[n])
        # --- planned actions at the start of the week
        rep_a, rep_m = _actions(model, n, yk, rep, h)
        rep_u, m_u = rep_a[:, UNIT_CELL] & valid, rep_m[:, UNIT_CELL] & valid
        if record_first:
            for f, u in zip(*np.nonzero(rep_u | m_u)):
                actions.append((n, int(f), int(u), "replacement" if rep_u[f, u] else "repair",
                                float(state[0, f, u] / limit[0, f, u])))
        fi, ui = np.nonzero(m_u)
        if len(fi):
            state[:, fi, ui] *= (1.0 - model.rho[fi, UNIT_CELL[ui]])[None, :]
        fi, ui = np.nonzero(rep_u)
        if len(fi):
            new = model.new[fi, UNIT_CELL[ui]]
            state[:, fi, ui] = new[None, :]
            limit[:, fi, ui] = 100.0
            failed[:, fi, ui] = False
            _draw_units(model, rng, R, fi, ui, new, fac, limit)
        # --- the 7 days: damage of the week, physical units, (R, F, 7, 5)
        phys = np.zeros((R, F, DAYS, 5))
        flights = model.x[:, 1:, yk]
        flown = np.where(flights.sum(axis=1) > 0.5, flights.argmax(axis=1), -1)
        wk_year = int(yr_of[n])
        for j in np.unique(flown[flown >= 0]):
            for tname in np.unique(types[flown == j]):
                sel = np.nonzero((flown == j) & (types == tname))[0]
                if (int(j), str(tname)) not in model.tables:
                    raise KeyError("no damage table for line index %d and type %s" % (j, tname))
                tab = model.tables[(int(j), str(tname))]
                B, S = tab.shape[:2]
                k = B / float(model.n_bus.get(int(j), B))              # parts per bus-day
                k_lo = int(math.floor(k + 1e-12))
                f = k - k_lo if k - k_lo > 1e-12 else 0.0
                k_max = max(1, k_lo + (f > 0.0))
                n_part = np.full((R, len(sel), DAYS), k_lo)
                if f > 0.0:
                    n_part = n_part + (rng.random((R, len(sel), DAYS)) < f)
                bi = np.minimum((rng.random((R, len(sel), DAYS, k_max)) * B).astype(int), B - 1)
                si = np.minimum((rng.random((R, len(sel), DAYS, k_max)) * S).astype(int), S - 1)
                part = tab[bi, si, wk_year]                            # (R, n_sel, 7, K_max, 6)
                keep = np.arange(k_max) < n_part[..., None]            # parts beyond K do not count
                use = (part[..., :5] * keep[..., None]).sum(axis=3)    # cycle fade, D, wear: sum over the K parts
                use[..., BAT] += part[:, :, :, 0, CAL]                 # the calendar fade once per bus-day
                phys[:, sel] = use
        idle = np.nonzero(flown < 0)[0]
        if len(idle):
            battery = phys[..., BAT]                                 # a view: (R, F, 7)
            battery[:, idle, :] = model.off_day[idle, wk_year][None, :, None]
        inc = phys[:, :, :, UNIT_CELL].transpose(0, 1, 3, 2) * (conv_u * 1.0)[None, :, :, None]
        inc = inc * fac[..., None]
        cum = state[..., None] + np.cumsum(inc, axis=-1)
        hit = (cum >= limit[..., None]) & valid[None, :, :, None]
        any_hit = hit.any(axis=-1)
        fresh = any_hit & (first_n < 0)
        first_n[fresh] = n
        first_day[fresh] = hit.argmax(axis=-1)[fresh]
        if trace is not None:
            t_buf[:, n, :] = cum[:, trace.bus][:, t_slots, :].max(axis=1)
            if record_first:
                for u in t_slots[(any_hit & ~failed)[0, trace.bus, t_slots]]:
                    t_events.append((n, int(hit[0, trace.bus, u].argmax())))
        failed |= any_hit
        state = cum[..., -1]
        ratio = state / limit
        max_ratio[..., rep] = np.maximum(max_ratio[..., rep], np.where(valid[None], ratio, 0.0))
        fv = failed & valid[None]
        for cell in range(5):
            counts[cell, n] = fv[:, :, UNIT_CELL == cell].sum()
    if trace is not None:
        trace.chunks.append(t_buf)
        if record_first:
            trace.events.extend(t_events)
    n_units = np.array([valid[:, UNIT_CELL == cell].sum() for cell in range(5)])
    ever = np.array([((first_n >= 0) & valid[None])[:, :, UNIT_CELL == cell].sum() for cell in range(5)])
    return Result(counts=counts, n_units=n_units, n_runs=R, ever=ever, first_n=first_n, first_day=first_day,
                  max_ratio=max_ratio, actions=actions)


# ---------------------------------------------------------------------------
# failures.csv
# ---------------------------------------------------------------------------
FAILURE_COLUMNS = ("record", "bus", "cell", "unit", "repetition", "week", "day", "action", "state_over_tau")


def failure_rows(model, res, run=0):
    """Rows of the first realisation: the first failure of each unit, the state over tau at each planned action,
    and the largest state over tau of each unit and repetition. Bus, unit and week are 1-based; repetition 0 is the
    transitory phase."""
    rep_of, wk_of, _, _ = timeline(model)
    rows = []
    for f in range(model.F):
        for u in range(U):
            if not model.unit_valid[f, u]:
                continue
            cell, pos = KINDS[UNIT_CELL[u]], int(UNIT_INDEX[u]) + 1
            n = int(res.first_n[run, f, u])
            if n >= 0:
                rows.append(("first_failure", f + 1, cell, pos, int(rep_of[n]), int(wk_of[n]) + 1,
                             int(res.first_day[run, f, u]) + 1, "", ""))
    for n, f, u, action, ratio in res.actions:
        rows.append(("action", f + 1, KINDS[UNIT_CELL[u]], int(UNIT_INDEX[u]) + 1, int(rep_of[n]),
                     int(wk_of[n]) + 1, "", action, "%.6g" % ratio))
    for f in range(model.F):
        for u in range(U):
            if not model.unit_valid[f, u]:
                continue
            for c in range(model.C_max + 1):
                rows.append(("max_state", f + 1, KINDS[UNIT_CELL[u]], int(UNIT_INDEX[u]) + 1, c, "", "", "",
                             "%.6g" % res.max_ratio[run, f, u, c]))
    return rows


def write_failures_csv(model, res, path, run=0):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(FAILURE_COLUMNS)
        w.writerows(failure_rows(model, res, run))


# ---------------------------------------------------------------------------
# Damage tables and the model of an instance
# ---------------------------------------------------------------------------
def damage_table(df, type_name, year_weeks=52):
    """Daily damage of one bus type of a damage.csv: array (B, S, W, 6) of battery cycle fade, inverter D, wear of
    the steer, drive-1 and drive-2 axle (mm), and (slot CAL) the battery's calendar fade. Rows are blocks and seeds
    (a missing ``seed`` column is seed 1); every block, seed and week must be present."""
    d = df[df["type"] == type_name]
    if len(d) == 0:
        raise ValueError("damage.csv has no rows of type %s" % type_name)
    d = d.copy()
    if "seed" not in d.columns:
        d["seed"] = 1
    blocks = sorted(d["block"].astype(str).unique())
    seeds = sorted(d["seed"].unique())
    tab = np.full((len(blocks), len(seeds), year_weeks, 6), np.nan)
    bi = d["block"].astype(str).map({b: i for i, b in enumerate(blocks)}).to_numpy()
    si = d["seed"].map({s: i for i, s in enumerate(seeds)}).to_numpy()
    wi = d["week"].to_numpy().astype(int) - 1
    tab[bi, si, wi, BAT] = d["dmu_cyc"].to_numpy()
    tab[bi, si, wi, CAL] = d["dmu_cal"].to_numpy()
    tab[bi, si, wi, INV] = d["inv_D"].to_numpy()
    tab[bi, si, wi, STEER] = d["wear_steer_mm"].to_numpy()
    tab[bi, si, wi, DRIVE1] = d["wear_drive1_mm"].to_numpy()
    tab[bi, si, wi, DRIVE2] = np.nan_to_num(d["wear_drive2_mm"].to_numpy())
    if np.isnan(tab).any():
        raise ValueError("damage.csv of type %s lacks some block, seed or week" % type_name)
    return tab


def _laws():
    from simulator import laws
    return laws, laws._bi


def model_from_instance(cfg, sched, tables_by_line, temps, lines, battery_cv=0.29, tire_cv=0.30, shapes=None):
    """The model of an instance (the library's config ``cfg``) and a schedule (dict with x, m, r, r_cycles).

    ``tables_by_line``: line code -> DataFrame of damage.csv. ``temps``: the 52 weekly temperatures. ``lines``: the
    codes of the missions of the instance, in order. The type of a bus follows from the battery's repair share
    rho = 1 / packs (4 HESS, 6 MAN 12 E, 8 MAN 18 E); the units of the instance (percent of the limit) are
    converted with the limits of the instance generator: BAT_TAU, INV_TAU of the technology, TIRE_TAU of the tire
    kind of the axle.
    """
    lw, bi = _laws()
    F, L, M = cfg.F, cfg.L, cfg.M
    if L != 5 or len(lines) != M:
        raise ValueError("expected 5 components and %d lines, got L = %d and lines %s" % (M, L, lines))
    if (np.asarray(cfg.repair_model) == "ard1").any():
        raise NotImplementedError("anchored repair laws (ard1) are not supported")
    by_packs = {t["packs"]: t for t in lw.TYPES}
    tys = []
    for i in range(F):
        packs = int(round(1.0 / float(cfg.rho[i, BAT])))
        if packs not in by_packs:
            raise ValueError("bus %d: no bus type with %d battery packs" % (i + 1, packs))
        tys.append(by_packs[packs])
    names = [lw.type_key(t) for t in tys]
    W = len(temps)
    tau_orig = np.zeros((F, L))
    valid = np.zeros((F, U), dtype=bool)
    off = np.zeros((F, W))
    inv_tau, shape = np.zeros(F), np.zeros(F)
    shp = dict(DEFAULT_SHAPE)
    shp.update(shapes or {})
    for i, t in enumerate(tys):
        tau_orig[i, BAT] = bi.BAT_TAU
        tau_orig[i, INV] = bi.INV_TAU[t["inv"]]
        for a in range(3):
            tau_orig[i, STEER + a] = bi.TIRE_TAU[lw.tire_kind(t, lw.STEER + a)] if (a < 2 or t["axles"] == 2) else 1.0
        active = np.ones(L, dtype=bool)
        if t["axles"] == 1:
            active[DRIVE2] = False
        valid[i] = active[UNIT_CELL]
        inv_tau[i], shape[i] = tau_orig[i, INV], shp[t["inv"]]
        off[i] = [lw.C_CAL[t["chem"]] * lw.f_cal(t["chem"], max(float(T), 10.0)) for T in temps]
    conv = np.asarray(cfg.tau, dtype=float) / tau_orig
    tables = {}
    for j, ln in enumerate(lines):
        for name in sorted(set(names)):
            if any(names[i] == name and cfg.eligible[i, j] for i in range(F)) and ln in tables_by_line:
                tables[(j, name)] = damage_table(tables_by_line[ln], name, W)
    n_bus = {j: max(1, int(np.asarray(cfg.vehicles_per_mission)[j, :].max())) for j in range(M)}   # the demand of mission j
    rc = np.asarray(sched["r_cycles"], dtype=float)
    return Model(x=np.asarray(sched["x"], dtype=float), m=np.asarray(sched["m"], dtype=float),
                 r=np.asarray(sched["r"], dtype=float), rc=np.nan_to_num(rc), cycles=np.asarray(cfg.cycles),
                 H1=int(cfg.H1), H2=int(cfg.H2), mu0=np.asarray(cfg.mu_0, dtype=float),
                 new=np.asarray(cfg.replacement_mu, dtype=float), rho=np.asarray(cfg.rho, dtype=float),
                 conv=conv, unit_valid=valid, inv_tau=inv_tau, inv_shape=shape, off_day=off, tables=tables,
                 type_name=names, epsilon=np.asarray(cfg.epsilon, dtype=float), lines=list(lines),
                 battery_cv=battery_cv, tire_cv=tire_cv, n_bus=n_bus)
