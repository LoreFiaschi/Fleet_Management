"""Periodic depot-rotation schedule for the weekly case-study instance, written as a warm-start source.

Usage: python rotation_start.py INPUT [--out SOURCE.npz] [--report REPORT.md]

Needs numpy and scipy only (no Gurobi). The source holds H1, H2, x, m, r, r_cycles and the request
complete_binary_start; solve_case.py --start reads it (mode "start"). The checks reuse the reference trajectory of
the library (greedy_warm_start) and the structural validator (validation.validator.check_result).

Construction (weeks k = 0, ..., T - 1; the transitory week t is the week 52 - H1 + t of the year):
1. Depot lanes. The free slots of a week (F minus the demand) form lanes. A lane has 52 slots in the year; the
   bus of place b of a lane (n buses) visits at the weeks b, b + 17 and b + 34 of the cycle that starts at the first
   transitory week, so every cyclic gap is 17, 17 or 18 weeks. A lane of 16 buses has 4 spare slots.
2. Order. The buses are ranked by time to cap (cap - state at start) / (largest weekly increment over the eligible
   lines), the smallest first; rank r goes to lane r mod 4, place r // 4. A week in which the buses away cannot
   cover the demand (for example, too many articulated buses in the depot) is repaired by swapping two buses.
3. Missions. Each week a minimum-cost assignment (scipy linear_sum_assignment): 0 to keep the line of the week
   before, 1 to change, plus a penalty on the projected tire state at the next visit.
4. Interventions. Tires: every cell that may be replaced is replaced at every visit. Battery: a repair at every
   visit (shared by the cycles). Replacements of a cycle (inverter, battery): at the last visit before the cell
   would pass its cap, found by a forward simulation of the chained cycles; then a fix-up of the loop row.
5. Checks with the reference trajectory of the library and the structural validator.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
try:
    import fleet_management  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))

from fleet_management.config import load_config, read_input
from fleet_management.greedy_warm_start import (_cell_excess, _cell_quantities, _cell_rows, _profiles,
                                                _reference_trajectory)
from fleet_management.validation.validator import check_result, recomputed_objective

LANES = 4                      # the free slots of a week
SPACING = 17                   # weeks between two visits of a bus
BIG = 1.0e6                    # cost of a pair that is not eligible
THETA = 0.90                   # tires: projected state / cap above which the penalty starts
PENALTY = 200.0                # tires: cost per unit of projected ratio above THETA
SAFETY = 0.995                 # replacement threshold: projected state / cap
LOOP_TOLERANCE = 1e-10


# ===========================================================================
# 1. Lanes and order
# ===========================================================================
def _cap_of(cfg, i, l, profiles, cache):
    key = (i, l)
    if key not in cache:
        cache[key] = _cell_rows(cfg, i, l, profiles)
    return cache[key]


def time_to_cap(cfg, profiles) -> np.ndarray:
    """Weeks until a bus reaches the cap of a cell with a cap row, with no intervention: the minimum over its cells.

    (cap - start) / (largest weekly increment over the eligible lines and the weeks); the cells without a
    positive increment give infinity.
    """
    cache = {}
    out = np.full(cfg.F, np.inf)
    for i in range(cfg.F):
        for l in range(cfg.L):
            rows = _cap_of(cfg, i, l, profiles, cache)
            if rows["kind"] != "cap":
                continue
            quantities = _cell_quantities(cfg, i, l, profiles)
            item = next(q for q in quantities if q["q"] == rows["q"])
            eligible = cfg.eligible[i]
            inc = item["increment"][eligible, :]
            top = float(inc.max()) if inc.size else 0.0
            top = max(top, float(item["off"].max()))
            if top > 0.0:
                out[i] = min(out[i], (rows["cap"] - item["start"]) / top)
    return out


def lane_sizes(F: int, lanes: int = LANES) -> list[int]:
    """The 65 buses into 4 lanes: 17, 16, 16, 16 (the first lanes take the remainder)."""
    base, extra = divmod(F, lanes)
    return [base + (1 if a < extra else 0) for a in range(lanes)]


def visit_weeks(place: int, period: int = 52) -> list[int]:
    """Residues modulo ``period`` of the visits of the bus at ``place`` of a lane."""
    return [(place + SPACING * q) % period for q in range(3)]


def build_lanes(order: list[int], F: int, lanes: int = LANES):
    """Place the buses of ``order`` (most urgent first) into lanes: rank r to lane r mod 4, place r // 4.

    Returns ``slot`` (a list of F pairs ``(lane, place)``, indexed by bus) and the lane lists.
    """
    sizes = lane_sizes(F, lanes)
    lane_lists = [[None] * sizes[a] for a in range(lanes)]
    for rank, i in enumerate(order):
        a, b = rank % lanes, rank // lanes
        lane_lists[a][b] = i
    slot = [None] * F
    for a in range(lanes):
        for b, i in enumerate(lane_lists[a]):
            slot[i] = (a, b)
    return slot, lane_lists


def depot_matrix(slot, F: int, T: int, period: int = 52) -> np.ndarray:
    """Boolean ``(F, T)``: the bus is in the depot in week k (the pattern repeats with ``period``)."""
    depot = np.zeros((F, T), dtype=bool)
    for i, (_, b) in enumerate(slot):
        residues = set(visit_weeks(b, period))
        for k in range(T):
            depot[i, k] = (k % period) in residues
    return depot


def _week_cost_matrix(cfg, k, avail, slots, extra=None):
    """Zero-or-BIG feasibility matrix of week k: rows are the places of the missions, columns the buses ``avail``."""
    cost = np.zeros((len(slots), len(avail)))
    for r, j in enumerate(slots):
        for c, i in enumerate(avail):
            if not cfg.eligible[i, j]:
                cost[r, c] = BIG
    return cost


def week_feasible(cfg, depot, k) -> bool:
    """Whether the buses not in the depot in week k can cover the demand of the week."""
    avail = [i for i in range(cfg.F) if not depot[i, k]]
    slots = [j for j in range(cfg.M) for _ in range(int(cfg.d[j, k]))]
    if len(avail) < len(slots):
        return False
    cost = _week_cost_matrix(cfg, k, avail, slots)
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum()) < BIG / 2


def repair_lanes(cfg, order, notes):
    """Swap buses between places until every week can cover its demand; ``notes`` collects what was done."""
    F, T = cfg.F, cfg.T
    slot, lane_lists = build_lanes(order, F)
    depot = depot_matrix(slot, F, T)
    swaps = 0
    while True:
        bad = [k for k in range(T) if not week_feasible(cfg, depot, k)]
        if not bad:
            return slot, lane_lists, depot
        if swaps > 200:
            raise RuntimeError(f"the lanes cannot be repaired: weeks {bad[:5]} have no feasible assignment")
        k = bad[0]
        visitors = [i for i in range(F) if depot[i, k]]
        done = False
        # a bus of the group, swapped with the bus of another place whose rank is closest
        for v in sorted(visitors, key=lambda i: -order.index(i)):
            rank_v = order.index(v)
            for u in sorted((i for i in range(F) if i != v and not depot[i, k]),
                            key=lambda i: abs(order.index(i) - rank_v)):
                trial = list(order)
                a, b = trial.index(v), trial.index(u)
                trial[a], trial[b] = u, v
                s2, l2 = build_lanes(trial, F)
                d2 = depot_matrix(s2, F, T)
                bad2 = [kk for kk in range(T) if not week_feasible(cfg, d2, kk)]
                if len(bad2) < len(bad):
                    order[:] = trial
                    slot, lane_lists, depot = s2, l2, d2
                    notes.append(f"swap of buses {v + 1} (rank {a}) and {u + 1} (rank {b}) for week {k + 1}")
                    swaps += 1
                    done = True
                    break
            if done:
                break
        if not done:
            raise RuntimeError(f"no swap makes week {k + 1} feasible")


# ===========================================================================
# 3. Missions
# ===========================================================================
def tire_cells(cfg) -> list[int]:
    """The components that are tires: inverse Gaussian cells that may be replaced."""
    return [l for l in range(cfg.L)
            if any(str(cfg.model[i, l]) == "inverse_gaussian" and cfg.allow_replacement[i, l]
                   for i in range(cfg.F))]


def assign_missions(cfg, profiles, depot, y_floor=None, order_of_visit_period: int = 52):
    """The assignment ``x`` ``(F, M + 1, T)`` by weekly minimum-cost matching with a tire-wear penalty.

    ``depot`` is ``(F, T)``. A bus in the depot has ``x[i, 0, k] = 1``; a bus without a place in a week is idle
    (all zero). The tire state is tracked with every replaceable tire cell replaced at every visit.
    """
    F, M, T = cfg.F, cfg.M, cfg.T
    tires = tire_cells(cfg)
    cache = {}
    caps = np.array([[_cap_of(cfg, i, l, profiles, cache)["cap"] if (l in tires and cfg.allow_replacement[i, l])
                      else np.inf for l in range(cfg.L)] for i in range(F)])
    state = np.asarray(cfg.mu_0, dtype=float).copy()
    new = np.asarray(cfg.replacement_mu, dtype=float)
    mu = profiles["mu"]                                   # (F, L, M, T)
    x = np.zeros((F, M + 1, T))
    previous = -np.ones(F, dtype=int)
    period = order_of_visit_period

    def next_visit(i, k):
        """The first visit week after k; the pattern repeats with the period."""
        for kk in range(k + 1, k + period + 1):
            if depot[i, kk % period]:
                return kk
        return k + period

    for k in range(T):
        if y_floor is not None and k == cfg.H1:
            state = np.maximum(state, y_floor)
        for i in range(F):
            if depot[i, k]:
                for l in tires:
                    if cfg.allow_replacement[i, l]:
                        state[i, l] = new[i, l]
                x[i, 0, k] = 1.0
        avail = [i for i in range(F) if not depot[i, k]]
        slots = [j for j in range(M) for _ in range(int(cfg.d[j, k]))]
        cost = np.zeros((len(slots), len(avail)))
        wait = {i: next_visit(i, k) - k for i in avail}
        for c, i in enumerate(avail):
            for r, j in enumerate(slots):
                if not cfg.eligible[i, j]:
                    cost[r, c] = BIG
                    continue
                keep = 0.0 if previous[i] == j else (1.0 if previous[i] >= 0 else 0.5)
                ratio = 0.0
                for l in tires:
                    if np.isfinite(caps[i, l]):
                        ratio = max(ratio, (state[i, l] + mu[i, l, j, k] * wait[i]) / caps[i, l])
                cost[r, c] = keep + PENALTY * max(0.0, ratio - THETA)
        rows, cols = linear_sum_assignment(cost)
        assert float(cost[rows, cols].max()) < BIG / 2, f"week {k + 1}: no assignment"
        previous[:] = -1
        for r, c in zip(rows, cols):
            i, j = avail[c], slots[r]
            x[i, j + 1, k] = 1.0
            previous[i] = j
            for l in tires:
                if np.isfinite(caps[i, l]):
                    state[i, l] += mu[i, l, j, k]
    return x


# ===========================================================================
# 4. Interventions
# ===========================================================================
class Intervention:
    """The arrays of a schedule: ``x``, ``m``, ``r`` ``(F, L, T)`` and ``rc`` ``(F, L, C_max, H2)``."""

    def __init__(self, cfg, x):
        self.cfg = cfg
        self.x = x
        self.m = np.zeros((cfg.F, cfg.L, cfg.T))
        self.r = np.zeros((cfg.F, cfg.L, cfg.T))
        self.rc = np.zeros((cfg.F, cfg.L, int(np.max(cfg.cycles)), cfg.H2))

    def put_replacement(self, i, l, c, k, value=1.0):
        """Replacement of cycle ``c`` (0-based) of cell (i, l) in week ``k``; cycle 1 is also ``r``."""
        cfg = self.cfg
        if k < cfg.H1:
            self.r[i, l, k] = value
        elif cfg.cycles[i, l] > 1:
            self.rc[i, l, c, k - cfg.H1] = value
            if c == 0:
                self.r[i, l, k] = value
        else:
            self.r[i, l, k] = value
            self.rc[i, l, 0, k - cfg.H1] = value

    def source(self):
        cfg = self.cfg
        return {"H1": cfg.H1, "H2": cfg.H2, "x": self.x, "m": self.m, "r": self.r, "r_cycles": self.rc,
                "complete_binary_start": True, "completion_time_limit": 60.0}


def chain_days(cfg, C: int) -> list[int]:
    """Week of every day of the chain: the transitory phase, then ``C`` operating years."""
    return list(range(cfg.H1)) + [cfg.H1 + h for _ in range(C) for h in range(cfg.H2)]


def day_increments(cfg, x, i, item, days):
    """Increment of ``item`` on every day of the chain if the cell gets no intervention that day."""
    flights = x[i, 1:, :]
    flown = np.where(flights.sum(axis=0) > 0.5, flights.argmax(axis=0), -1)
    inc = np.zeros(len(days))
    for d, k in enumerate(days):
        inc[d] = item["increment"][flown[k], k] if flown[k] >= 0 else item["off"][k]
    return inc


# ===========================================================================
# Reference trajectory with the start of the repetitions y
# ===========================================================================
def op_trajectory(cfg, sched, i, l, quantities, y):
    """Operating phase of a cell from the start values ``y`` (``q -> float``), cycles chained.

    The library's reference trajectory, run on the operating weeks only: a namespace with ``H1 = 0`` and the
    arrays cut at ``H1``. The spec reads the operating phase from ``y`` (Eq. a_start, a_loop).
    """
    H1 = cfg.H1
    proxy = SimpleNamespace(H1=0, H2=cfg.H2, T=cfg.H2, cycles=cfg.cycles)
    shifted = [dict(item, start=float(y[item["q"]]), increment=item["increment"][:, H1:], off=item["off"][H1:])
               for item in quantities]
    return _reference_trajectory(proxy, sched.x[..., H1:], sched.m[..., H1:], sched.r[..., H1:], i, l, shifted,
                                 sched.rc)


def run_cell(cfg, sched, i, l, quantities, rows, iterations=40):
    """Transitory states, the fixed point ``y`` and the operating states of a cell.

    ``y`` starts at the state of day ``H1`` and grows to the state of the last day of the last cycle until
    that state is at most ``y`` (spec, Loop Constraint: y >= s_H1, s_T <= y). Returns a dictionary with
    ``y``, ``trans`` and ``op`` (``q -> array``), ``converged`` and ``ratio`` (largest state of the row
    quantity over its cap, over the transitory and the operating days; NaN for a row without a cap).
    """
    states, anchors = _reference_trajectory(cfg, sched.x, sched.m, sched.r, i, l, quantities, sched.rc)
    if anchors:
        raise NotImplementedError("a cell with an anchored repair law is not handled by the rotation start")
    H1 = cfg.H1
    trans = {q: s[:H1] for q, s in states.items()}
    y = {q: float(s[H1 - 1]) for q, s in states.items()}
    cap = float(rows["cap"]) if rows["kind"] == "cap" else None
    converged = False
    op = None
    for _ in range(iterations):
        op, _ = op_trajectory(cfg, sched, i, l, quantities, y)
        end = {q: float(s[-1]) for q, s in op.items()}
        if all(end[q] <= y[q] + LOOP_TOLERANCE for q in y):
            converged = True
            break
        y = {q: max(y[q], end[q]) for q in y}
        if cap is not None and y[rows["q"]] > 3.0 * cap:
            break
    ratio = math.nan
    if cap is not None:
        q = rows["q"]
        ratio = max(float(np.max(trans[q])), float(np.max(op[q]))) / cap
    return {"y": y, "trans": trans, "op": op, "converged": converged, "ratio": ratio}


# ===========================================================================
# Replacements of the cycles
# ===========================================================================
def clear_replacements(cfg, sched, i, l):
    sched.r[i, l, :] = 0.0
    sched.rc[i, l, :, :] = 0.0


def plan_replacements(cfg, sched, i, l, quantities, rows, y_start, safety=SAFETY, force_last=True):
    """Replacements of a cell at the last visit before its cap, by forward simulation of the chained cycles.

    The chain is the transitory phase and the ``C`` operating years, the first of them from ``y_start``. At a
    visit where the cell is not repaired, it is replaced if the state of the row quantity at the end of the day
    before the next visit would be above ``safety * cap``. With ``force_last`` the cell is also replaced at the
    last visit of the chain: the last cycle then ends at a state that does not depend on ``y``, which makes the
    loop row (s_T <= y) consistent. Existing replacements of the cell are removed first. Returns their number.
    """
    clear_replacements(cfg, sched, i, l)
    C = int(cfg.cycles[i, l])
    H1, H2 = cfg.H1, cfg.H2
    days = chain_days(cfg, C)
    n = len(days)
    q = rows["q"]
    item = next(it for it in quantities if it["q"] == q)
    inc = day_increments(cfg, sched.x, i, item, days)
    cap = float(rows["cap"])
    visit = sched.x[i, 0, :] > 0.5
    visit_days = [d for d in range(n) if visit[days[d]]]
    nxt = {d: (visit_days[a + 1] if a + 1 < len(visit_days) else n) for a, d in enumerate(visit_days)}

    def stretch(state, d, stop):
        """State at the end of day ``stop - 1``, the days ``d + 1 .. stop - 1`` growing from ``state``."""
        for e in range(d + 1, stop):
            if e == H1:
                state = max(state, y_start)
            state += inc[e]
        return state

    state, placed = item["start"], 0
    for d in range(n):
        if d == H1:
            state = max(state, y_start)
        k = days[d]
        if visit[k]:
            repaired = sched.m[i, l, k] > 0.5
            after = item["factor"] * state if repaired else state + inc[d]
            if not repaired and cfg.allow_replacement[i, l]:
                last = force_last and nxt[d] == n
                if last or stretch(after, d, nxt[d]) > safety * cap:
                    c = 0 if d < H1 else (d - H1) // H2
                    sched.put_replacement(i, l, c, k)
                    placed += 1
                    after = item["new"]
            state = after
        else:
            state += inc[d]
    return placed


def settle_cell(cfg, sched, i, l, quantities, rows, notes, forced=None):
    """Replacements and ``y`` of a cell with cycles.

    Plan from a guess ``y*`` (first 0), run the library's trajectory to get the ``y`` that the plan needs,
    and plan again from ``max(y*, y)`` until ``y <= y*``. The plan is first made without a replacement at the
    last visit of the chain; if it does not settle in 8 rounds, it is made with that replacement (the last
    cycle then ends at a state that does not depend on ``y``). ``forced`` (a list) collects the cells that
    needed it. Returns the run of the cell.
    """
    q = rows["q"]
    run = None
    for force_last in (False, True):
        y_star = 0.0
        for _ in range(8):
            plan_replacements(cfg, sched, i, l, quantities, rows, y_star, force_last=force_last)
            run = run_cell(cfg, sched, i, l, quantities, rows)
            if run["converged"] and run["y"][q] <= y_star + LOOP_TOLERANCE:
                if force_last and forced is not None:
                    forced.append((i, l))
                return run
            y_star = max(y_star, run["y"][q])
    notes.append(f"cell ({i + 1}, {l + 1}): the plan of the replacements did not settle")
    return run


# ===========================================================================
# The schedule
# ===========================================================================
def build_schedule(cfg, profiles, notes, y_floor=None, order=None):
    """Lanes, missions and interventions. Returns ``(sched, info)``.

    ``y_floor`` ``(F, L)``: a lower bound for the tire state at the start of the operating phase (the ``y`` of an
    earlier pass), used by the mission penalty.
    """
    if order is None:
        order = [int(i) for i in np.argsort(time_to_cap(cfg, profiles), kind="stable")]
    slot, lane_lists, depot = repair_lanes(cfg, order, notes)
    x = assign_missions(cfg, profiles, depot, y_floor=y_floor)
    sched = Intervention(cfg, x)
    tires = tire_cells(cfg)
    for i in range(cfg.F):
        for k in range(cfg.T):
            if not depot[i, k]:
                continue
            for l in range(cfg.L):
                if l in tires and cfg.allow_replacement[i, l]:
                    sched.put_replacement(i, l, 0, k)
                if cfg.allow_repair[i, l] and l not in tires:
                    sched.m[i, l, k] = 1.0
    info = {"order": order, "slot": slot, "lanes": lane_lists, "depot": depot}
    return sched, info


def settle_all(cfg, sched, profiles, notes, forced=None):
    """Replacements of the cells with cycles and the run of every cell. Returns ``runs[(i, l)]`` and ``y`` ``(F, L)``."""
    runs = {}
    y = np.zeros((cfg.F, cfg.L))
    for i in range(cfg.F):
        for l in range(cfg.L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            rows = _cell_rows(cfg, i, l, profiles)
            if cfg.cycles[i, l] > 1 and cfg.allow_replacement[i, l]:
                run = settle_cell(cfg, sched, i, l, quantities, rows, notes, forced)
            else:
                run = run_cell(cfg, sched, i, l, quantities, rows)
            runs[(i, l)] = run
            y[i, l] = run["y"][rows["q"]]
    return runs, y


def build_rotation(cfg, passes: int = 3):
    """The whole construction. Returns ``(sched, info, runs, notes)``.

    A pass builds the lanes, the missions and the interventions. If a tire cell passes its cap, the next pass
    gives the mission penalty the tire state ``y`` at the start of the operating phase (``y_floor``).
    """
    profiles = _profiles(cfg)
    notes: list[str] = []
    y_floor = None
    for number in range(passes):
        pass_notes: list[str] = []
        sched, info = build_schedule(cfg, profiles, pass_notes, y_floor=y_floor)
        forced: list = []
        runs, y = settle_all(cfg, sched, profiles, pass_notes, forced)
        total = int(np.sum((cfg.cycles > 1) & cfg.allow_replacement))
        pass_notes.append(f"{len(forced)} of {total} cells with cycles needed a replacement at the last visit of the "
                          "last cycle (the plain plan did not close the loop row)")
        over = [(i, l) for (i, l), run in runs.items() if not (run["ratio"] <= 1.0 + 1e-9 or math.isnan(run["ratio"]))]
        notes = pass_notes
        if not over or number == passes - 1:
            if number > 0:
                notes.append(f"{number + 1} passes of the missions (the tire state y of the operating start fed back)")
            break
        y_floor = y
    return sched, info, runs, notes


# ===========================================================================
# Result for the structural validator, objective and counts
# ===========================================================================
def result_from_schedule(cfg, sched, profiles, runs):
    """The result dictionary of the schedule, built from the runs (mean ``mu``, ``K`` where tracked, ``y``, ``z``)."""
    F, L, T, H1, H2 = cfg.F, cfg.L, cfg.T, cfg.H1, cfg.H2
    c_max = int(np.max(cfg.cycles))
    mu, K = np.full((F, L, T), np.nan), np.full((F, L, T), np.nan)
    z = np.zeros((F, L, T))
    mu_c, K_c = (np.full((F, L, c_max, H2), np.nan) for _ in range(2))
    z_c = np.full((F, L, c_max, H2), np.nan)
    y_mu, y_K = np.full((F, L), np.nan), np.full((F, L), np.nan)
    r_c = np.array(sched.rc, dtype=float)
    for i in range(F):
        for l in range(L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            run = runs[(i, l)]
            C = int(cfg.cycles[i, l])
            r_c[i, l, C:, :] = np.nan
            first = quantities[0]
            factor = first["factor"]
            trans, op = run["trans"], run["op"]
            for name, full, per_cycle, y_out in (("mu", mu, mu_c, y_mu), ("K", K, K_c, y_K)):
                if name not in op:
                    continue
                full[i, l, :H1] = trans[name]
                full[i, l, H1:] = op[name][:H2]
                y_out[i, l] = run["y"][name]
                for c in range(C):
                    per_cycle[i, l, c] = op[name][c * H2:(c + 1) * H2]
            # z: the mean removed by a repair, from the state of the day before
            if cfg.C_R[i, l] > 0:
                prev_t = np.concatenate([[first["start"]], trans["mu"][:-1]])
                z[i, l, :H1] = np.where(sched.m[i, l, :H1] > 0.5, prev_t * (1.0 - factor), 0.0)
                for c in range(C):
                    seg = op["mu"][c * H2:(c + 1) * H2]
                    before = np.concatenate([[run["y"]["mu"] if c == 0 else op["mu"][c * H2 - 1]], seg[:-1]])
                    z_c[i, l, c] = np.where(sched.m[i, l, H1:] > 0.5, before * (1.0 - factor), 0.0)
                z[i, l, H1:] = z_c[i, l, 0]
            else:
                for c in range(C):
                    z_c[i, l, c] = 0.0
    result = {"status": "rotation start (reference trajectory, not an optimisation result)",
              "F": F, "M": cfg.M, "L": L, "H1": H1, "H2": H2, "T": T, "model": np.asarray(cfg.model).astype(str),
              "x": sched.x, "m": sched.m, "r": sched.r, "mu": mu, "K": K, "R": np.full((F, L, T), np.nan),
              "z": z, "u": 0.0, "objective": 0.0,
              "mu_cycles": mu_c, "K_cycles": K_c, "R_cycles": np.full((F, L, c_max, H2), np.nan),
              "z_cycles": z_c, "r_cycles": r_c, "y_mu": y_mu, "y_K": y_K}
    result["objective"] = recomputed_objective(cfg, result)
    return result


def cost_breakdown(cfg, result) -> dict:
    """Terms of the objective (spec Eqs. a_daycost, cy_cost, a_objective), per operating year and per week."""
    x = result["x"]
    H1 = cfg.H1
    depot = cfg.C_M * float(x[:, 0, H1:].sum())
    cycles = cfg.cycles
    c_max = int(np.max(cycles))
    mask = np.arange(c_max)[None, None, :, None] < cycles[:, :, None, None]
    z = np.nan_to_num(np.array(result["z"][..., H1:]), nan=0.0)
    z_mean = np.where(mask, np.nan_to_num(result["z_cycles"], nan=0.0), 0.0).sum(axis=2) / cycles[:, :, None]
    z = np.where((cycles > 1)[:, :, None], z_mean, z)
    repair = float(np.einsum("il,ilk->", cfg.C_R, z))
    rcy = np.where(mask, np.nan_to_num(result["r_cycles"], nan=0.0), 0.0)
    replace = float(np.einsum("il,il->", np.where(cfg.allow_replacement, cfg.C_rep, 0.0),
                              rcy.sum(axis=(2, 3)) / cycles))
    year = depot + repair + replace
    return {"depot": depot, "repair": repair, "replacement": replace, "year": year, "per_week": year / cfg.H2}


def counts(cfg, sched) -> dict:
    """Interventions per component: transitory phase, one operating year, and the replacements of all cycles."""
    H1 = cfg.H1
    out = {}
    for l in range(cfg.L):
        name = str(cfg.component_names[l])
        c_l = int(np.max(cfg.cycles[:, l]))
        out[name] = {
            "repairs_transitory": int(sched.m[:, l, :H1].sum()),
            "repairs_year": int(sched.m[:, l, H1:].sum()),
            "replacements_transitory": int(sched.r[:, l, :H1].sum()),
            "replacements_year_cycle1": int(sched.rc[:, l, 0, :].sum()),
            "replacements_all_cycles": int(sched.rc[:, l, :c_l, :].sum()),
            "cycles": c_l,
        }
    return out


# ===========================================================================
# Checks, output and command line
# ===========================================================================
def structure_checks(cfg, sched, info) -> dict:
    """Demand, depot load and gaps of the schedule (a bus is in the depot where ``x[i, 0, k] = 1``)."""
    x = sched.x
    served = x[:, 1:, :].sum(axis=0)
    depot_per_week = x[:, 0, :].sum(axis=0)
    gaps = []
    for i in range(cfg.F):
        residues = sorted(k for k in range(52) if info["depot"][i, k])
        if residues:
            cyc = [(residues[(a + 1) % len(residues)] - residues[a]) % 52 or 52 for a in range(len(residues))]
            gaps.append(max(cyc))
    return {
        "demand_met_every_week": bool(np.all(served == cfg.d)),
        "max_depot_per_week": int(depot_per_week.max()),
        "min_depot_per_week": int(depot_per_week.min()),
        "free_buses_per_week_min_max": (int((cfg.F - served.sum(axis=0)).min()), int((cfg.F - served.sum(axis=0)).max())),
        "max_cyclic_gap": int(max(gaps)),
        "min_visits_per_year": int(min(info["depot"][i, :52].sum() for i in range(cfg.F))),
        "max_visits_per_year": int(max(info["depot"][i, :52].sum() for i in range(cfg.F))),
    }


def component_ratios(cfg, runs) -> list[dict]:
    """Per component: the largest state / cap over the buses (the row quantity of the cell), and the rise of ``y``."""
    out = []
    for l in range(cfg.L):
        ratios = np.array([runs[(i, l)]["ratio"] for i in range(cfg.F)])
        finite = np.isfinite(ratios)
        top = np.nanmax(ratios) if finite.any() else math.nan
        worst = int(np.nanargmax(ratios)) if finite.any() else -1
        out.append({"component": str(cfg.component_names[l]), "max_ratio": float(top), "bus": worst + 1,
                    "cells_above_1": int(np.sum(ratios > 1.0 + 1e-9)),
                    "not_converged": int(sum(not runs[(i, l)]["converged"] for i in range(cfg.F)))})
    return out


def y_rise(cfg, runs, profiles) -> list[dict]:
    """Per component: the number of cells whose ``y`` is above the state of day ``H1`` and the largest rise."""
    out = []
    for l in range(cfg.L):
        count, top = 0, 0.0
        for i in range(cfg.F):
            run = runs[(i, l)]
            for q, y in run["y"].items():
                rise = y - float(run["trans"][q][-1])
                if rise > 1e-9:
                    count += 1
                    top = max(top, rise)
        out.append({"component": str(cfg.component_names[l]), "cells_with_y_above_s_H1": count, "largest_rise": top})
    return out


def library_loop_excess(cfg, sched, profiles) -> float:
    """Largest loop excess s_T - s_H1 of the library (``_cell_excess`` terms), that is, with y = s_H1."""
    worst = 0.0
    for i in range(cfg.F):
        for l in range(cfg.L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            states, anchors = _reference_trajectory(cfg, sched.x, sched.m, sched.r, i, l, quantities, sched.rc)
            for t in list(states.values()) + list(anchors.values()):
                worst = max(worst, float(t[-1] - t[cfg.H1 - 1]))
    return worst


def write_source(path: Path, sched) -> None:
    """The warm-start source as a .npz (keys of the spec: H1, H2, x, m, r, r_cycles, complete_binary_start)."""
    source = sched.source()
    np.savez(path, **{k: np.asarray(v) for k, v in source.items()})


def gamma_checks(cfg, result, tail: bool) -> list[str]:
    """The Gamma replay validator (and, if ``tail``, the exact tail-bound validator); no Gurobi needed."""
    lines = []
    try:
        from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
            validate_gamma_replay_schedule)
        replay = validate_gamma_replay_schedule(cfg, result, tolerance=1e-6)
        lines.append(f"Gamma replay validator: valid = {replay['valid']}, repairs {replay['repairs']}, "
                     f"replacements {replay['replacements']}, global violations {list(replay['global_violations'])}, "
                     f"violations {len(replay['violations'])}, maximum errors {dict(replay['maximum_errors'])}")
        if tail:
            from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
                validate_gamma_tail_bound_schedule)
            exact = validate_gamma_tail_bound_schedule(cfg, result, tolerance=1e-6, include_steps=False)
            keys = {k: exact[k] for k in exact if not isinstance(exact[k], (list, dict, np.ndarray))}
            lines.append(f"Gamma exact tail validator: {keys}")
    except Exception as exc:                      # report, do not stop
        lines.append(f"Gamma validators did not run: {type(exc).__name__}: {exc}")
    return lines


def report_text(cfg, input_path, source_path, sched, info, runs, notes, result, validator, profiles, tail_lines) -> str:
    F, H1 = cfg.F, cfg.H1
    st = structure_checks(cfg, sched, info)
    cost = cost_breakdown(cfg, result)
    cnt = counts(cfg, sched)
    ratios = component_ratios(cfg, runs)
    rises = y_rise(cfg, runs, profiles)
    lib_loop = library_loop_excess(cfg, sched, profiles)
    out = []
    w = out.append
    w("# Depot-rotation start for the weekly case study")
    w("")
    w(f"Input `{Path(input_path).name}` (F = {F}, M = {cfg.M}, L = {cfg.L}, H1 = {H1}, H2 = {cfg.H2}). "
      f"Source `{Path(source_path).name}` (keys H1, H2, x, m, r, r_cycles, complete_binary_start). "
      "Built by `case_study/scripts/instance/rotation_start.py`; no Gurobi is used.")
    w("")
    w("## 1. Construction")
    w("")
    w("- Lanes: the 4 free slots of a week are 4 lanes of 52 weeks. Place b of a lane visits at the weeks b, b + 17 and "
      "b + 34 of the cycle that starts at the first transitory week (week k = 0); the transitory week t is the week "
      "52 - 13 + t of the year, so the visits repeat with the period 52.")
    w("- Order: rank by time to cap = (cap - state at start) / (largest weekly increment over the eligible lines), "
      "the smallest first (over the cells with a cap row). Rank r goes to lane r mod 4, place r div 4.")
    w("- Missions: a minimum-cost assignment per week (0 for keeping the line, 1 for a change, 0.5 after a depot or "
      f"idle week) plus {PENALTY:g} x max(0, projected tire state at the next visit / cap - {THETA:g}).")
    w("- Interventions: every replaceable tire cell is replaced at every visit; the battery is repaired at every "
      "visit (shared by the cycles); the inverter (no repair) is replaced at the last visit before the cap "
      f"({SAFETY:g} x cap), by a forward simulation of the 10 chained cycles; where that plan does not close the loop "
      "row, also at the last visit of the last cycle (listed under the adjustments).")
    w("- Start of the repetitions: the loop rows are y >= s_H1 and s_T <= y (spec, Loop Constraint). The operating "
      "phase is run from y, the smallest value with y >= s_H1 and s_T(y) <= y (a fixed point), with the library's "
      "reference trajectory on the operating weeks.")
    w("")
    w("### Lanes (bus numbers 1-based; place = b; first visit = week k + 1)")
    w("")
    w("| Lane | Buses | Places | Spare weeks (slots without a bus) |")
    w("|---|---|---|---|")
    for a, buses in enumerate(info["lanes"]):
        used = set()
        for b in range(len(buses)):
            used |= set(visit_weeks(b))
        spare = [k + 1 for k in range(52) if k not in used]
        w(f"| {a + 1} | {len(buses)} | 0-{len(buses) - 1} | {', '.join(map(str, spare))} |")
    w("")
    w("| Lane | Place order of the buses (bus: first visit week) |")
    w("|---|---|")
    for a, buses in enumerate(info["lanes"]):
        w(f"| {a + 1} | " + ", ".join(f"{i + 1}: {b + 1}" for b, i in enumerate(buses)) + " |")
    w("")
    w("### Adjustments")
    w("")
    if notes:
        for n in notes:
            w(f"- {n}")
    else:
        w("- none")
    w("")
    w("## 2. Structure")
    w("")
    w("| Check | Value |")
    w("|---|---|")
    w(f"| demand of every mission met in every week | {st['demand_met_every_week']} |")
    w(f"| buses in the depot per week (min, max) | {st['min_depot_per_week']}, {st['max_depot_per_week']} |")
    w(f"| buses not on a mission per week (min, max) | {st['free_buses_per_week_min_max']} |")
    w(f"| visits per bus and year (min, max) | {st['min_visits_per_year']}, {st['max_visits_per_year']} |")
    w(f"| largest cyclic gap between two visits of a bus (weeks) | {st['max_cyclic_gap']} |")
    w("")
    w("## 3. Interventions")
    w("")
    w("| Component | Repairs transitory | Repairs per year | Replacements transitory | Replacements cycle 1 | "
      "Replacements, all cycles | Cycles |")
    w("|---|---|---|---|---|---|---|")
    for name, c in cnt.items():
        w(f"| {name} | {c['repairs_transitory']} | {c['repairs_year']} | {c['replacements_transitory']} | "
          f"{c['replacements_year_cycle1']} | {c['replacements_all_cycles']} | {c['cycles']} |")
    w("")
    w("## 4. Objective (spec Eqs. a_daycost, cy_cost, a_objective)")
    w("")
    w(f"Mode `{cfg.options['objective_mode']}`: J_op / H2 = {result['objective']:.2f} per week "
      f"(recomputed by the validator). One operating year (the mean cost of one repetition):")
    w("")
    w("| Term | EUR per year |")
    w("|---|---|")
    w(f"| depot weeks (C_M = {cfg.C_M:g} x {int(sched.x[:, 0, H1:].sum())}) | {cost['depot']:,.0f} |")
    w(f"| repairs (C_R x mean removed, mean over the cycles) | {cost['repair']:,.0f} |")
    w(f"| replacements (C_rep x number, mean over the cycles) | {cost['replacement']:,.0f} |")
    w(f"| total | {cost['year']:,.0f} |")
    w("")
    w("## 5. Reliability and loop (reference trajectory)")
    w("")
    w("| Component | Largest state / cap | Bus | Cells above 1 | Cells not settled | Cells with y above s_H1 | "
      "Largest rise of y |")
    w("|---|---|---|---|---|---|---|")
    for r, s in zip(ratios, rises):
        w(f"| {r['component']} | {r['max_ratio']:.4f} | {r['bus']} | {r['cells_above_1']} | {r['not_converged']} | "
          f"{s['cells_with_y_above_s_H1']} | {s['largest_rise']:.3f} |")
    w("")
    w("The ratio is the largest value of the row quantity (the mean for the battery and the tires, K for the "
      "inverter Chernoff row) over the transitory phase and all cycles, divided by the cap of the row. A rise of "
      f"y is the amount by which the start of the repetitions lies above the state of day H1. With y = s_H1 in place of the "
      f"fixed point, the library's loop excess (`_cell_excess`) would be {lib_loop:.4f} (largest s_T - s_H1).")
    w("")
    w("## 6. Validators")
    w("")
    w(f"Structural validator (`check_result`) on the result built from the reference trajectory, with the saved "
      f"start values y_mu and y_K: passed = {validator['passed']}, max violation {validator['max_violation']:.3g}.")
    w("")
    w("| Check | Passed | Violation | Tolerance |")
    w("|---|---|---|---|")
    for c in validator["checks"]:
        w(f"| {c['name']} | {c['passed']} | {c['violation']:.3g} | {c['tolerance']:.3g} |")
    w("")
    for line in tail_lines:
        w(f"- {line}")
    w("")
    return "\n".join(out) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Periodic depot-rotation warm-start source for the weekly case study.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5) of the weekly instance")
    parser.add_argument("--out", default=None, help="source file (.npz); default <input stem>_rotation.npz beside the input")
    parser.add_argument("--report", default=None, help="report (.md); default <input stem>_rotation_report.md")
    parser.add_argument("--no-gamma-tail", action="store_true", help="skip the exact Gamma tail validator (slow)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).resolve()
    out = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_rotation.npz")
    report_path = Path(args.report) if args.report else input_path.with_name(input_path.stem + "_rotation_report.md")
    cfg = load_config(read_input(input_path))
    profiles = _profiles(cfg)
    sched, info, runs, notes = build_rotation(cfg)
    result = result_from_schedule(cfg, sched, profiles, runs)
    validator = check_result(cfg, result)
    tail_lines = gamma_checks(cfg, result, tail=not args.no_gamma_tail)
    write_source(out, sched)
    report_path.write_text(report_text(cfg, input_path, out, sched, info, runs, notes, result, validator, profiles,
                                       tail_lines), encoding="utf-8")
    ratios = component_ratios(cfg, runs)
    print(f"source: {out}\nreport: {report_path}")
    for r in ratios:
        print(f"{r['component']:14s} max state/cap {r['max_ratio']:.4f} (bus {r['bus']}), cells above 1: {r['cells_above_1']}")
    print(f"validator passed: {validator['passed']} (max violation {validator['max_violation']:.3g}); "
          f"objective {result['objective']:.2f} per week")
    ok = validator["passed"] and all(r["cells_above_1"] == 0 and r["not_converged"] == 0 for r in ratios)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
