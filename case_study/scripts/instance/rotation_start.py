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
import itertools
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
LOOP_MARGIN = 0.0              # > 0 (the policies): y of a cell whose last state is above y by rounding is raised by it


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


def damage_cost(cfg, profiles, tire_share: float = 1.0) -> np.ndarray:
    """Cost in EUR of the damage of a bus-week on a line, ``(F, M, T)``: the sum over the cells of weight x increment.

    The weight of a repairable battery is C_R (a repair removes damage at that price, cheaper than a
    replacement); of a cell without repair, and of a tire, C_rep / cap (a replacement removes the damage at the
    cap; tires times ``tire_share``). The depot and idle weeks are not counted.
    """
    out = np.zeros((cfg.F, cfg.M, cfg.T))
    tires = tire_cells(cfg)
    for i in range(cfg.F):
        for l in range(cfg.L):
            rows = _cell_rows(cfg, i, l, profiles)
            if rows["kind"] != "cap":
                continue
            if l not in tires and cfg.allow_repair[i, l] and cfg.C_R[i, l] > 0:
                w = float(cfg.C_R[i, l])
            elif cfg.allow_replacement[i, l]:
                w = float(cfg.C_rep[i, l]) / rows["cap"] * (tire_share if l in tires else 1.0)
            else:
                continue
            item = next(q for q in _cell_quantities(cfg, i, l, profiles) if q["q"] == rows["q"])
            out[i] += w * item["increment"]
    return out


def assign_missions(cfg, profiles, depot, y_floor=None, order_of_visit_period: int = 52, damage=None, weight=0.0):
    """The assignment ``x`` ``(F, M + 1, T)`` by weekly minimum-cost matching with a tire-wear penalty.

    ``depot`` is ``(F, T)``. A bus in the depot has ``x[i, 0, k] = 1``; a bus without a place in a week is idle
    (all zero). The tire state is tracked with every replaceable tire cell replaced at every visit. With
    ``damage`` ``(F, M, T)`` (see ``damage_cost``) the cost of a pair also has ``weight`` x damage.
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
                if damage is not None:
                    cost[r, c] += weight * damage[i, j, k]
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
            if LOOP_MARGIN > 0.0 and any(end[q] > y[q] for q in y):      # make the loop row exact, not within rounding
                y = {q: (end[q] + LOOP_MARGIN if end[q] > y[q] else y[q]) for q in y}
                op, _ = op_trajectory(cfg, sched, i, l, quantities, y)
                converged = all(float(op[q][-1]) <= y[q] for q in y)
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
# Policies of the interventions of the battery and tire cells
# ===========================================================================
# default: every tire replaced and the battery repaired at every visit (module docstring, step 4).
# The other policies choose, for every cell, the actions of its operating visits by an exhaustive search (a repair
# or a replacement or nothing at each visit; the cell is run with the library's reference trajectory) and keep the
# cheapest plan whose states stay below SAFETY x cap and whose loop settles. The missions do not change.
POLICIES = {
    "default": (),
    "tires-as-needed": ("tires",),
    "battery-as-needed": ("battery",),
    "repairs-as-needed": ("tires", "battery"),
    "repairs-as-needed-transitory": ("tires", "battery", "transitory"),
    "repairs-as-needed-visits": ("tires", "battery", "transitory", "visits"),
    # The transitory phase is priced by the objective mode evaluation_total (J_init counts once, J_op (E - H1) / H2
    # times). "notransitory": no battery replacement at the transitory visit; the default plan (a repair at the visit).
    "repairs-as-needed-visits-notransitory": ("tires", "battery", "visits"),
    # "priced": the actions at the transitory visits of a cell (nothing, repair, replacement) are searched together
    # with those of its operating visits, by the cost in the mode of the instance.
    "repairs-as-needed-priced": ("tires", "battery", "priced"),
    "repairs-as-needed-visits-priced": ("tires", "battery", "visits", "priced"),
}


def mode_weights(cfg) -> tuple[float, float]:
    """Weights ``(w_init, w_op)`` of J_init and of J_op (one operating year) in the objective of the instance."""
    mode = cfg.options["objective_mode"]
    if mode == "operating_average":
        return 0.0, 1.0
    if mode == "total":
        return 1.0, 1.0
    return 1.0, (cfg.options["evaluation_horizon"] - cfg.H1) / cfg.H2


def cell_trans_cost(cfg, sched, i, l, quantities, run) -> float:
    """Repair and replacement cost of the transitory phase of a cell (J_init without the depot weeks)."""
    H1 = cfg.H1
    first = quantities[0]
    trans = np.asarray(run["trans"]["mu"], dtype=float)
    prev = np.concatenate([[first["start"]], trans[:-1]])
    removed = float(np.sum(np.where(sched.m[i, l, :H1] > 0.5, prev * (1.0 - first["factor"]), 0.0)))
    cost = float(cfg.C_R[i, l]) * removed
    if cfg.allow_replacement[i, l]:
        cost += float(cfg.C_rep[i, l]) * float(sched.r[i, l, :H1].sum())
    return cost


def cell_year_cost(cfg, sched, i, l, quantities, run) -> dict:
    """Repair and replacement cost of one operating year of a cell (mean over its cycles), as in ``cost_breakdown``."""
    H1, H2 = cfg.H1, cfg.H2
    C = int(cfg.cycles[i, l])
    factor = quantities[0]["factor"]
    mu = np.asarray(run["op"]["mu"], dtype=float)
    before = np.concatenate([[run["y"]["mu"]], mu[:-1]])
    removed = 0.0
    for c in range(C):
        seg = slice(c * H2, (c + 1) * H2)
        removed += float(np.sum(np.where(sched.m[i, l, H1:] > 0.5, before[seg] * (1.0 - factor), 0.0)))
    repair = float(cfg.C_R[i, l]) * removed / C
    count = float(sched.rc[i, l, :C, :].sum()) / C
    replace = float(cfg.C_rep[i, l]) * count if cfg.allow_replacement[i, l] else 0.0
    return {"repair": repair, "replacement": replace, "total": repair + replace}


def set_operating_plan(cfg, sched, i, l, weeks, plan) -> None:
    """Actions of the operating visits ``weeks`` of a cell (0 nothing, 1 repair, 2 replacement); the rest is cleared."""
    sched.m[i, l, cfg.H1:] = 0.0
    sched.r[i, l, cfg.H1:] = 0.0
    sched.rc[i, l, :, :] = 0.0
    for k, action in zip(weeks, plan):
        if action == 1:
            sched.m[i, l, k] = 1.0
        elif action == 2:
            sched.put_replacement(i, l, 0, k)


def set_plan(cfg, sched, i, l, weeks, plan) -> None:
    """Actions (0 nothing, 1 repair, 2 replacement) at ``weeks``, which may include transitory weeks; all other
    actions of the cell are cleared."""
    sched.m[i, l, :] = 0.0
    sched.r[i, l, :] = 0.0
    sched.rc[i, l, :, :] = 0.0
    for k, action in zip(weeks, plan):
        if action == 1:
            sched.m[i, l, k] = 1.0
        elif action == 2:
            sched.put_replacement(i, l, 0, k)


def best_operating_plan(cfg, sched, i, l, quantities, rows, weeks, actions, safety=SAFETY,
                        trans_weeks=(), trans_actions=(0,)):
    """The cheapest plan of the operating visits ``weeks`` over ``actions`` whose cell stays below SAFETY x cap.

    The cost is that of the objective mode of the instance: w_init x transitory cost + w_op x cost of one operating
    year (``mode_weights``). With ``trans_weeks`` the actions ``trans_actions`` at those transitory visits are
    searched as well; without them the transitory interventions of the cell are kept.
    Returns ``(plan, cost)`` or ``None``; the cell is left with the plan found (or as before if there is none).
    """
    w_init, w_op = mode_weights(cfg)
    best = None
    keep = None if trans_weeks else (sched.m[i, l, :cfg.H1].copy(), sched.r[i, l, :cfg.H1].copy())
    all_weeks = list(trans_weeks) + list(weeks)
    nt = len(trans_weeks)
    for tplan in itertools.product(trans_actions, repeat=nt):
        for plan in itertools.product(actions, repeat=len(weeks)):
            if nt:
                set_plan(cfg, sched, i, l, all_weeks, tplan + plan)
            else:
                set_operating_plan(cfg, sched, i, l, weeks, plan)
            run = run_cell(cfg, sched, i, l, quantities, rows)
            if not run["converged"] or not run["ratio"] <= safety:
                continue
            cost = w_op * cell_year_cost(cfg, sched, i, l, quantities, run)["total"]
            cost += w_init * cell_trans_cost(cfg, sched, i, l, quantities, run)
            full = tplan + plan
            key = (round(cost, 6), sum(a > 0 for a in full), sum(a == 2 for a in full))
            if best is None or key < best[0]:
                best = (key, full)
    if best is None:
        return None
    if nt:
        set_plan(cfg, sched, i, l, all_weeks, best[1])
    else:
        set_operating_plan(cfg, sched, i, l, weeks, best[1][nt:])
    return best[1], best[0][0]


def default_interventions(cfg, sched, i, depot_row) -> None:
    """Step 4 of the docstring for bus ``i``: every tire replaced, the battery repaired, at every visit."""
    tires = tire_cells(cfg)
    for k in range(cfg.T):
        if not depot_row[k]:
            continue
        for l in range(cfg.L):
            if l in tires and cfg.allow_replacement[i, l]:
                sched.put_replacement(i, l, 0, k)
            if cfg.allow_repair[i, l] and l not in tires:
                sched.m[i, l, k] = 1.0


def policy_bus(cfg, sched, profiles, i, flags, counters=None, safety=SAFETY):
    """Choose the interventions of the battery and tire cells of bus ``i`` by the ``flags`` of a policy.

    Returns ``(fixed, ok)``: the battery cells that keep their plan, and whether every cell found a plan that
    stays below the cap (a cell without one keeps the default plan).
    """
    H1, T = cfg.H1, cfg.T
    tires = tire_cells(cfg)
    weeks = [k for k in range(H1, T) if sched.x[i, 0, k] > 0.5]
    fixed, ok = set(), True
    for l in range(cfg.L):
        quantities = _cell_quantities(cfg, i, l, profiles)
        rows = _cell_rows(cfg, i, l, profiles)
        if l in tires and cfg.allow_replacement[i, l] and "tires" in flags:
            actions = (0, 1, 2) if cfg.allow_repair[i, l] else (0, 2)
            kind = "tires"
        elif l not in tires and cfg.allow_repair[i, l] and cfg.cycles[i, l] > 1 and "battery" in flags:
            actions = (0, 1)
            kind = "battery"
            if "transitory" in flags and cfg.allow_replacement[i, l]:
                for k in range(H1):
                    if sched.x[i, 0, k] > 0.5:
                        sched.m[i, l, k] = 0.0
                        sched.put_replacement(i, l, 0, k)
                        if counters is not None:
                            counters["transitory"] += 1
        else:
            continue
        before = (sched.m[i, l].copy(), sched.r[i, l].copy(), sched.rc[i, l].copy())
        if "priced" in flags:
            t_weeks = [k for k in range(H1) if sched.x[i, 0, k] > 0.5]
            t_actions = (0, 1, 2) if cfg.allow_replacement[i, l] and cfg.allow_repair[i, l] else \
                ((0, 2) if cfg.allow_replacement[i, l] else (0, 1))
            found = best_operating_plan(cfg, sched, i, l, quantities, rows, weeks, actions, safety,
                                        trans_weeks=t_weeks, trans_actions=t_actions)
        else:
            found = best_operating_plan(cfg, sched, i, l, quantities, rows, weeks, actions, safety)
        if counters is not None:
            counters[kind + "_cells"] += 1
        if found is None:
            sched.m[i, l], sched.r[i, l], sched.rc[i, l] = before
            ok = False
        elif counters is not None:
            counters[kind] += int(not np.array_equal(before[0], sched.m[i, l]) or
                                  not np.array_equal(before[1], sched.r[i, l]))
        if kind == "battery":
            fixed.add((i, l))
    return fixed, ok


def apply_policy(cfg, sched, profiles, policy, notes):
    """Choose the interventions of the battery and tire cells by ``policy``.

    Returns the battery cells that are fixed and the buses with a cell that has no plan below the cap."""
    flags = POLICIES[policy]
    fixed, failed = set(), []
    counters = {"tires": 0, "battery": 0, "transitory": 0, "tires_cells": 0, "battery_cells": 0}
    for i in range(cfg.F):
        f, ok = policy_bus(cfg, sched, profiles, i, flags, counters)
        fixed |= f
        if not ok:
            failed.append(i)
            notes.append(f"bus {i + 1}: a cell has no plan of the policy below the cap; the default plan is kept")
    notes.append(f"policy {policy}: {counters['tires']} of {counters['tires_cells']} tire cells and "
                 f"{counters['battery']} of {counters['battery_cells']} battery cells differ from the default plan"
                 + (f"; {counters['transitory']} battery replacements at transitory visits"
                    if counters["transitory"] else ""))
    return fixed, failed


# ---------------------------------------------------------------------------
# Number and placement of the visits (policy flag "visits")
# ---------------------------------------------------------------------------
VISIT_CHOICES = (2, 3, 4)       # visits per bus and year that the policy compares
DEPOT_SLOTS = LANES             # buses in the depot per week
PACKING = 0.95                  # share of the depot slots that the visit counts may use (room to place the visits)
EVAL_SAFETY = 0.97              # state / cap allowed when the visit counts are costed (room for the later missions)


def pattern_weeks(n: int, phase: int, load, period: int = 52, capacity: int = DEPOT_SLOTS):
    """Weeks (residues) of ``n`` visits about ``period / n`` apart from ``phase``, on weeks with a free slot.

    A visit whose ideal week is full moves to the nearest week with a free slot (at most 6 away); None if none.
    """
    weeks = []
    for j in range(n):
        ideal = (phase + round(j * period / n)) % period
        for shift in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            week = (ideal + shift) % period
            if load[week] < capacity and week not in weeks:
                weeks.append(week)
                break
        else:
            return None
    return sorted(weeks)


def depot_from_patterns(patterns, F: int, T: int, period: int = 52) -> np.ndarray:
    depot = np.zeros((F, T), dtype=bool)
    for i, weeks in enumerate(patterns):
        for k in range(T):
            depot[i, k] = (k % period) in weeks
    return depot


def build_patterns(order, counts, F: int, want=None, period: int = 52):
    """The visit weeks of every bus: the buses in ``order`` (most urgent first) take a free phase.

    The phase is ``want[i]`` (the first visit week that the bus was costed with), else the nearest free one,
    the earlier phases first; without ``want`` the earliest free phase.
    """
    load = np.zeros(period, dtype=int)
    patterns = [None] * F
    for i in order:
        weeks = None
        phases = range(period) if want is None else sorted(range(period), key=lambda p: (p > want[i], abs(p - want[i])))
        for phase in phases:
            weeks = pattern_weeks(counts[i], phase, load)
            if weeks is not None:
                break
        if weeks is None:                                     # last resort: the least loaded weeks
            weeks = sorted(int(w) for w in np.argsort(load, kind="stable")[:counts[i]])
            if load[weeks].max() >= DEPOT_SLOTS:
                raise RuntimeError(f"no place for the {counts[i]} visits of bus {i + 1}")
        for w in weeks:
            load[w] += 1
        patterns[i] = weeks
    return patterns


def repair_patterns(cfg, order, counts, notes, deadline=None, want=None):
    """Patterns whose weeks can all cover the demand: swap the patterns of two buses (``counts`` is swapped too).

    A swap must not move the first visit of a bus past ``deadline[i]`` (weeks; default: the time to cap of the bus),
    unless the bus had that first visit already.
    """
    F, T = cfg.F, cfg.T
    patterns = build_patterns(order, counts, F, want)
    if deadline is None:
        deadline = [math.inf] * F

    def allowed(v, u, pats):
        return (pats[u][0] <= max(pats[v][0], deadline[v]) and pats[v][0] <= max(pats[u][0], deadline[u]))
    depot = depot_from_patterns(patterns, F, T)
    swaps = 0
    while True:
        bad = [k for k in range(T) if not week_feasible(cfg, depot, k)]
        if not bad:
            return patterns, depot
        if swaps > 200:
            raise RuntimeError(f"the visit patterns cannot be repaired: weeks {bad[:5]} have no feasible assignment")
        k = bad[0]
        done = False
        for v in sorted((i for i in range(F) if depot[i, k]), key=lambda i: -order.index(i)):
            for u in sorted((i for i in range(F) if i != v and not depot[i, k]),
                            key=lambda i: (counts[i] != counts[v], abs(order.index(i) - order.index(v)))):
                if not allowed(v, u, patterns):
                    continue
                trial = list(patterns)
                trial[v], trial[u] = patterns[u], patterns[v]
                d2 = depot_from_patterns(trial, F, T)
                if len([kk for kk in range(T) if not week_feasible(cfg, d2, kk)]) < len(bad):
                    patterns, depot = trial, d2
                    counts[v], counts[u] = counts[u], counts[v]
                    notes.append(f"swap of the visits of buses {v + 1} and {u + 1} for week {k + 1}")
                    swaps += 1
                    done = True
                    break
            if done:
                break
        if not done:                                          # move one visit of a bus to a nearby week with a free slot
            load = depot[:, :52].sum(axis=0)
            for v in sorted((i for i in range(F) if depot[i, k]), key=lambda i: -order.index(i)):
                for shift in (1, 2, -1, -2, 3, -3, 4, -4, 5, -5, 6, -6):
                    w = (k + shift) % 52
                    if load[w] >= DEPOT_SLOTS or w in patterns[v]:
                        continue
                    moved = sorted(w if x == k % 52 else x for x in patterns[v])
                    if moved[0] > max(patterns[v][0], deadline[v]):
                        continue
                    trial = list(patterns)
                    trial[v] = moved
                    d2 = depot_from_patterns(trial, F, T)
                    if len([kk for kk in range(T) if not week_feasible(cfg, d2, kk)]) < len(bad):
                        patterns, depot = trial, d2
                        notes.append(f"visit of bus {v + 1} moved from week {k % 52 + 1} to week {w + 1} for week {k + 1}")
                        swaps += 1
                        done = True
                        break
                if done:
                    break
        if not done:
            raise RuntimeError(f"no swap makes week {k + 1} feasible")


def bus_cost(cfg, sched, profiles, i, flags, safety=SAFETY):
    """Cost per operating year of bus ``i`` under the policy (depot weeks, repairs, replacements); inf above the cap."""
    notes: list[str] = []
    fixed, ok = policy_bus(cfg, sched, profiles, i, flags, None, safety)
    total = cfg.C_M * float(sched.x[i, 0, cfg.H1:].sum())
    for l in range(cfg.L):
        quantities = _cell_quantities(cfg, i, l, profiles)
        rows = _cell_rows(cfg, i, l, profiles)
        if cfg.cycles[i, l] > 1 and cfg.allow_replacement[i, l] and (i, l) not in fixed:
            run = settle_cell(cfg, sched, i, l, quantities, rows, notes)
        else:
            run = run_cell(cfg, sched, i, l, quantities, rows)
        if not run["converged"] or not (run["ratio"] <= 1.0 + 1e-9 or math.isnan(run["ratio"])):
            return math.inf
        total += cell_year_cost(cfg, sched, i, l, quantities, run)["total"]
    return total if ok else math.inf


def choose_visit_counts(cfg, sched, profiles, depot, flags, notes):
    """Visits per bus and year (from ``VISIT_CHOICES``): the cheapest per bus, within the slots of the depot.

    Every bus is costed with the missions of ``sched`` and with its visits spread evenly from its first visit in
    ``depot``; a count whose plan passes a cap costs infinity. If the counts need more slots than the depot has
    (4 x 52), the buses with the smallest gain from a further visit drop it.
    """
    F, T, H1 = cfg.F, cfg.T, cfg.H1
    costs = np.full((F, len(VISIT_CHOICES)), math.inf)
    want = [min(k for k in range(52) if depot[i, k]) for i in range(F)]
    for i in range(F):
        saved = [a[i].copy() for a in (sched.x, sched.m, sched.r, sched.rc)]
        first = want[i]
        for safety in (EVAL_SAFETY, SAFETY):                  # the margin first; the cap itself if no count passes
            for c, n in enumerate(VISIT_CHOICES):
                weeks = pattern_weeks(n, first, np.zeros(52, dtype=int))
                row = np.array([(k % 52) in weeks for k in range(T)])
                x_i = saved[0].copy()
                x_i[0] = row
                x_i[1:, row] = 0.0
                sched.x[i], sched.m[i], sched.r[i], sched.rc[i] = x_i, 0.0, 0.0, 0.0
                default_interventions(cfg, sched, i, row)
                costs[i, c] = bus_cost(cfg, sched, profiles, i, flags, safety)
            if np.isfinite(costs[i]).any():
                break
        sched.x[i], sched.m[i], sched.r[i], sched.rc[i] = saved
    choice = costs.argmin(axis=1)
    counts = [VISIT_CHOICES[c] if np.isfinite(costs[i]).any() else 3 for i, c in enumerate(choice)]
    slots = int(PACKING * DEPOT_SLOTS * 52)
    while sum(counts) > slots:
        gain = [(costs[i, VISIT_CHOICES.index(counts[i] - 1)] - costs[i, VISIT_CHOICES.index(counts[i])]
                 if counts[i] > VISIT_CHOICES[0] else math.inf) for i in range(F)]
        i = int(np.argmin(gain))
        counts[i] -= 1
    chosen = sum(costs[i, VISIT_CHOICES.index(counts[i])] for i in range(F))
    three = costs[:, VISIT_CHOICES.index(3)]
    notes.append("visits per bus and year chosen by cost: " +
                 ", ".join(f"{n} visits: {counts.count(n)} buses" for n in VISIT_CHOICES) +
                 f"; cost of one year of the buses {chosen / cfg.H2:,.0f} per week, with 3 visits for every bus "
                 f"{np.where(np.isfinite(three), three, 0.0).sum() / cfg.H2:,.0f} per week "
                 f"({int(np.sum(~np.isfinite(three)))} buses infeasible with 3)")
    return counts, want





# ===========================================================================
# The schedule
# ===========================================================================
def build_schedule(cfg, profiles, notes, y_floor=None, order=None, mission_weight=0.0, tire_share=1.0, counts=None,
                   want=None):
    """Lanes, missions and interventions. Returns ``(sched, info)``.

    ``y_floor`` ``(F, L)``: a lower bound for the tire state at the start of the operating phase (the ``y`` of an
    earlier pass), used by the mission penalty. ``mission_weight`` > 0 adds weight x ``damage_cost`` to the cost of
    a mission pair (default 0: the missions of the module docstring). ``counts`` (visits per bus and year) replaces
    the lanes by the visit patterns of ``build_patterns``.
    """
    if order is None:
        order = [int(i) for i in np.argsort(time_to_cap(cfg, profiles), kind="stable")]
    if counts is None:
        slot, lane_lists, depot = repair_lanes(cfg, order, notes)
    else:
        slot, lane_lists = None, None
        deadline = [max(0.0, float(t) - 1.0) for t in time_to_cap(cfg, profiles)]
        counts = list(counts)
        _, depot = repair_patterns(cfg, order, counts, notes, deadline, want)
    damage = damage_cost(cfg, profiles, tire_share) if mission_weight > 0.0 else None
    x = assign_missions(cfg, profiles, depot, y_floor=y_floor, damage=damage, weight=mission_weight)
    sched = Intervention(cfg, x)
    for i in range(cfg.F):
        default_interventions(cfg, sched, i, depot[i])
    info = {"order": order, "slot": slot, "lanes": lane_lists, "depot": depot, "counts": counts}
    return sched, info


def settle_all(cfg, sched, profiles, notes, forced=None, fixed=()):
    """Replacements of the cells with cycles and the run of every cell. Returns ``runs[(i, l)]`` and ``y`` ``(F, L)``.

    The cells in ``fixed`` keep their interventions (a policy chose them): they are only run.
    """
    runs = {}
    y = np.zeros((cfg.F, cfg.L))
    for i in range(cfg.F):
        for l in range(cfg.L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            rows = _cell_rows(cfg, i, l, profiles)
            if cfg.cycles[i, l] > 1 and cfg.allow_replacement[i, l] and (i, l) not in fixed:
                run = settle_cell(cfg, sched, i, l, quantities, rows, notes, forced)
            else:
                run = run_cell(cfg, sched, i, l, quantities, rows)
            runs[(i, l)] = run
            y[i, l] = run["y"][rows["q"]]
    return runs, y


def build_rotation(cfg, passes: int = 3, policy: str = "default", mission_weight: float = 0.0, tire_share: float = 1.0):
    """The whole construction. Returns ``(sched, info, runs, notes)``.

    A pass builds the lanes, the missions and the interventions. If a tire cell passes its cap, the next pass
    gives the mission penalty the tire state ``y`` at the start of the operating phase (``y_floor``).
    ``policy`` (see ``POLICIES``) chooses the interventions of the battery and tire cells after the missions;
    ``default`` keeps the construction of the module docstring.
    """
    global LOOP_MARGIN
    LOOP_MARGIN = 0.0 if policy == "default" else 1e-8
    profiles = _profiles(cfg)
    notes: list[str] = []
    y_floor = None
    counts = want = None
    visit_notes: list[str] = []
    if "visits" in POLICIES[policy]:
        base, base_info = build_schedule(cfg, profiles, [], mission_weight=mission_weight, tire_share=tire_share)
        counts, want = choose_visit_counts(cfg, base, profiles, base_info["depot"], POLICIES[policy], visit_notes)
        passes = max(passes, 6)
    for number in range(passes):
        pass_notes: list[str] = list(visit_notes)
        sched, info = build_schedule(cfg, profiles, pass_notes, y_floor=y_floor, mission_weight=mission_weight,
                                     tire_share=tire_share, counts=counts, want=want)
        failed: list[int] = []
        fixed = ()
        if policy != "default":
            fixed, failed = apply_policy(cfg, sched, profiles, policy, pass_notes)
        forced: list = []
        runs, y = settle_all(cfg, sched, profiles, pass_notes, forced, fixed)
        total = int(np.sum((cfg.cycles > 1) & cfg.allow_replacement))
        pass_notes.append(f"{len(forced)} of {total} cells with cycles needed a replacement at the last visit of the "
                          "last cycle (the plain plan did not close the loop row)")
        over = [(i, l) for (i, l), run in runs.items() if not (run["ratio"] <= 1.0 + 1e-9 or math.isnan(run["ratio"]))]
        notes = pass_notes
        if counts is not None and failed and number < passes - 1:
            more = [i for i in failed if counts[i] < max(VISIT_CHOICES)]
            room = DEPOT_SLOTS * 52 - sum(counts)
            for i in more[:max(room, 0)]:
                counts[i] += 1
            if more[:max(room, 0)]:
                visit_notes.append(f"{len(more[:max(room, 0)])} buses without a plan below the cap get one more visit "
                                   f"(pass {number + 1})")
                y_floor = y
                continue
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
    out = {"depot": depot, "repair": repair, "replacement": replace, "year": year, "per_week": year / cfg.H2}
    # transitory phase (J_init): the depot weeks, the repairs and the replacements of the weeks 0, ..., H1 - 1
    z0 = np.nan_to_num(np.array(result["z"][..., :H1]), nan=0.0)
    r0 = np.nan_to_num(np.array(result["r"][..., :H1]), nan=0.0)
    d0 = cfg.C_M * float(x[:, 0, :H1].sum())
    rep0 = float(np.einsum("il,ilk->", cfg.C_R, z0))
    repl0 = float(np.einsum("il,ilk->", np.where(cfg.allow_replacement, cfg.C_rep, 0.0), r0))
    out.update({"init_depot": d0, "init_repair": rep0, "init_replacement": repl0, "init": d0 + rep0 + repl0})
    w_init, w_op = mode_weights(cfg)
    out["objective"] = w_init * out["init"] + w_op * year
    E = cfg.options.get("evaluation_horizon") if cfg.options["objective_mode"] == "evaluation_total" else None
    out["E"] = E
    out["per_week_E"] = out["objective"] / E if E else None
    return out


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


def component_split(cfg, result) -> np.ndarray:
    """Cost per week of every component: columns repairs, replacements (depot weeks are not split by component)."""
    H1 = cfg.H1
    cycles = cfg.cycles
    c_max = int(np.max(cycles))
    mask = np.arange(c_max)[None, None, :, None] < cycles[:, :, None, None]
    z = np.nan_to_num(np.array(result["z"][..., H1:]), nan=0.0)
    z_mean = np.where(mask, np.nan_to_num(result["z_cycles"], nan=0.0), 0.0).sum(axis=2) / cycles[:, :, None]
    z = np.where((cycles > 1)[:, :, None], z_mean, z)
    repair = np.einsum("il,ilk->l", cfg.C_R, z)
    rcy = np.where(mask, np.nan_to_num(result["r_cycles"], nan=0.0), 0.0)
    replace = np.einsum("il,il->l", np.where(cfg.allow_replacement, cfg.C_rep, 0.0), rcy.sum(axis=(2, 3)) / cycles)
    return np.stack([repair, replace], axis=1) / cfg.H2


def component_init(cfg, result) -> np.ndarray:
    """Transitory cost (J_init) of every component: columns repairs, replacements (EUR over the transitory phase)."""
    H1 = cfg.H1
    z0 = np.nan_to_num(np.array(result["z"][..., :H1]), nan=0.0)
    r0 = np.nan_to_num(np.array(result["r"][..., :H1]), nan=0.0)
    repair = np.einsum("il,ilk->l", cfg.C_R, z0)
    replace = np.einsum("il,ilk->l", np.where(cfg.allow_replacement, cfg.C_rep, 0.0), r0)
    return np.stack([repair, replace], axis=1)


def report_text(cfg, input_path, source_path, sched, info, runs, notes, result, validator, profiles, tail_lines,
                policy="default", mission_weight=0.0, tire_share=1.0) -> str:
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
    if policy != "default":
        flags = POLICIES[policy]
        w(f"- Policy `{policy}` (option --policy; the default policy is the construction above). For every tire cell and "
          "every battery cell the actions at the operating visits (nothing, a repair, a replacement; the battery only "
          "nothing or a repair) are searched exhaustively; the cell is run with the reference trajectory and the cheapest "
          f"plan whose states stay below {SAFETY:g} x cap, with a settled loop, is kept (cost = C_R x mean removed + "
          "C_rep x replacements, mean over the cycles).")
        if "transitory" in flags:
            w("- The battery is replaced at the transitory visit of the bus, if there is one (priced in the mode "
              f"`{cfg.options['objective_mode']}`: J_init weight {mode_weights(cfg)[0]:g}).")
        if "priced" in flags:
            w("- Priced transitory phase: the actions at the transitory visits of a cell (nothing, a repair, a "
              "replacement) are searched together with those of its operating visits; the cost of a plan is "
              f"w_init x J_init(cell) + w_op x J_op(cell) with w_init = {mode_weights(cfg)[0]:g}, "
              f"w_op = {mode_weights(cfg)[1]:g} (the objective mode `{cfg.options['objective_mode']}`).")
        if "transitory" not in flags and "priced" not in flags:
            w("- The transitory visits keep the default plan: a battery repair and every tire replaced.")
        if "visits" in flags:
            w(f"- Visits: each bus gets {', '.join(str(n) for n in VISIT_CHOICES[:-1])} or {VISIT_CHOICES[-1]} visits "
              "per year, the cheapest count per bus (costed with the missions of the default construction and the "
              f"state / cap limit {EVAL_SAFETY:g}), within {PACKING:.0%} of the 4 x 52 depot slots; the visits of a bus are "
              "about 52 / n weeks apart and placed on weeks with a free slot, most urgent buses first. A week that cannot "
              "cover the demand is repaired by swapping the visits of two buses.")
        if mission_weight > 0.0:
            w(f"- Missions: the cost of a pair also has {mission_weight:g} x the damage cost of the week (battery: C_R x "
              f"increment; other cells: C_rep / cap x increment, tires x {tire_share:g}).")
    w("")
    if info["lanes"] is not None:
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
    else:
        w("### Visits (bus numbers 1-based; weeks of the year, week k + 1)")
        w("")
        w("| Visits per year | Buses | Bus: weeks |")
        w("|---|---|---|")
        for n in range(1, 8):
            buses = [i for i in range(F) if int(info["depot"][i, :52].sum()) == n]
            if buses:
                w(f"| {n} | {len(buses)} | " + "; ".join(
                    f"{i + 1}: " + ",".join(str(k + 1) for k in range(52) if info["depot"][i, k]) for i in buses) + " |")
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
    mode = cfg.options["objective_mode"]
    E = cost["E"]
    if mode == "evaluation_total":
        w(f"Mode `{mode}`, E = {E}: J = J_init + (E - H1) / H2 x J_op = {result['objective']:,.0f} EUR over E weeks "
          f"(recomputed by the validator); **{cost['per_week_E']:.2f} EUR per week** (J / E). "
          f"J_init = {cost['init']:,.0f}, (E - H1) / H2 x J_op = {(E - H1) / cfg.H2 * cost['year']:,.0f}.")
    else:
        w(f"Mode `{mode}`: objective = {result['objective']:.2f} (recomputed by the validator).")
    w("")
    w("One operating year (J_op, the mean cost of one repetition) and the transitory phase (J_init):")
    w("")
    w("| Term | EUR per operating year | EUR in the transitory phase |")
    w("|---|---|---|")
    w(f"| depot weeks (C_M = {cfg.C_M:g} x {int(sched.x[:, 0, H1:].sum())} operating, "
      f"{int(sched.x[:, 0, :H1].sum())} transitory) | {cost['depot']:,.0f} | {cost['init_depot']:,.0f} |")
    w(f"| repairs (C_R x mean removed, mean over the cycles in the year) | {cost['repair']:,.0f} | {cost['init_repair']:,.0f} |")
    w(f"| replacements (C_rep x number, mean over the cycles in the year) | {cost['replacement']:,.0f} | "
      f"{cost['init_replacement']:,.0f} |")
    w(f"| total | {cost['year']:,.0f} | {cost['init']:,.0f} |")
    w("")
    if policy != "default":
        split = component_split(cfg, result)
        init = component_init(cfg, result)
        if mode == "evaluation_total":
            f_op = (E - H1) / cfg.H2 / E          # EUR per operating year -> EUR per week of E
            f_in = 1.0 / E
            w("The same terms in EUR per week of the evaluation horizon (operating terms x (E - H1) / H2 / E, "
              "transitory terms / E; the depot weeks are not split by component); the rows add up to J / E:")
            w("")
            w("| Term | EUR per week |")
            w("|---|---|")
            w(f"| operating: depot weeks | {cost['depot'] * f_op:,.0f} |")
            for l in range(cfg.L):
                w(f"| operating, {cfg.component_names[l]}: repairs | {split[l, 0] * cfg.H2 * f_op:,.0f} |")
                w(f"| operating, {cfg.component_names[l]}: replacements | {split[l, 1] * cfg.H2 * f_op:,.0f} |")
            w(f"| transitory: depot weeks | {cost['init_depot'] * f_in:,.0f} |")
            for l in range(cfg.L):
                w(f"| transitory, {cfg.component_names[l]}: repairs | {init[l, 0] * f_in:,.0f} |")
                w(f"| transitory, {cfg.component_names[l]}: replacements | {init[l, 1] * f_in:,.0f} |")
            w(f"| total | {cost['per_week_E']:,.0f} |")
        else:
            w("The same terms per week and per component (the depot weeks are not split):")
            w("")
            w("| Term | EUR per week |")
            w("|---|---|")
            w(f"| depot weeks | {cost['depot'] / cfg.H2:,.0f} |")
            for l in range(cfg.L):
                w(f"| {cfg.component_names[l]}: repairs | {split[l, 0]:,.0f} |")
                w(f"| {cfg.component_names[l]}: replacements | {split[l, 1]:,.0f} |")
            w(f"| total | {cost['per_week']:,.0f} |")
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
    parser.add_argument("--policy", default="default", choices=sorted(POLICIES),
                        help="interventions of the battery and tire cells (default: every tire replaced and the "
                             "battery repaired at every visit; see POLICIES)")
    parser.add_argument("--mission-weight", type=float, default=0.0,
                        help="weight of the damage cost in the cost of a mission pair (0: the plain missions)")
    parser.add_argument("--tire-share", type=float, default=1.0, help="factor of the tire weights in the damage cost")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).resolve()
    out = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_rotation.npz")
    report_path = Path(args.report) if args.report else input_path.with_name(input_path.stem + "_rotation_report.md")
    cfg = load_config(read_input(input_path))
    profiles = _profiles(cfg)
    sched, info, runs, notes = build_rotation(cfg, policy=args.policy, mission_weight=args.mission_weight,
                                              tire_share=args.tire_share)
    result = result_from_schedule(cfg, sched, profiles, runs)
    validator = check_result(cfg, result)
    tail_lines = gamma_checks(cfg, result, tail=not args.no_gamma_tail)
    write_source(out, sched)
    report_path.write_text(report_text(cfg, input_path, out, sched, info, runs, notes, result, validator, profiles,
                                       tail_lines, args.policy, args.mission_weight, args.tire_share), encoding="utf-8")
    ratios = component_ratios(cfg, runs)
    print(f"source: {out}\nreport: {report_path}")
    for r in ratios:
        print(f"{r['component']:14s} max state/cap {r['max_ratio']:.4f} (bus {r['bus']}), cells above 1: {r['cells_above_1']}")
    print(f"validator passed: {validator['passed']} (max violation {validator['max_violation']:.3g}); "
          f"objective {result['objective']:.2f}"
          + (f" EUR over E = {cfg.options['evaluation_horizon']} weeks, {result['objective'] / cfg.options['evaluation_horizon']:.2f} per week"
             if cfg.options["objective_mode"] == "evaluation_total" else " per week"))
    ok = validator["passed"] and all(r["cells_above_1"] == 0 and r["not_converged"] == 0 for r in ratios)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
