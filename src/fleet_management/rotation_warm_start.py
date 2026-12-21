"""
Depot-rotation warm start with a cost-aware improvement step (spec, "Warm Starts").

``build_rotation_warm_start(cfg, policy)`` builds a periodic schedule of depot visits and
returns ``(source, report)`` like ``build_greedy_warm_start``. The source holds ``H1``, ``H2``,
``x``, ``m``, ``r`` (and ``r_cycles`` if some cell has ``C > 1`` cycles) and the request
``complete_binary_start``. The greedy heuristic stays as the fall-back for an input whose
depot has no free slot.

Construction (weeks k = 0, ..., T - 1; the pattern of the visits repeats with the period H2):
1. Depot lanes (option ``visits="equal"``, the default). A week has ``F`` minus the largest demand free slots; they form lanes. A lane
   has H2 slots in the repetition. The bus at place ``b`` of a lane visits at the weeks
   ``b``, ``b + s``, ..., ``b + (n - 1) s`` modulo H2, with ``n`` the largest visit count that
   fits the slots and ``s = H2 // n``.
2. Order. The buses are ranked by the time to the cap of their cells, (cap - start) / (largest
   weekly increment), the smallest first; rank r goes to lane r mod (lanes), place r // (lanes).
   A week in which the buses away cannot cover the demand is repaired by swapping two buses.
   Option ``visits="by-need"`` replaces steps 1 and 2: ``visit_needs`` (the visits per year that the binding cell of
   each bus needs), ``allocate_visits`` (integers, sum at most the depot weeks of a year, scaled down in proportion
   if the needs are larger), ``place_visits`` (as even as possible over the weeks, one bus per lane and week) and
   ``repair_calendar`` (a week that cannot cover its demand). Steps 3 to 6 are the same.
3. Missions. Each week a minimum-cost assignment (scipy ``linear_sum_assignment``): 0 to keep
   the line of the week before, 1 to change, plus a penalty on the projected state at the
   next visit of the cells that are renewed at every visit.
4. Interventions. A cell with one cycle that may be replaced is replaced at every visit. A
   cell that may be repaired (and is not renewed) is repaired at every visit, the repair shared
   by the cycles. A cell with ``C > 1`` cycles that may be replaced gets its replacements at the
   last visit before its state would pass the cap, found by a forward simulation of the chained
   cycles; then a fix-up of the loop row.
5. Checks: the reference trajectory of the library and the structural validator.
6. Improvement step (``improve=True``). One pass over the interventions of every cell: try to
   remove each, or to move it to a later visit of the same bus; keep the change if the cell still
   passes its rows and the cost of the objective decreases. The work is bounded by one pass and
   by ``improve_time_limit``.

The module needs numpy and scipy only; the structural validator is imported inside the
functions that run it. It is exported as ``build_rotation_warm_start``.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleet_management.greedy_warm_start import (
    _cell_quantities,
    _cell_rows,
    _profiles,
    _reference_trajectory,
    _row_cap,
)

BIG = 1.0e6                    # cost of a pair that is not eligible
THETA = 0.90                   # missions: projected state / cap above which the penalty starts
PENALTY = 200.0                # missions: cost per unit of projected ratio above THETA
SAFETY = 0.995                 # replacement threshold: projected state / cap
LOOP_TOLERANCE = 1e-10
ROW_TOLERANCE = 1e-9           # a cell passes a row if its relative excess is at most this
POLICY_LOOP_MARGIN = 1e-8      # policy repairs-as-needed: y of a cell above y by rounding is raised by it
MAX_PLAN_VISITS = 6            # policy repairs-as-needed searches 3^n plans: a cell with more visits keeps the default
COMPLETION_TIME_LIMIT = 60.0   # completion_time_limit of the source, in seconds
IMPROVE_TIME_LIMIT = 600.0     # seconds of the improvement step

# Policies of the interventions after the missions (names as in the case-study script).
# default: renewed cells replaced and repairable cells repaired at every visit (module docstring, step 4).
# repairs-as-needed: for every renewed cell and every repairable cell with several cycles, the actions at its
# operating visits are searched exhaustively and the cheapest plan that stays below SAFETY x cap is kept.
POLICIES = {
    "default": (),
    "repairs-as-needed": ("renewed", "repaired"),
}

# Calendars of the depot visits (module docstring, steps 1 and 2).
# equal: every bus has the same number of visits per year. by-need: the visits of a year are shared by the need of the buses.
VISITS = ("equal", "by-need")


# ===========================================================================
# Report
# ===========================================================================
@dataclass(frozen=True)
class RotationWarmStartReport:
    """What the construction did (spec, "Warm Starts", report keys of the rotation start)."""
    policy: str
    repairs: int
    replacements: int
    feasible: bool
    validator_passed: bool
    maximum_violation: float
    cells_above_cap: int
    cells_not_settled: int
    maximum_state_ratio: float
    objective: float
    objective_before_improvement: float
    improvement_gain: float
    improvement_trials: int
    improvement_removed: int
    improvement_moved: int
    improvement_seconds: float
    lanes: int
    visits_per_bus: int
    notes: list = field(default_factory=list)
    visits_option: str = "equal"
    visits_shortfall: float = 0.0
    visits_by_class: list = field(default_factory=list)

    def as_dict(self) -> dict:
        """The keys, in this order, as plain Python types."""
        return {
            "policy": str(self.policy),
            "repairs": int(self.repairs),
            "replacements": int(self.replacements),
            "feasible": bool(self.feasible),
            "validator_passed": bool(self.validator_passed),
            "maximum_violation": float(self.maximum_violation),
            "cells_above_cap": int(self.cells_above_cap),
            "cells_not_settled": int(self.cells_not_settled),
            "maximum_state_ratio": float(self.maximum_state_ratio),
            "objective": float(self.objective),
            "objective_before_improvement": float(self.objective_before_improvement),
            "improvement_gain": float(self.improvement_gain),
            "improvement_trials": int(self.improvement_trials),
            "improvement_removed": int(self.improvement_removed),
            "improvement_moved": int(self.improvement_moved),
            "improvement_seconds": float(self.improvement_seconds),
            "lanes": int(self.lanes),
            "visits_per_bus": int(self.visits_per_bus),
            "notes": [str(n) for n in self.notes],
            "visits_option": str(self.visits_option),
            "visits_shortfall": float(self.visits_shortfall),
            "visits_by_class": [dict(c) for c in self.visits_by_class],
        }


# ===========================================================================
# 1. Cells, lanes and order
# ===========================================================================
def renewed_cells(cfg) -> np.ndarray:
    """Boolean ``(F, L)``: the cell has one cycle and may be replaced.

    Such a cell is renewed at every visit (a replacement closes its loop by itself). In the case study these
    are the tires.
    """
    return (np.asarray(cfg.cycles) == 1) & np.asarray(cfg.allow_replacement, dtype=bool)


def plan_row(rows: dict) -> tuple[str, float]:
    """The quantity and the bound that the plans of the replacements and the order of the buses use.

    The cap of a cap row; for a quadratic row, the side bound of the mean (the row itself is checked afterwards).
    """
    if rows["kind"] == "cap":
        return rows["q"], float(rows["cap"])
    return "mu", float(rows["side"])


def _cap_of(cfg, i, l, profiles, cache):
    key = (i, l)
    if key not in cache:
        cache[key] = _cell_rows(cfg, i, l, profiles)
    return cache[key]


def time_to_cap(cfg, profiles) -> np.ndarray:
    """Weeks until a bus reaches the bound of one of its cells with no intervention: the minimum over its cells.

    (bound - start) / (largest weekly increment over the eligible missions and the weeks); the cells without a
    positive increment give infinity.
    """
    cache = {}
    out = np.full(cfg.F, np.inf)
    for i in range(cfg.F):
        for l in range(cfg.L):
            rows = _cap_of(cfg, i, l, profiles, cache)
            q, cap = plan_row(rows)
            quantities = _cell_quantities(cfg, i, l, profiles)
            item = next(it for it in quantities if it["q"] == q)
            eligible = cfg.eligible[i]
            inc = item["increment"][eligible, :]
            top = float(inc.max()) if inc.size else 0.0
            top = max(top, float(item["off"].max()))
            if top > 0.0:
                out[i] = min(out[i], (cap - item["start"]) / top)
    return out


@dataclass(frozen=True)
class LaneGeometry:
    """Depot lanes: ``lanes`` parallel lanes, ``visits`` visits per bus and period, ``spacing`` weeks apart."""
    lanes: int
    visits: int
    spacing: int
    period: int


def lane_geometry(cfg) -> LaneGeometry:
    """Lanes and visit pattern from the input.

    ``lanes`` = F minus the largest demand of a week (the free slots of the depot). ``visits`` is the largest
    count n with n F <= lanes H2 (the lanes have room for it) and ceil(F / lanes) <= H2 // n (the places of a
    lane have distinct residues); ``spacing`` = H2 // n. The case study (F = 65, demand 61, H2 = 52) gives 4
    lanes and 3 visits 17 weeks apart.
    """
    F, period = int(cfg.F), int(cfg.H2)
    lanes = F - int(np.max(np.asarray(cfg.d).sum(axis=0)))
    if lanes < 1:
        raise ValueError("the depot has no free slot in some week: no rotation can be built")
    if F > lanes * period:
        raise ValueError("the lanes have fewer slots than buses: no rotation can be built")
    size = -(-F // lanes)
    visits = (lanes * period) // F
    while visits > 1 and size > period // visits:
        visits -= 1
    return LaneGeometry(lanes, visits, period // visits, period)


def lane_sizes(F: int, lanes: int) -> list[int]:
    """The ``F`` buses into ``lanes`` lanes (the first lanes take the remainder; case study 17, 16, 16, 16)."""
    base, extra = divmod(F, lanes)
    return [base + (1 if a < extra else 0) for a in range(lanes)]


def visit_weeks(place: int, geo: LaneGeometry) -> list[int]:
    """Residues modulo the period of the visits of the bus at ``place`` of a lane."""
    return [(place + geo.spacing * q) % geo.period for q in range(geo.visits)]


def build_lanes(order: list[int], F: int, geo: LaneGeometry):
    """Place the buses of ``order`` (most urgent first) into lanes: rank r to lane r mod lanes, place r // lanes.

    Returns ``slot`` (a list of F pairs ``(lane, place)``, indexed by bus) and the lane lists.
    """
    sizes = lane_sizes(F, geo.lanes)
    lane_lists = [[None] * sizes[a] for a in range(geo.lanes)]
    for rank, i in enumerate(order):
        a, b = rank % geo.lanes, rank // geo.lanes
        lane_lists[a][b] = i
    slot = [None] * F
    for a in range(geo.lanes):
        for b, i in enumerate(lane_lists[a]):
            slot[i] = (a, b)
    return slot, lane_lists


def depot_matrix(slot, F: int, T: int, geo: LaneGeometry) -> np.ndarray:
    """Boolean ``(F, T)``: the bus is in the depot in week k (the pattern repeats with the period)."""
    depot = np.zeros((F, T), dtype=bool)
    for i, (_, b) in enumerate(slot):
        residues = set(visit_weeks(b, geo))
        for k in range(T):
            depot[i, k] = (k % geo.period) in residues
    return depot


def _week_cost_matrix(cfg, k, avail, slots):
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


def repair_lanes(cfg, order, geo, notes):
    """Swap buses between places until every week can cover its demand; ``notes`` collects what was done."""
    F, T = cfg.F, cfg.T
    slot, lane_lists = build_lanes(order, F, geo)
    depot = depot_matrix(slot, F, T, geo)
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
                s2, l2 = build_lanes(trial, F, geo)
                d2 = depot_matrix(s2, F, T, geo)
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
# 2b. Visits by need
# ===========================================================================
def visit_needs(cfg, profiles) -> np.ndarray:
    """Visits per year ``(F,)`` that the binding cell of each bus needs (``visits="by-need"``, module docstring).

    Over the cells that are renewed at every visit or may be repaired (the other cells are not tied to the visits),
    with the weekly increment ``inc`` of the row quantity averaged over the operating weeks and over the lines that the
    bus may serve, weighted by the demand of the line: a renewed cell may wait ``(B - new) / inc`` weeks between two
    visits (``B`` the bound of the row); a repairable cell, after a repair at the fixed point (repair factor ``f``),
    ``B (1 - f) / inc`` weeks, or ``(B - new) / inc`` weeks if it may be replaced and this is longer. The need is
    ``H2 / (weeks)``, the largest over the cells of the bus; a bus without such a cell needs 0.
    """
    H1, H2 = cfg.H1, cfg.H2
    renewed = renewed_cells(cfg)
    weight = np.asarray(cfg.d, dtype=float)[:, H1:].sum(axis=1)
    out = np.zeros(cfg.F)
    cache = {}
    for i in range(cfg.F):
        w = weight * np.asarray(cfg.eligible[i], dtype=float)
        if w.sum() <= 0.0:
            continue
        for l in range(cfg.L):
            repairable = bool(cfg.allow_repair[i, l]) and not renewed[i, l]
            if not (renewed[i, l] or repairable):
                continue
            q, bound = plan_row(_cap_of(cfg, i, l, profiles, cache))
            item = next(it for it in _cell_quantities(cfg, i, l, profiles) if it["q"] == q)
            inc = float(w @ item["increment"][:, H1:].mean(axis=1) / w.sum())
            if inc <= 0.0:
                continue
            spans = []
            if repairable and item["factor"] < 1.0:
                spans.append(bound * (1.0 - item["factor"]))
            if renewed[i, l] or cfg.allow_replacement[i, l]:
                spans.append(bound - item["new"])
            span = max(spans) if spans else 0.0
            out[i] = max(out[i], H2 * inc / span if span > 0.0 else float(H2))
    return out


def allocate_visits(needs, capacity: int, period: int | None = None) -> np.ndarray:
    """Integer visits per year ``(F,)``, each at least 1, with sum ``capacity`` (the depot weeks of a year).

    Starting from one visit per bus, each further visit goes to the bus with the largest need per visit (a tie to the
    lowest index); a bus has at most ``period`` visits. The visits are then in proportion to the needs, scaled to the
    depot weeks: down if the needs exceed them (the buses then have a shortfall), up if they do not (every bus then has a
    margin).
    """
    target = np.maximum(np.asarray(needs, dtype=float), 1.0)
    n = np.ones(len(target), dtype=int)
    for _ in range(max(0, capacity - len(target))):
        ratio = target / n
        if period is not None:
            ratio = np.where(n < period, ratio, -1.0)
            if ratio.max() < 0.0:                             # every bus has a visit in every week
                break
        n[int(np.argmax(ratio))] += 1
    return n


def _nearest_free_week(target: int, occupied, used, lanes: int, period: int):
    """The week nearest to ``target`` (cyclic) with a free lane and not in ``used``; ``(week, distance)`` or ``None``."""
    for distance in range(period // 2 + 1):
        for week in dict.fromkeys(((target + distance) % period, (target - distance) % period)):
            if occupied[week] < lanes and week not in used:
                return week, distance
    return None


def place_visits(n, lanes: int, period: int) -> list[list[tuple[int, int]]]:
    """Calendar of every bus: its visits as ``(week, lane)``, at most one bus per lane and week.

    Greedy: the buses with the most visits first. For a bus with ``v`` visits the targets are ``phase + q period / v``;
    each goes to the free lane-week nearest to it, and the phase with the smallest total distance is kept (then the
    smallest load of the weeks, then the smallest phase).
    """
    n = [int(v) for v in n]
    if sum(n) > lanes * period:
        raise ValueError("the visits do not fit the lanes")
    occupied = [0] * period
    calendar: list = [None] * len(n)
    for b in sorted(range(len(n)), key=lambda b: (-n[b], b)):
        best = None
        for phase in range(max(1, -(-period // n[b]))):
            trial, used, cost, load = list(occupied), [], 0, 0
            for q in range(n[b]):
                found = _nearest_free_week(int(round(phase + q * period / n[b])) % period, trial, used, lanes, period)
                if found is None:
                    cost = None
                    break
                week, distance = found
                cost, load = cost + distance, load + trial[week]
                trial[week] += 1
                used.append(week)
            if cost is not None and (best is None or (cost, load, phase) < best[0]):
                best = ((cost, load, phase), used)
        if best is None:
            raise RuntimeError(f"no free lane-weeks for the {n[b]} visits of bus {b + 1}")
        calendar[b] = []
        for week in sorted(best[1]):
            calendar[b].append((week, occupied[week]))
            occupied[week] += 1
    return calendar


def calendar_depot(calendar, F: int, T: int, period: int) -> np.ndarray:
    """Boolean ``(F, T)``: the bus is in the depot in week k (the pattern repeats with the period)."""
    depot = np.zeros((F, T), dtype=bool)
    for i, visits in enumerate(calendar):
        for week, _ in visits:
            depot[i, week::period] = True
    return depot


def repair_calendar(cfg, calendar, n, lanes: int, period: int, notes):
    """Change the calendar until every week can cover its demand: swap the calendars of two buses with the same
    number of visits, or else move one visit of a bus in an infeasible week to the nearest free lane-week.
    ``notes`` collects what was done (at most 200 changes; else ``RuntimeError``). Returns the depot matrix."""
    F, T = cfg.F, cfg.T
    depot = calendar_depot(calendar, F, T, period)
    bad = {k for k in range(T) if not week_feasible(cfg, depot, k)}
    changes = 0

    def judge(trial_depot, residues):
        affected = {k for k in range(T) if k % period in residues}
        return (bad - affected) | {k for k in affected if not week_feasible(cfg, trial_depot, k)}

    while bad:
        if changes > 200:
            raise RuntimeError(f"the calendar cannot be repaired: weeks {sorted(bad)[:5]} have no feasible assignment")
        k = min(bad)
        visitors = [i for i in range(F) if depot[i, k]]
        done = False
        for v in visitors:                                          # a swap of two calendars
            for u in range(F):
                if u == v or depot[u, k] or n[u] != n[v]:
                    continue
                residues = {w for w, _ in calendar[v]} ^ {w for w, _ in calendar[u]}
                if not residues:
                    continue
                trial = depot.copy()
                trial[[v, u]] = trial[[u, v]]
                new_bad = judge(trial, residues)
                if len(new_bad) < len(bad):
                    calendar[v], calendar[u] = calendar[u], calendar[v]
                    depot, bad, done = trial, new_bad, True
                    notes.append(f"calendars of buses {v + 1} and {u + 1} swapped for week {k + 1}")
                    break
            if done:
                break
        if not done:                                                # else a move of one visit
            lane_use = [set() for _ in range(period)]
            for visits in calendar:
                for week, lane in visits:
                    lane_use[week].add(lane)
            for v in visitors:
                own = {w for w, _ in calendar[v]}
                for week, lane in calendar[v]:
                    if week != k % period:
                        continue
                    for w in sorted((w for w in range(period) if w not in own and len(lane_use[w]) < lanes),
                                    key=lambda w: min((w - week) % period, (week - w) % period)):
                        trial = depot.copy()
                        trial[v, :] = False
                        trial[v, :] = calendar_depot([[(x, 0) for x in own - {week} | {w}]], 1, T, period)[0]
                        new_bad = judge(trial, {week, w})
                        if len(new_bad) < len(bad):
                            free = min(set(range(lanes)) - lane_use[w])
                            calendar[v] = sorted([c for c in calendar[v] if c[0] != week] + [(w, free)])
                            depot, bad, done = trial, new_bad, True
                            notes.append(f"bus {v + 1}: visit of week {week + 1} moved to week {w + 1} for week {k + 1}")
                            break
                    if done:
                        break
                if done:
                    break
        if not done:
            raise RuntimeError(f"no change makes week {k + 1} feasible")
        changes += 1
    return depot


def visit_plan(cfg, profiles, geo, notes):
    """The visit calendar of ``visits="by-need"``: needs, allocation, placement and repair. Returns a dictionary with
    ``depot``, ``calendar`` (per bus, ``(week, lane)``), ``visits`` and ``needs``; ``notes`` collects the shortfall."""
    needs = visit_needs(cfg, profiles)
    capacity = geo.lanes * geo.period
    n = allocate_visits(needs, capacity, geo.period)
    calendar = place_visits(n, geo.lanes, geo.period)
    depot = repair_calendar(cfg, calendar, n, geo.lanes, geo.period, notes)
    short = float(np.maximum(needs - n, 0.0).sum())
    notes.append(f"visits by need: {int(n.sum())} of {capacity} depot weeks of a year used; the needs add up to "
                 f"{float(np.maximum(needs, 1.0).sum()):.1f}"
                 + (f", shortfall {short:.1f} visits" if short > 1e-9 else ""))
    return {"depot": depot, "calendar": calendar, "visits": n, "needs": needs}


def bus_classes(cfg, needs) -> np.ndarray:
    """Class label ``(F,)`` of every bus: equal eligibility, costs and need (the bus types of the case study); the
    classes are numbered by increasing need."""
    keys = [(np.asarray(cfg.eligible[i]).tobytes(), np.asarray(cfg.C_R[i], dtype=float).tobytes(),
             np.asarray(cfg.C_rep[i], dtype=float).tobytes(), round(float(needs[i]), 6)) for i in range(cfg.F)]
    order = sorted(set(keys), key=lambda key: (key[3], keys.index(key)))
    return np.array([order.index(key) for key in keys])


def cyclic_gap(weeks, period: int) -> int:
    """The largest cyclic gap between two consecutive visits (``period`` for one visit)."""
    weeks = sorted(set(int(w) for w in weeks))
    if not weeks:
        return period
    return max((weeks[(a + 1) % len(weeks)] - weeks[a]) % period or period for a in range(len(weeks)))


def visit_summary(cfg, depot, needs) -> list[dict]:
    """Per class of buses (``bus_classes``): ``buses``, mean ``need``, mean ``visits``, ``shortfall`` (the sum over the
    buses of max(0, need - visits)) and ``largest_gap`` in weeks."""
    labels = bus_classes(cfg, needs)
    period = cfg.H2
    out = []
    for c in range(int(labels.max()) + 1):
        members = [i for i in range(cfg.F) if labels[i] == c]
        visits = np.array([int(depot[i, :period].sum()) for i in members])
        need = np.asarray(needs)[members]
        out.append({"class": c + 1, "buses": len(members), "need": float(need.mean()), "visits": float(visits.mean()),
                    "shortfall": float(np.maximum(need - visits, 0.0).sum()),
                    "largest_gap": max(cyclic_gap(np.nonzero(depot[i, :period])[0], period) for i in members)})
    return out


# ===========================================================================
# 3. Missions
# ===========================================================================
def damage_cost(cfg, profiles, renewed_share: float = 1.0) -> np.ndarray:
    """Cost in EUR of the damage of a bus-week on a mission, ``(F, M, T)``: the sum over the cells of weight x increment.

    The weight of a repairable cell that is not renewed is C_R (a repair removes damage at that price); of any other
    replaceable cell it is C_rep / cap (a replacement removes the damage at the cap), times ``renewed_share`` for a
    renewed cell. Only cells with a cap row count. The depot and idle weeks are not counted.
    """
    out = np.zeros((cfg.F, cfg.M, cfg.T))
    renewed = renewed_cells(cfg)
    for i in range(cfg.F):
        for l in range(cfg.L):
            rows = _cell_rows(cfg, i, l, profiles)
            if rows["kind"] != "cap":
                continue
            if not renewed[i, l] and cfg.allow_repair[i, l] and cfg.C_R[i, l] > 0:
                w = float(cfg.C_R[i, l])
            elif cfg.allow_replacement[i, l]:
                w = float(cfg.C_rep[i, l]) / rows["cap"] * (renewed_share if renewed[i, l] else 1.0)
            else:
                continue
            item = next(q for q in _cell_quantities(cfg, i, l, profiles) if q["q"] == rows["q"])
            out[i] += w * item["increment"]
    return out


def assign_missions(cfg, profiles, depot, y_floor=None, damage=None, weight=0.0):
    """The assignment ``x`` ``(F, M + 1, T)`` by weekly minimum-cost matching with a state penalty.

    ``depot`` is ``(F, T)``. A bus in the depot has ``x[i, 0, k] = 1``; a bus without a place in a week is idle
    (all zero). The penalty reads the mean ``mu`` of the cells that are renewed at every visit and have a cap
    row on ``mu``; their state is tracked with the replacement at every visit. With ``damage`` ``(F, M, T)`` (see
    ``damage_cost``) the cost of a pair also has ``weight`` x damage.
    """
    F, M, L, T = cfg.F, cfg.M, cfg.L, cfg.T
    renewed = renewed_cells(cfg)
    cache = {}
    caps = np.full((F, L), np.inf)
    for i in range(F):
        for l in range(L):
            if renewed[i, l]:
                rows = _cap_of(cfg, i, l, profiles, cache)
                if rows["kind"] == "cap" and rows["q"] == "mu":
                    caps[i, l] = rows["cap"]
    tracked = [l for l in range(L) if np.isfinite(caps[:, l]).any()]
    state = np.asarray(cfg.mu_0, dtype=float).copy()
    new = np.asarray(cfg.replacement_mu, dtype=float)
    mu = profiles["mu"]                                   # (F, L, M, T)
    x = np.zeros((F, M + 1, T))
    previous = -np.ones(F, dtype=int)
    period = int(cfg.H2)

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
                for l in tracked:
                    if np.isfinite(caps[i, l]):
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
                for l in tracked:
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
            for l in tracked:
                if np.isfinite(caps[i, l]):
                    state[i, l] += mu[i, l, j, k]
    return x


# ===========================================================================
# 4. Interventions
# ===========================================================================
class Intervention:
    """The arrays of a schedule: ``x``, ``m``, ``r`` ``(F, L, T)`` and ``rc`` ``(F, L, C_max, H2)``.

    ``loop_margin`` > 0: the ``y`` of a cell whose last state is above ``y`` by rounding is raised by it
    (``run_cell``); the policy ``repairs-as-needed`` sets it.
    """

    def __init__(self, cfg, x, loop_margin: float = 0.0):
        self.cfg = cfg
        self.x = x
        self.m = np.zeros((cfg.F, cfg.L, cfg.T))
        self.r = np.zeros((cfg.F, cfg.L, cfg.T))
        self.rc = np.zeros((cfg.F, cfg.L, int(np.max(cfg.cycles)), cfg.H2))
        self.loop_margin = loop_margin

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
        source = {"H1": cfg.H1, "H2": cfg.H2, "x": self.x, "m": self.m, "r": self.r}
        if int(np.max(cfg.cycles)) > 1:
            source["r_cycles"] = self.rc
        source.update({"complete_binary_start": True, "completion_time_limit": COMPLETION_TIME_LIMIT})
        return source

    def copy(self):
        other = Intervention(self.cfg, self.x.copy(), self.loop_margin)
        other.m, other.r, other.rc = self.m.copy(), self.r.copy(), self.rc.copy()
        return other


def chain_days(cfg, C: int) -> list[int]:
    """Week of every day of the chain: the transitory phase, then ``C`` operating years."""
    return list(range(cfg.H1)) + [cfg.H1 + h for _ in range(C) for h in range(cfg.H2)]


def day_increments(cfg, x, i, item, days):
    """Increment of ``item`` on every day of the chain if the cell gets no intervention that day."""
    served = x[i, 1:, :]
    served_mission = np.where(served.sum(axis=0) > 0.5, served.argmax(axis=0), -1)
    inc = np.zeros(len(days))
    for d, k in enumerate(days):
        inc[d] = item["increment"][served_mission[k], k] if served_mission[k] >= 0 else item["off"][k]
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


def row_excess(cfg, i, l, quantities, rows, trans, op) -> float:
    """Relative excess of the reliability row of a cell over the transitory and the operating days (0 if it holds).

    A cap row: (largest state - cap) / cap. A quadratic row: the largest violation of the row, of its side row and of
    ``v_max_user``, divided by the natural range of its quantity (the side row by ``tau``), as ``_cell_excess``.
    """
    q = rows["q"]
    ranges = {item["q"]: item["range"] for item in quantities}
    state = np.concatenate([trans[q], op[q]])
    if rows["kind"] == "cap":
        return max(0.0, float(np.max(state)) / float(rows["cap"]) - 1.0)
    mu = np.concatenate([trans["mu"], op["mu"]])
    caps = _row_cap(mu, float(cfg.tau[i, l]), rows["c2"], rows["c1"], rows["form"], rows["tangent_ref"],
                    cfg.pwl_points)
    terms = [max(0.0, float(np.max(state - caps))) / ranges[q],
             max(0.0, float(np.max(mu - rows["side"]))) / float(cfg.tau[i, l])]
    if math.isfinite(rows["v_max_user"]) and "v" in trans:
        v = np.concatenate([trans["v"], op["v"]])
        terms.append(max(0.0, float(np.max(v - rows["v_max_user"]))) / ranges["v"])
    return max(terms)


def run_cell(cfg, sched, i, l, quantities, rows, iterations=40):
    """Transitory states, the fixed point ``y`` and the operating states of a cell.

    ``y`` starts at the state of day ``H1`` and grows to the state of the last day of the last cycle until
    that state is at most ``y`` (spec, Loop Constraint: y >= s_H1, s_T <= y). Returns a dictionary with
    ``y``, ``trans`` and ``op`` (``q -> array``), ``converged``, ``ratio`` (largest state of the row
    quantity over its cap, over the transitory and the operating days; NaN for a row without a cap) and
    ``excess`` (the relative excess of the row, ``row_excess``).
    """
    states, anchors = _reference_trajectory(cfg, sched.x, sched.m, sched.r, i, l, quantities, sched.rc)
    if anchors:
        raise NotImplementedError("a cell with an anchored repair law is not handled by the rotation start")
    margin = getattr(sched, "loop_margin", 0.0)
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
            if margin > 0.0 and any(end[q] > y[q] for q in y):      # make the loop row exact, not within rounding
                y = {q: (end[q] + margin if end[q] > y[q] else y[q]) for q in y}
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
    return {"y": y, "trans": trans, "op": op, "converged": converged, "ratio": ratio,
            "excess": row_excess(cfg, i, l, quantities, rows, trans, op)}


def cell_passes(run) -> bool:
    """Whether the run of a cell settled and its reliability row holds."""
    return bool(run["converged"] and run["excess"] <= ROW_TOLERANCE)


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
    q, cap = plan_row(rows)
    item = next(it for it in quantities if it["q"] == q)
    inc = day_increments(cfg, sched.x, i, item, days)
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
    q = plan_row(rows)[0]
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
# Policies of the interventions of the renewed and the repaired cells
# ===========================================================================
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


def cell_cost(cfg, sched, i, l, quantities, run) -> float:
    """Cost of the cell in the objective of the instance: w_init x transitory cost + w_op x cost of one year."""
    w_init, w_op = mode_weights(cfg)
    return (w_op * cell_year_cost(cfg, sched, i, l, quantities, run)["total"]
            + w_init * cell_trans_cost(cfg, sched, i, l, quantities, run))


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


def best_operating_plan(cfg, sched, i, l, quantities, rows, weeks, actions, safety=SAFETY):
    """The cheapest plan of the operating visits ``weeks`` over ``actions`` whose cell stays below SAFETY x cap.

    The cost is that of the objective mode of the instance (``cell_cost``). The transitory interventions of the
    cell are kept. Returns ``(plan, cost)`` or ``None``; the cell is left with the plan found (or as it was last
    tried if there is none: the caller restores it).
    """
    best = None
    for plan in itertools.product(actions, repeat=len(weeks)):
        set_operating_plan(cfg, sched, i, l, weeks, plan)
        run = run_cell(cfg, sched, i, l, quantities, rows)
        if not run["converged"] or not run["excess"] <= ROW_TOLERANCE:
            continue
        if rows["kind"] == "cap" and not run["ratio"] <= safety:
            continue
        cost = cell_cost(cfg, sched, i, l, quantities, run)
        key = (round(cost, 6), sum(a > 0 for a in plan), sum(a == 2 for a in plan))
        if best is None or key < best[0]:
            best = (key, plan)
    if best is None:
        return None
    set_operating_plan(cfg, sched, i, l, weeks, best[1])
    return best[1], best[0][0]


def default_interventions(cfg, sched, i, depot_row) -> None:
    """Step 4 of the docstring for bus ``i``: renewed cells replaced, other repairable cells repaired, at every visit."""
    renewed = renewed_cells(cfg)
    for k in range(cfg.T):
        if not depot_row[k]:
            continue
        for l in range(cfg.L):
            if renewed[i, l]:
                sched.put_replacement(i, l, 0, k)
            if cfg.allow_repair[i, l] and not renewed[i, l]:
                sched.m[i, l, k] = 1.0


def policy_bus(cfg, sched, profiles, i, flags, counters=None, safety=SAFETY):
    """Choose the interventions of the renewed and the repaired cells of bus ``i`` by the ``flags`` of a policy.

    A renewed cell searches nothing, a repair or a replacement at each operating visit (a repair only if it may
    be repaired); a repairable cell with several cycles searches nothing or a repair. Returns ``(fixed, ok)``: the
    repaired cells that keep their plan, and whether every cell found a plan below the cap (a cell without one
    keeps the default plan).
    """
    H1, T = cfg.H1, cfg.T
    renewed = renewed_cells(cfg)
    weeks = [k for k in range(H1, T) if sched.x[i, 0, k] > 0.5]
    fixed, ok = set(), True
    for l in range(cfg.L):
        quantities = _cell_quantities(cfg, i, l, profiles)
        rows = _cell_rows(cfg, i, l, profiles)
        if renewed[i, l] and "renewed" in flags:
            actions = (0, 1, 2) if cfg.allow_repair[i, l] else (0, 2)
            kind = "renewed"
        elif not renewed[i, l] and cfg.allow_repair[i, l] and cfg.cycles[i, l] > 1 and "repaired" in flags:
            actions = (0, 1)
            kind = "repaired"
        else:
            continue
        if len(weeks) > MAX_PLAN_VISITS:                 # too many plans to search: the default plan stays
            continue
        before = (sched.m[i, l].copy(), sched.r[i, l].copy(), sched.rc[i, l].copy())
        found = best_operating_plan(cfg, sched, i, l, quantities, rows, weeks, actions, safety)
        if counters is not None:
            counters[kind + "_cells"] += 1
        if found is None:
            sched.m[i, l], sched.r[i, l], sched.rc[i, l] = before
            ok = False
        elif counters is not None:
            counters[kind] += int(not np.array_equal(before[0], sched.m[i, l]) or
                                  not np.array_equal(before[1], sched.r[i, l]))
        if kind == "repaired":
            fixed.add((i, l))
    return fixed, ok


def apply_policy(cfg, sched, profiles, policy, notes):
    """Choose the interventions of the renewed and the repaired cells by ``policy``.

    Returns the repaired cells that are fixed and the buses with a cell that has no plan below the cap."""
    flags = POLICIES[policy]
    fixed, failed = set(), []
    counters = {"renewed": 0, "repaired": 0, "renewed_cells": 0, "repaired_cells": 0}
    for i in range(cfg.F):
        f, ok = policy_bus(cfg, sched, profiles, i, flags, counters)
        fixed |= f
        if not ok:
            failed.append(i)
            notes.append(f"bus {i + 1}: a cell has no plan of the policy below the cap; the default plan is kept")
    notes.append(f"policy {policy}: {counters['renewed']} of {counters['renewed_cells']} renewed cells and "
                 f"{counters['repaired']} of {counters['repaired_cells']} repaired cells differ from the default plan")
    return fixed, failed


# ===========================================================================
# The schedule
# ===========================================================================
def build_schedule(cfg, profiles, notes, geo, y_floor=None, order=None, mission_weight=0.0, renewed_share=1.0,
                   loop_margin=0.0, plan=None):
    """Lanes, missions and interventions. Returns ``(sched, info)``.

    ``plan`` (``visit_plan``) is the visit calendar of ``visits="by-need"``; without it the lanes are built from ``order``.
    """
    if plan is not None:
        order, slot, lane_lists, depot = None, None, None, plan["depot"]
    else:
        if order is None:
            order = [int(i) for i in np.argsort(time_to_cap(cfg, profiles), kind="stable")]
        slot, lane_lists, depot = repair_lanes(cfg, order, geo, notes)
    damage = damage_cost(cfg, profiles, renewed_share) if mission_weight > 0.0 else None
    x = assign_missions(cfg, profiles, depot, y_floor=y_floor, damage=damage, weight=mission_weight)
    sched = Intervention(cfg, x, loop_margin)
    for i in range(cfg.F):
        default_interventions(cfg, sched, i, depot[i])
    info = {"order": order, "slot": slot, "lanes": lane_lists, "depot": depot, "geometry": geo}
    if plan is not None:
        info["calendar"] = plan["calendar"]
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
            y[i, l] = run["y"][plan_row(rows)[0]]
    return runs, y


def build_rotation(cfg, passes: int = 3, policy: str = "default", mission_weight: float = 0.0,
                   renewed_share: float = 1.0, improve: bool = False, improve_time_limit: float = IMPROVE_TIME_LIMIT,
                   visits: str = "equal"):
    """The whole construction. Returns ``(sched, info, runs, notes)``.

    ``visits`` (see ``VISITS``) is the calendar of the depot: ``equal`` the lanes of the module docstring, ``by-need``
    the visits shared by the need of the buses (``visit_plan``). ``info["needs"]`` and ``info["visit_summary"]`` hold the
    needs and the visits, shortfall and largest gap per class of buses.

    A pass builds the lanes, the missions and the interventions. If a cell passes its cap, the next pass gives
    the mission penalty the state ``y`` at the start of the operating phase (``y_floor``). ``policy`` (see
    ``POLICIES``) chooses the interventions of the renewed and the repaired cells after the missions; ``default``
    keeps the construction of the module docstring. With ``improve`` the improvement step follows (``improve_schedule``);
    ``info["improvement"]`` then holds its statistics. Raises ``ValueError`` for an unknown policy or a depot without
    a free slot.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {sorted(POLICIES)}")
    if visits not in VISITS:
        raise ValueError(f"unknown visits {visits!r}; choose one of {list(VISITS)}")
    geo = lane_geometry(cfg)
    loop_margin = 0.0 if policy == "default" else POLICY_LOOP_MARGIN
    profiles = _profiles(cfg)
    notes: list[str] = []
    plan, plan_notes = None, []
    if visits == "by-need":
        plan = visit_plan(cfg, profiles, geo, plan_notes)
    y_floor = None
    for number in range(passes):
        pass_notes: list[str] = list(plan_notes)
        sched, info = build_schedule(cfg, profiles, pass_notes, geo, y_floor=y_floor, mission_weight=mission_weight,
                                     renewed_share=renewed_share, loop_margin=loop_margin, plan=plan)
        fixed = ()
        if policy != "default":
            fixed, _ = apply_policy(cfg, sched, profiles, policy, pass_notes)
        forced: list = []
        runs, y = settle_all(cfg, sched, profiles, pass_notes, forced, fixed)
        total = int(np.sum((cfg.cycles > 1) & cfg.allow_replacement))
        pass_notes.append(f"{len(forced)} of {total} cells with cycles needed a replacement at the last visit of the "
                          "last cycle (the plain plan did not close the loop row)")
        over = [(i, l) for (i, l), run in runs.items() if not (run["ratio"] <= 1.0 + 1e-9 or math.isnan(run["ratio"]))]
        notes = pass_notes
        if not over or number == passes - 1:
            if number > 0:
                notes.append(f"{number + 1} passes of the missions (the state y of the operating start fed back)")
            break
        y_floor = y
    info["visits"] = visits
    info["needs"] = visit_needs(cfg, profiles) if plan is None else plan["needs"]
    info["visit_summary"] = visit_summary(cfg, info["depot"], info["needs"])
    info["improvement"] = None
    if improve:
        info["improvement"] = improve_schedule(cfg, sched, profiles, runs, notes, improve_time_limit)
    return sched, info, runs, notes


# ===========================================================================
# Improvement step
# ===========================================================================
def _cell_interventions(cfg, sched, i, l) -> list[tuple[str, int, int]]:
    """The interventions of cell ``(i, l)`` as ``(kind, cycle, week)``: ``"r"`` a replacement of the cycle (0-based),
    ``"m"`` a repair (shared by the cycles); replacements first, then repairs, each by week."""
    H1, T = cfg.H1, cfg.T
    C = int(cfg.cycles[i, l])
    out = [("r", 0, k) for k in range(H1) if sched.r[i, l, k] > 0.5]
    if C > 1:
        for c in range(C):
            out += [("r", c, H1 + h) for h in range(cfg.H2) if sched.rc[i, l, c, h] > 0.5]
    else:
        out += [("r", 0, k) for k in range(H1, T) if sched.r[i, l, k] > 0.5]
    return out + [("m", 0, k) for k in range(T) if sched.m[i, l, k] > 0.5]


def _set_intervention(sched, i, l, kind, c, k, value) -> None:
    if kind == "m":
        sched.m[i, l, k] = value
    else:
        sched.put_replacement(i, l, c, k, value)


def _occupied(cfg, sched, i, l, kind, c, k) -> bool:
    """Whether week ``k`` of the cell already has an intervention that excludes ``kind`` of cycle ``c``."""
    if kind == "m":
        if k < cfg.H1:
            return bool(sched.r[i, l, k] > 0.5 or sched.m[i, l, k] > 0.5)
        return bool(sched.m[i, l, k] > 0.5 or sched.rc[i, l, :, k - cfg.H1].max() > 0.5 or sched.r[i, l, k] > 0.5)
    if sched.m[i, l, k] > 0.5:
        return True
    if k < cfg.H1 or cfg.cycles[i, l] == 1:
        return bool(sched.r[i, l, k] > 0.5)
    return bool(sched.rc[i, l, c, k - cfg.H1] > 0.5)


def improve_schedule(cfg, sched, profiles, runs, notes, time_limit: float = IMPROVE_TIME_LIMIT) -> dict:
    """Cost-aware improvement of the interventions of a schedule (one pass; ``sched`` and ``runs`` are updated).

    For every cell, for each of its interventions in the order of ``_cell_interventions``: first try to remove it,
    then to move it to a later visit of the same bus in the same phase (and the same cycle), and keep the first
    change after which the cell settles, its reliability row holds (``cell_passes``) and ``cell_cost`` decreases.
    The missions and the depot weeks do not change, so the cost of the objective is the sum of the cell costs plus
    a constant. The pass stops after ``time_limit`` seconds. Returns the statistics: ``trials``, ``removed``,
    ``moved``, ``gain`` (decrease of the cost of the objective), ``seconds`` and ``stopped`` (whether the time ran out).
    """
    start = time.perf_counter()
    stats = {"trials": 0, "removed": 0, "moved": 0, "gain": 0.0, "seconds": 0.0, "stopped": False}
    for i in range(cfg.F):
        visits = [k for k in range(cfg.T) if sched.x[i, 0, k] > 0.5]
        for l in range(cfg.L):
            quantities = _cell_quantities(cfg, i, l, profiles)
            rows = _cell_rows(cfg, i, l, profiles)
            run = runs[(i, l)]
            if not cell_passes(run):                      # a cell that does not pass is left alone
                continue
            cost = cell_cost(cfg, sched, i, l, quantities, run)
            for kind, c, k in _cell_interventions(cfg, sched, i, l):
                if time.perf_counter() - start > time_limit:
                    stats["stopped"] = True
                    break
                phase = (lambda w: w < cfg.H1) if k < cfg.H1 else (lambda w: w >= cfg.H1)
                targets = [None] + [w for w in visits if w > k and phase(w)]
                _set_intervention(sched, i, l, kind, c, k, 0.0)
                for target in targets:
                    if target is not None:
                        if _occupied(cfg, sched, i, l, kind, c, target):
                            continue
                        _set_intervention(sched, i, l, kind, c, target, 1.0)
                    trial = run_cell(cfg, sched, i, l, quantities, rows)
                    stats["trials"] += 1
                    new_cost = cell_cost(cfg, sched, i, l, quantities, trial) if cell_passes(trial) else math.inf
                    if new_cost < cost - 1e-9 * max(1.0, abs(cost)):
                        stats["gain"] += cost - new_cost
                        stats["removed" if target is None else "moved"] += 1
                        cost, run = new_cost, trial
                        runs[(i, l)] = trial
                        break
                    if target is not None:
                        _set_intervention(sched, i, l, kind, c, target, 0.0)
                else:
                    _set_intervention(sched, i, l, kind, c, k, 1.0)       # no change kept: the intervention stays
    stats["seconds"] = time.perf_counter() - start
    notes.append(f"improvement step: {stats['trials']} trials, {stats['removed']} interventions removed, "
                 f"{stats['moved']} moved, cost of the objective down by {stats['gain']:,.2f} in "
                 f"{stats['seconds']:.1f} s" + ("; stopped by the time limit" if stats["stopped"] else ""))
    return stats


# ===========================================================================
# Result for the structural validator, objective and counts
# ===========================================================================
def result_from_schedule(cfg, sched, profiles, runs):
    """The result dictionary of the schedule, built from the runs (``mu``, ``v``, ``R``, ``K`` where tracked, ``y``, ``z``)."""
    F, L, T, H1, H2 = cfg.F, cfg.L, cfg.T, cfg.H1, cfg.H2
    c_max = int(np.max(cfg.cycles))
    names = ("mu", "K", "v", "R")
    full = {n: np.full((F, L, T), np.nan) for n in names}
    per = {n: np.full((F, L, c_max, H2), np.nan) for n in names}
    y_out = {n: np.full((F, L), np.nan) for n in names}
    z = np.zeros((F, L, T))
    z_c = np.full((F, L, c_max, H2), np.nan)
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
            for name in names:
                if name not in op:
                    continue
                full[name][i, l, :H1] = trans[name]
                full[name][i, l, H1:] = op[name][:H2]
                y_out[name][i, l] = run["y"][name]
                for c in range(C):
                    per[name][i, l, c] = op[name][c * H2:(c + 1) * H2]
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
              "x": sched.x, "m": sched.m, "r": sched.r, "mu": full["mu"], "K": full["K"], "R": full["R"],
              "z": z, "u": 0.0, "objective": 0.0,
              "mu_cycles": per["mu"], "K_cycles": per["K"], "R_cycles": per["R"],
              "z_cycles": z_c, "r_cycles": r_c, "y_mu": y_out["mu"], "y_K": y_out["K"]}
    if np.isfinite(full["v"]).any():
        result.update({"v": full["v"], "v_cycles": per["v"], "y_v": y_out["v"]})
    if np.isfinite(full["R"]).any():
        result["y_R"] = y_out["R"]
    from fleet_management.validation.validator import recomputed_objective
    result["objective"] = recomputed_objective(cfg, result)
    return result


def check_schedule(cfg, result) -> dict:
    """The structural validator on the result of a schedule (``check_result``).

    The result comes from the exact reference trajectory, so the polish of the validator (rounding of a solver
    output) is not applied where the validator offers that option.
    """
    import inspect
    from fleet_management.validation.validator import check_result
    if "polish" in inspect.signature(check_result).parameters:
        return check_result(cfg, result, polish=False)
    return check_result(cfg, result)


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


def structure_checks(cfg, sched, info) -> dict:
    """Demand, depot load and gaps of the schedule (a bus is in the depot where ``x[i, 0, k] = 1``)."""
    x = sched.x
    period = cfg.H2
    served = x[:, 1:, :].sum(axis=0)
    depot_per_week = x[:, 0, :].sum(axis=0)
    gaps = []
    for i in range(cfg.F):
        residues = sorted(k for k in range(period) if info["depot"][i, k])
        if residues:
            cyc = [(residues[(a + 1) % len(residues)] - residues[a]) % period or period for a in range(len(residues))]
            gaps.append(max(cyc))
    return {
        "demand_met_every_week": bool(np.all(served == cfg.d)),
        "max_depot_per_week": int(depot_per_week.max()),
        "min_depot_per_week": int(depot_per_week.min()),
        "free_buses_per_week_min_max": (int((cfg.F - served.sum(axis=0)).min()), int((cfg.F - served.sum(axis=0)).max())),
        "max_cyclic_gap": int(max(gaps)),
        "min_visits_per_year": int(min(info["depot"][i, :period].sum() for i in range(cfg.F))),
        "max_visits_per_year": int(max(info["depot"][i, :period].sum() for i in range(cfg.F))),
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


# ===========================================================================
# Entry point
# ===========================================================================
def build_rotation_warm_start(cfg, policy: str = "default", *, improve: bool = True,
                              improve_time_limit: float = IMPROVE_TIME_LIMIT, mission_weight: float = 0.0,
                              renewed_share: float = 1.0, visits: str = "equal"
                              ) -> tuple[dict, RotationWarmStartReport]:
    """Build a warm-start source and its report from the input (spec, "Warm Starts", the rotation start).

    ``cfg`` is the normalised configuration (``load_config``). ``policy`` is ``"default"`` or
    ``"repairs-as-needed"`` (``POLICIES``). With ``improve`` the improvement step runs after the construction; if
    the improved schedule fails the structural validator or does not lower the objective, the schedule of the
    construction is returned. The source has the same keys as that of ``build_greedy_warm_start``. The report counts
    the interventions and states whether the start passes every cap and the structural validator (``feasible``).
    ``visits`` is ``"equal"`` or ``"by-need"`` (``VISITS``). Raises ``ValueError`` for an unknown policy or ``visits``, or
    a depot without a free slot.
    """
    profiles = _profiles(cfg)
    sched, info, runs, notes = build_rotation(cfg, policy=policy, mission_weight=mission_weight,
                                              renewed_share=renewed_share, visits=visits)
    result = result_from_schedule(cfg, sched, profiles, runs)
    check = check_schedule(cfg, result)
    objective_before = float(result["objective"])
    stats = {"trials": 0, "removed": 0, "moved": 0, "gain": 0.0, "seconds": 0.0}
    if improve:
        trial_sched = sched.copy()
        trial_runs = dict(runs)
        trial_notes: list[str] = []
        stats = improve_schedule(cfg, trial_sched, profiles, trial_runs, trial_notes, improve_time_limit)
        trial_result = result_from_schedule(cfg, trial_sched, profiles, trial_runs)
        trial_check = check_schedule(cfg, trial_result)
        if trial_check["passed"] >= check["passed"] and trial_result["objective"] <= objective_before:
            sched, runs, result, check = trial_sched, trial_runs, trial_result, trial_check
            notes.extend(trial_notes)
        else:
            notes.append("improvement step: the improved schedule failed the validator or did not lower the "
                         "objective; the schedule of the construction is kept")
            stats = dict(stats, removed=0, moved=0, gain=0.0)
    ratios = component_ratios(cfg, runs)
    above = sum(r["cells_above_1"] for r in ratios)
    unsettled = sum(r["not_converged"] for r in ratios)
    cells_excess = sum(1 for run in runs.values() if not cell_passes(run))
    top = [r["max_ratio"] for r in ratios if math.isfinite(r["max_ratio"])]
    geo = info["geometry"]
    report = RotationWarmStartReport(
        policy=policy,
        repairs=int(sched.m.sum()),
        replacements=int(sched.r.sum()),
        feasible=bool(check["passed"]) and cells_excess == 0,
        validator_passed=bool(check["passed"]),
        maximum_violation=float(check["max_violation"]),
        cells_above_cap=int(above),
        cells_not_settled=int(unsettled),
        maximum_state_ratio=float(max(top)) if top else math.nan,
        objective=float(result["objective"]),
        objective_before_improvement=objective_before,
        improvement_gain=objective_before - float(result["objective"]),
        improvement_trials=int(stats["trials"]),
        improvement_removed=int(stats["removed"]),
        improvement_moved=int(stats["moved"]),
        improvement_seconds=float(stats["seconds"]),
        lanes=geo.lanes,
        visits_per_bus=geo.visits if visits == "equal" else int(info["depot"][:, :cfg.H2].sum(axis=1).max()),
        notes=list(notes),
        visits_option=visits,
        visits_shortfall=float(sum(c["shortfall"] for c in info["visit_summary"])),
        visits_by_class=info["visit_summary"],
    )
    return sched.source(), report
