"""Column generation (Dantzig-Wolfe decomposition by vehicle) and price-and-branch for the fleet model (a prototype).

Usage: python colgen.py INPUT [--relaxation-rows] [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}]
       [--v3-form {plus,drop}] [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE] [--start RESULT.h5]
       [--time-limit S] [--pricing-time-limit S] [--pricing-gap G] [--pool N] [--smoothing A] [--center-from-lp] [--box DELTA]
       [--workers W] [--threads N] [--tol T] [--m-art M] [--per-vehicle] [--master-ip-time-limit S (0: no master IP)]
       [--master-ip-gap G] [--best-cost EUR] [--expected-cost EUR] [--lp-time-limit S] [--out REPORT.md]
       [--schedule-out FILE.npz]

Notation of results/notes/gap_blending_2026-12-22.tex and dw_core.py: vehicle sets X_i (blocks of the model), the
coverage rows demand_{j}_{k} as the only linking rows, the Lagrangian L(lmbda) = lmbda.d + ObjCon + sum_i v_i(lmbda)
(a valid lower bound on the optimum for every lmbda), the master problem with convexity rows.

The restricted master LP (Gurobi, kept and warm-started between iterations), over the units u (n_u vehicles each):
    min  sum_u sum_s c_s theta_us + M_art sum_{j,k} (a+_jk + a-_jk)
    s.t. sum_u sum_s a_s(j,k) theta_us + a+_jk - a-_jk = d_jk        (dual lmbda_jk)
         sum_s theta_us = n_u                                         (dual pi_u)
         theta, a+, a- >= 0.
z_RMP is its value plus ObjCon. One iteration: solve the master, price every unit at the smoothed prices
lmbda~ = alpha lmbda_center + (1 - alpha) lmbda (Wentges; lmbda_center belongs to the best Lagrangian bound so far),
compute L(lmbda~) = lmbda~.d + ObjCon + sum_u n_u ObjBound_u(lmbda~), add the columns of negative reduced cost at the
master duals (rc = c_s - lmbda.a_s - pi_u below -rc_tol max(1, |pi_u|)). With no column added the pricing is repeated
at alpha_t = max(0, 1 - t (1 - alpha)), t = 1, 2, ... the number of the attempt (t = 1 is the first pricing), with the
same master duals; at alpha = 0 the pricing is exact at the master duals. The run stops when (z_RMP - LB_best) <=
tol |z_RMP| and the artificials are 0, or when the pricing at alpha = 0 is optimal for every unit (with pricing gap 0)
and adds no column (then LB_best = z_RMP), or at the time limit, or when LB_best reaches lb_target (pruning).

API (for branch-and-price). A module needs gurobipy only inside ColumnGeneration, so the options and the helpers load
without it.

  Options(tol=1e-4, smoothing=0.5, pricing_time_limit=600, pricing_gap=1e-4, pool=5, workers=1, threads=1,
          m_art=1e8, rc_tol=1e-6, master_ip_gap=1e-4, verbose=True, share_pricing=False, rc_scale="pi")     a dataclass;
                                  rc_scale "pi": a column is added when rc < -rc_tol max(1, |pi_u|) (the default);
                                  "cost": when rc < -rc_tol max(1, |c_s|). With pi_u near -M_art (a master with
                                  artificials at 0 but a degenerate dual vertex of size M_art), the "pi" threshold hides
                                  columns of rc = -3 and the run stops at a z_RMP above z_IP with LB_best set to it (seen on
                                  a tiny instance with one unit per vehicle), so branch-and-price uses "cost".
                                  box_delta (CLI --box): BoxStep, off if None. The costs of the artificials of row
                                  (j,k) are center + delta (a+) and delta - center (a-), so every master dual lies in
                                  [center - delta, center + delta]; the pricing is at the master duals (alpha = 0); a
                                  serious step (L > LB_best) moves the center; when no column is added and the artificials
                                  are above 0 the box binds: delta doubles and the center is the current duals; the first
                                  pricing is at the center (zero prices if none), its columns seed the master. State:
                                  cg.delta, stats serious, box_enlargements, box_delta, box_violation. With
                                  share_pricing: the units of one class (Unit.cls) with equal fixings are priced once per
                                  round (the unit of lowest index) and every unit of the group gets the solutions; the
                                  pricing problems then run with threads // (number of distinct problems) threads
  Unit(vehicles, fixings=None)    plain object: .vehicles (list of vehicle indices of one class of identical
                                  vehicles), .n (= len(vehicles), the right-hand side of the convexity row),
                                  .fixings (dict: position in the local vector of the unit's block -> 0 or 1),
                                  .columns (list of Column), .index (position in the list of units), .cls (index of its
                                  class of identical vehicles, set by make_units; None: priced alone)
  Column                          .vector (numpy array over the unit's block, creation order of Split.blocks[i]), .cost
                                  (original costs, no prices), .coverage (frozenset of (j, k)), .start_count (copies
                                  in the start schedule, used as the MIP start), .var (the Gurobi variable theta)
  make_units(split, classes, per_vehicle=False) -> list[Unit]    one unit per class (aggregated), or one per vehicle
  mispricing_alpha(alpha, t) -> float, reduced_cost(cost, coverage, lmbda, pi) -> float
  add_start_columns(cg, starts, time_limit=600.0)   starts: numpy array over the full model, nan where unset; for each
                                  vehicle the column of its block with the binaries fixed to the start (zero prices)
  assemble_full_vector(split, assignment) -> numpy array over the full model; assignment: dict vehicle -> Column
  verify_schedule(model, split, vector, time_limit, threads) -> float    fixes every non-continuous variable of the
                                  compact model to the vector, solves (MIPGap 0), restores the bounds, returns ObjVal
  write_schedule(path, split, vector)   .npz: per variable family F of the integer variables F_index (index in the full
                                  model), F_value, F_key (the integers of the names), and full_values
  ColumnGeneration(split, units, options)
    .units, .options, .split, .best_lb (-inf at first; +inf if a unit is infeasible), .z_rmp (nan before the first
    master solve), .center (dict or None), .infeasible (bool), .history (list of one dict per pricing round: it, try,
    t, z, lag, lb, gap, alpha, added, art, master_time, pricing_wall, pricing_sum, pricing_max, optimal, units),
    .improved (int), .stats (dict: iterations, rounds, columns_added, master_time, pricing_wall, pricing_sum, master_ip_time, seed_time)
    add_columns(unit, vectors, start=False) -> list[Column]     the new columns; a vector that violates the unit's
                                  fixings is skipped; a duplicate (same integer values) is not added (its cost is
                                  lowered if the new one is cheaper, and .improved counts these); start=True counts each vector in start_count
    column_from_binaries(unit, values) -> numpy vector         values: dict local position -> value of integer
                                  variables; solves the unit's vehicle problem at zero prices with them fixed (ValueError
                                  if infeasible)
    set_fixings(unit, fixings)    sets unit.fixings and the fixings of the pricing problem, deletes from the master and
                                  from unit.columns every column that violates them ({} lifts the fixings; the columns
                                  already deleted are not restored)
    set_center(lmbda)             the prices (dict (j, k) -> float) of the first center
    reset_bounds()                best_lb = -inf, infeasible = False (call it when the problem changed)
    solve_master() -> dict        solves the master LP: z (z_RMP), lam (dict), pi (list per unit), art, time
    run(time_limit, lb_target=None) -> dict    iterates to a stop rule, then solves the master once more if the last
                                  round added columns (so master_values is fresh); keys reason ("converged", "pruned", "time limit",
                                  "infeasible", "no column"), iterations, z_rmp, best_lb, artificial, time; a unit
                                  without a column gets the zero-price solution of its vehicle problem as first column
    master_values() -> dict       theta (list per unit of numpy arrays aligned with unit.columns), artificial, z; those
                                  of the last master solve; RuntimeError if columns changed since
    aggregated(unit) -> numpy vector    sum_s theta_us s / n_u (same checks), used for branching
    solve_master_ip(time_limit, start=None) -> dict    the master with theta integer in [0, n_u], artificials fixed to 0;
                                  start None: the start_count of the columns; else a list per unit of integer counts
                                  aligned with unit.columns. Keys: status, cost (incl. ObjCon, None without a solution),
                                  bound (the IP's own bound incl. ObjCon, information only: not valid for the original
                                  problem), time, theta (list per unit of int arrays), assignment (dict vehicle ->
                                  Column; the unit's chosen columns given to its vehicles in order)
    polish(column, unit) -> Column   the column with its continuous variables re-optimised for its integer values
    dispose()                     frees the Gurobi models and environments
A column is a local vector of the block of the unit's first vehicle; the blocks of a class are equal, so it is valid
for every vehicle of the unit. Units price on environments 0..workers-1 (unit index mod workers); one thread per
environment runs its units one after the other, so the models of an environment are never used concurrently.
"""
import argparse
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dw_core import VehicleProblem, split_by_vehicle, vehicle_classes             # noqa: E402

UNSET = 1e100              # a Start value at or beyond this is not set
ART_TOL = 1e-6             # artificials at or below this count as 0
VERIFY_TOL = 1e-6          # relative tolerance of the verification of the schedule


@dataclass
class Options:
    """The options of the engine (see the module docstring)."""
    tol: float = 1e-4
    smoothing: float = 0.5
    pricing_time_limit: float = 600.0
    pricing_gap: float = 1e-4
    pool: int = 5
    workers: int = 1
    threads: int = 1
    m_art: float = 1e8
    rc_tol: float = 1e-6
    master_ip_gap: float = 1e-4
    verbose: bool = True
    share_pricing: bool = False
    rc_scale: str = "pi"
    box_delta: float = None


class Column:
    """A schedule of a unit's vehicle: its local vector, cost, coverage and the master variable."""

    def __init__(self, vector, cost, coverage, key):
        self.vector, self.cost, self.coverage, self.key = vector, float(cost), frozenset(coverage), key
        self.start_count = 0
        self.var = None


class Unit:
    """Vehicles that share one pricing problem and one convexity row sum_s theta_us = n_u."""

    def __init__(self, vehicles, fixings=None):
        self.vehicles = list(vehicles)
        self.n = len(self.vehicles)
        self.fixings = dict(fixings or {})
        self.cls = None                    # index of the class of identical vehicles (set by make_units), None: unknown
        self.columns = []
        self.by_key = {}
        self.index = None


def make_units(split, classes, per_vehicle=False):
    """One unit per class of identical vehicles (aggregated), or, with per_vehicle, one unit per vehicle."""
    members = [[i] for i in range(split.F)] if per_vehicle else [list(c) for c in classes]
    units = [Unit(m) for m in members]
    class_of = {i: c for c, members_c in enumerate(classes) for i in members_c}
    for u, unit in enumerate(units):
        unit.index = u
        unit.cls = class_of.get(unit.vehicles[0])
    return units


def mispricing_alpha(alpha, t):
    """alpha_t = max(0, 1 - t (1 - alpha)) of the t-th attempt of a pricing (t = 1, 2, ...)."""
    return max(0.0, 1.0 - t * (1.0 - alpha))


def reduced_cost(cost, coverage, lmbda, pi):
    """c_s - lmbda.a_s - pi_u of a column with the given cost and coverage set."""
    return float(cost) - sum(lmbda[key] for key in coverage) - float(pi)


def _gp():
    import gurobipy as gp
    return gp


def _new_env():
    """A Gurobi environment without output."""
    gp = _gp()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return env


class ColumnGeneration:
    """The engine; see the module docstring for the API."""

    def __init__(self, split, units, options):
        gp = _gp()
        self.split, self.units, self.options = split, list(units), options
        for u, unit in enumerate(self.units):
            unit.index = u
        covered = sorted(i for unit in self.units for i in unit.vehicles)
        if covered != list(range(split.F)):
            raise ValueError("the units must hold every vehicle exactly once")
        self.W = max(1, int(options.workers))
        self.pricing_threads = max(1, int(options.threads) // self.W)
        self._envs, self.problems, self._pool = {}, {}, None
        self.best_lb, self.z_rmp, self.center, self.infeasible = -float("inf"), float("nan"), None, False
        self.history = []
        self.stats = {"iterations": 0, "rounds": 0, "columns_added": 0, "master_time": 0.0, "pricing_wall": 0.0,
                      "pricing_sum": 0.0, "master_ip_time": 0.0, "seed_time": 0.0, "serious": 0, "box_enlargements": 0,
                      "box_delta": options.box_delta, "box_violation": 0.0}
        self.delta = None if options.box_delta is None else float(options.box_delta)   # the half-width of the box
        self._box_applied, self._box_seeded = None, False
        self._t0 = time.perf_counter()
        self._changed = 0                  # counts the changes of the columns; compared with the cache of theta
        self._cache = None
        self.improved = 0                  # counts the columns whose cost was lowered by a duplicate (a cheaper continuous part)
        self._keys = list(split.d)
        self._master_env = _new_env()
        md = gp.Model("master", env=self._master_env)
        md.Params.OutputFlag = 0
        md.Params.Method = 0
        self.master = md
        self.ap, self.am, self.cover = [], [], []
        for key in self._keys:
            ap = md.addVar(obj=float(options.m_art), name=f"ap_{key[0]}_{key[1]}")
            am = md.addVar(obj=float(options.m_art), name=f"am_{key[0]}_{key[1]}")
            self.ap.append(ap)
            self.am.append(am)
            self.cover.append(md.addConstr(ap - am == float(split.d[key]), name=f"cov_{key[0]}_{key[1]}"))
        self.conv = [md.addLConstr(gp.LinExpr(), gp.GRB.EQUAL, float(unit.n), name=f"conv_{u}")
                     for u, unit in enumerate(self.units)]
        md.update()
        self._cover_index = {key: t for t, key in enumerate(self._keys)}

    # ------------------------------------------------------------------ pricing problems
    def _env_of(self, g):
        if g not in self._envs:
            self._envs[g] = _new_env()
        return self._envs[g]

    def _problem(self, unit):
        """The vehicle problem of the unit (the block of its first vehicle), on the environment unit.index mod W."""
        if unit.index not in self.problems:
            problem = VehicleProblem(self.split, unit.vehicles[0], self.pricing_threads,
                                     env=self._env_of(unit.index % self.W))
            problem.set_fixings(unit.fixings)
            self.problems[unit.index] = problem
        return self.problems[unit.index]

    def _violates(self, unit, vector):
        return any(abs(vector[pos] - value) > 0.5 for pos, value in unit.fixings.items())

    def _key(self, unit, vector):
        problem = self._problem(unit)
        return np.round(vector[problem.vtype != "C"]).astype(np.int32).tobytes()

    # ------------------------------------------------------------------ columns
    def add_columns(self, unit, vectors, start=False):
        """Add the schedules `vectors` (local vectors of the unit's block) as columns of the unit; returns the new ones."""
        gp = _gp()
        problem = self._problem(unit)
        new = []
        for vector in vectors:
            vector = np.asarray(vector, dtype=float)
            if self._violates(unit, vector):
                continue
            info = problem.column(vector)
            key = self._key(unit, vector)
            old = unit.by_key.get(key)
            if old is not None:
                if start:
                    old.start_count += 1
                if info["cost"] < old.cost - 1e-9:
                    old.cost, old.vector = info["cost"], vector
                    old.var.Obj = info["cost"]
                    self._changed += 1
                    self.improved += 1
                continue
            col = Column(vector, info["cost"], info["coverage"], key)
            rows = [self.cover[self._cover_index[k]] for k in col.coverage] + [self.conv[unit.index]]
            col.var = self.master.addVar(obj=col.cost, lb=0.0, column=gp.Column([1.0] * len(rows), rows),
                                         name=f"th_{unit.index}_{len(unit.columns)}")
            col.start_count = 1 if start else 0
            unit.columns.append(col)
            unit.by_key[key] = col
            new.append(col)
        if new:
            self._changed += 1
        self.stats["columns_added"] += len(new)
        return new

    def column_from_binaries(self, unit, values):
        """The vector of the unit's block with the integer variables fixed to `values` (dict local position -> value),
        at zero prices, the continuous variables at their cheapest values."""
        problem = self._problem(unit)
        problem.set_fixings({int(p): float(v) for p, v in values.items()})
        problem.set_prices({key: 0.0 for key in problem.link_local})
        res = problem.solve_mip(self.options.pricing_time_limit, 0.0)
        problem.set_fixings(unit.fixings)
        if not res["solutions"]:
            raise ValueError(f"vehicle {unit.vehicles[0]}: no schedule with the given integer values (status "
                             f"{res['status']})")
        return res["solutions"][0]

    def polish(self, column, unit):
        """A copy of `column` with the continuous variables re-optimised for its integer values (never dearer)."""
        problem = self._problem(unit)
        mask = problem.vtype != "C"
        values = {int(p): float(np.round(column.vector[p])) for p in np.where(mask)[0]}
        vector = self.column_from_binaries(unit, values)
        info = problem.column(vector)
        out = Column(vector, info["cost"], info["coverage"], column.key)
        out.start_count = column.start_count
        return out if out.cost <= column.cost else column

    def set_fixings(self, unit, fixings):
        """Fix local variables of the unit (dict position -> 0 or 1); see the module docstring."""
        unit.fixings = {int(p): float(v) for p, v in fixings.items()}
        self._problem(unit).set_fixings(unit.fixings)
        keep = []
        for col in unit.columns:
            if self._violates(unit, col.vector):
                self.master.remove(col.var)
            else:
                keep.append(col)
        if len(keep) != len(unit.columns):
            unit.columns = keep
            unit.by_key = {col.key: col for col in keep}
            self._changed += 1
        self.master.update()

    def set_center(self, lmbda):
        """The prices of the first center of the smoothing."""
        self.center = {key: float(lmbda[key]) for key in self._keys}

    def reset_bounds(self):
        """Forget the best bound (the problem changed)."""
        self.best_lb, self.infeasible = -float("inf"), False

    # ------------------------------------------------------------------ master
    def solve_master(self):
        """Solve the master LP; returns dict z (z_RMP, with ObjCon), lam, pi, art, time."""
        gp = _gp()
        md = self.master
        if self.delta is not None:
            self._apply_box()
        t = time.perf_counter()
        md.optimize()
        dt = time.perf_counter() - t
        if md.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"the master LP is not solved to optimality (status {md.Status})")
        self.stats["iterations"] += 1
        self.stats["master_time"] += dt
        z = float(md.ObjVal) + self.split.obj_const
        lam = dict(zip(self._keys, md.getAttr("Pi", self.cover)))
        if self.delta is not None:
            c = self._box_applied[0]
            self.stats["box_violation"] = max([self.stats["box_violation"]] + [
                max(lam[k] - (c[k] + self.delta), (c[k] - self.delta) - lam[k], 0.0) for k in self._keys])
        pi = list(md.getAttr("Pi", self.conv))
        art = float(sum(md.getAttr("X", self.ap)) + sum(md.getAttr("X", self.am)))
        theta = []
        for unit in self.units:
            theta.append(np.array(md.getAttr("X", [c.var for c in unit.columns]), dtype=float))
        self._cache = {"theta": theta, "artificial": art, "z": z, "stamp": self._changed}
        self.z_rmp = z
        return {"z": z, "lam": lam, "pi": pi, "art": art, "time": dt}

    def _apply_box(self):
        """Set the costs of the artificials of row (j,k) to center + delta (a+) and delta - center (a-): every master
        dual then lies in [center - delta, center + delta]. Done only when the center or delta changed."""
        if self.center is None:
            self.center = {key: 0.0 for key in self._keys}
        c = self.center
        if self._box_applied is not None and self._box_applied[0] is c and self._box_applied[1] == self.delta:
            return
        for t, key in enumerate(self._keys):
            self.ap[t].Obj = c[key] + self.delta
            self.am[t].Obj = self.delta - c[key]
        self.master.update()
        self._box_applied = (c, self.delta)

    def _box_seed(self):
        """Box mode: the first pricing is at the center itself; its columns seed the master."""
        if self.center is None:
            self.center = {key: 0.0 for key in self._keys}
        results, wall = self._price(self.units, self.center)
        bound = sum(self.center[key] * self.split.d[key] for key in self.split.d) + self.split.obj_const
        bound += sum(unit.n * results[unit.index]["ObjBound"] for unit in self.units)
        if bound > self.best_lb:
            self.best_lb = bound
            self.stats["serious"] += 1
        if any(res["ObjBound"] == float("inf") for res in results.values()):
            self.infeasible, self.best_lb = True, float("inf")
        for unit in self.units:
            self.add_columns(unit, results[unit.index]["solutions"])
        self.stats["pricing_wall"] += wall
        self.stats["pricing_sum"] += sum(res["runtime"] for res in {id(r): r for r in results.values()}.values())
        self._box_seeded = True

    def _fresh(self):
        if self._cache is None or self._cache["stamp"] != self._changed:
            raise RuntimeError("the columns changed since the last master solve: call solve_master first")
        return self._cache

    def master_values(self):
        """theta per unit (arrays aligned with unit.columns), the artificial sum and z of the last master solve."""
        cache = self._fresh()
        return {"theta": cache["theta"], "artificial": cache["artificial"], "z": cache["z"]}

    def aggregated(self, unit):
        """sum_s theta_us s / n_u of the last master solve."""
        theta = self._fresh()["theta"][unit.index]
        total = np.zeros(len(self._problem(unit).c))
        for weight, col in zip(theta, unit.columns):
            total += weight * col.vector
        return total / unit.n

    # ------------------------------------------------------------------ pricing
    def _price(self, units, lmbda):
        """Price the units at lmbda in parallel; returns (dict unit index -> result, wall time). With share_pricing,
        the units of one class with equal fixings are priced once (the lowest index) and share the result."""
        rep_of = {}
        if self.options.share_pricing:
            first = {}
            for unit in units:
                key = None if unit.cls is None else (unit.cls, tuple(sorted(unit.fixings.items())))
                rep_of[unit.index] = unit if key is None else first.setdefault(key, unit)
        else:
            rep_of = {unit.index: unit for unit in units}
        reps = [unit for unit in units if rep_of[unit.index] is unit]
        groups = defaultdict(list)
        for unit in reps:
            self._problem(unit)
            groups[unit.index % self.W].append(unit)
        opts = self.options
        per_thread = max(1, int(opts.threads) // len(groups)) if opts.share_pricing else None

        def work(group):
            out = []
            for unit in group:
                problem = self.problems[unit.index]
                problem.set_prices(lmbda)
                if per_thread is not None:                  # few distinct problems: give each the idle threads
                    problem._model(True)[0].Params.Threads = per_thread
                out.append((unit.index, problem.solve_mip(opts.pricing_time_limit, opts.pricing_gap, opts.pool)))
            return out
        t = time.perf_counter()
        if self.W == 1 or len(groups) == 1:
            parts = [work(g) for g in groups.values()]
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.W)
            parts = list(self._pool.map(work, list(groups.values())))
        wall = time.perf_counter() - t
        done = {u: res for part in parts for u, res in part}
        return {unit.index: done[rep_of[unit.index].index] for unit in units}, wall

    def _seed(self):
        """A first column, the zero-price solution of its vehicle problem, for each unit without a column."""
        empty = [unit for unit in self.units if not unit.columns]
        if not empty:
            return True
        t = time.perf_counter()
        results, _ = self._price(empty, {key: 0.0 for key in self._keys})
        ok = True
        for unit in empty:
            res = results[unit.index]
            if res["solutions"]:
                self.add_columns(unit, res["solutions"][:1])
            else:
                ok = False
        self.stats["seed_time"] += time.perf_counter() - t
        return ok

    def _gap(self, z):
        return (z - self.best_lb) / max(abs(z), 1e-12)

    def run(self, time_limit, lb_target=None):
        """Iterate to a stop rule (see the module docstring); returns dict reason, iterations, z_rmp, best_lb, ..."""
        opts, split = self.options, self.split
        t_start = time.perf_counter()
        d = split.d
        reason = None
        if not self._seed():
            self.infeasible, self.best_lb = True, float("inf")
            return self._summary("infeasible", t_start)
        if self.delta is not None and not self._box_seeded:
            self._box_seed()
            if self.infeasible:
                return self._summary("infeasible", t_start)
        while reason is None:
            if time.perf_counter() - t_start > time_limit:
                reason = "time limit"
                break
            m = self.solve_master()
            lam, pi, z, art = m["lam"], m["pi"], m["z"], m["art"]
            if art <= ART_TOL and self._gap(z) <= opts.tol:
                reason = "converged"
                break
            if lb_target is not None and self.best_lb >= lb_target:
                reason = "pruned"
                break
            attempt, master_time = 0, m["time"]
            while True:
                attempt += 1
                alpha = mispricing_alpha(opts.smoothing, attempt) if opts.smoothing > 0 else 0.0
                if self.center is None or self.delta is not None:
                    alpha = 0.0
                lam_t = lam if alpha == 0.0 else {key: alpha * self.center[key] + (1.0 - alpha) * lam[key]
                                                  for key in lam}
                results, wall = self._price(self.units, lam_t)
                runtimes = [res["runtime"] for res in {id(res): res for res in results.values()}.values()]
                bound = sum(lam_t[key] * d[key] for key in d) + split.obj_const
                bound += sum(unit.n * results[unit.index]["ObjBound"] for unit in self.units)
                if bound > self.best_lb:
                    self.best_lb, self.center = bound, dict(lam_t)
                    if self.delta is not None:
                        self.stats["serious"] += 1                    # a serious step: the center moves
                if any(res["ObjBound"] == float("inf") for res in results.values()):
                    self.infeasible, self.best_lb = True, float("inf")
                added = 0
                for unit in self.units:
                    problem = self._problem(unit)
                    good = []
                    for vec in results[unit.index]["solutions"]:
                        info = problem.column(vec)
                        rc = reduced_cost(info["cost"], info["coverage"], lam, pi[unit.index])
                        scale = max(1.0, abs(pi[unit.index])) if opts.rc_scale == "pi" else max(1.0, abs(info["cost"]))
                        if rc < -opts.rc_tol * scale:
                            good.append(vec)
                    self.improved = 0
                    added += (len(self.add_columns(unit, good)) + self.improved) if good else 0
                all_optimal = all(res["optimal"] for res in results.values())
                row = {"it": self.stats["iterations"], "try": attempt, "t": time.perf_counter() - self._t0, "z": z,
                       "lag": bound, "lb": self.best_lb, "gap": self._gap(z), "alpha": alpha, "added": added,
                       "art": art, "master_time": master_time, "pricing_wall": wall, "pricing_sum": sum(runtimes),
                       "pricing_max": max(runtimes), "optimal": sum(res["optimal"] for res in results.values()),
                       "units": len(self.units), "delta": self.delta, "serious": self.stats["serious"]}
                master_time = 0.0
                self.history.append(row)
                self.stats["rounds"] += 1
                self.stats["pricing_wall"] += wall
                self.stats["pricing_sum"] += row["pricing_sum"]
                if opts.verbose:
                    print(self._line(row), flush=True)
                if self.infeasible:
                    reason = "infeasible"
                    break
                if art <= ART_TOL and self._gap(z) <= opts.tol:
                    reason = "converged"
                    break
                if lb_target is not None and self.best_lb >= lb_target:
                    reason = "pruned"
                    break
                if added:
                    break
                if self.delta is not None and art > ART_TOL:           # the box binds: enlarge it, recentre at lmbda
                    if self.delta > opts.m_art:
                        reason = "no column"
                        break
                    self.delta *= 2.0
                    self.center = dict(lam)
                    self.stats["box_enlargements"] += 1
                    self.stats["box_delta"] = self.delta
                    break
                if alpha == 0.0:
                    if all_optimal and opts.pricing_gap <= 1e-9 and art <= ART_TOL:
                        self.best_lb = max(self.best_lb, z)
                        reason = "converged"
                    else:
                        reason = "no column"
                    break
                if time.perf_counter() - t_start > time_limit:
                    reason = "time limit"
                    break
        if not self.infeasible and (self._cache is None or self._cache["stamp"] != self._changed):
            self.solve_master()                       # the columns of the last round: master_values must be fresh
        return self._summary(reason, t_start)

    def _summary(self, reason, t_start):
        return {"reason": reason, "iterations": self.stats["iterations"], "z_rmp": self.z_rmp, "best_lb": self.best_lb,
                "artificial": None if self._cache is None else self._cache["artificial"],
                "time": time.perf_counter() - t_start}

    @staticmethod
    def _line(r):
        return (f"it {r['it']:4d}.{r['try']} t {r['t']:8.1f}s z_RMP {r['z']:.8g} L {r['lag']:.8g} LB {r['lb']:.8g} "
                f"gap {r['gap']:.3e} alpha {r['alpha']:.2f} +cols {r['added']} art {r['art']:.3g} "
                f"master {r['master_time']:.2f}s pricing {r['pricing_wall']:.2f}s (sum {r['pricing_sum']:.1f}s, max "
                f"{r['pricing_max']:.1f}s) optimal {r['optimal']}/{r['units']}"
                + ("" if r.get("delta") is None else f" box {r['delta']:.4g} serious {r['serious']}"))

    # ------------------------------------------------------------------ master IP
    def solve_master_ip(self, time_limit, start=None):
        """The master with integer theta and the artificials fixed to 0; see the module docstring."""
        gp = _gp()
        self.master.update()
        ip = self.master.copy()
        ip.Params.OutputFlag = 0
        ip.Params.TimeLimit = float(time_limit)
        ip.Params.MIPGap = float(self.options.master_ip_gap)
        ip.Params.Threads = int(self.options.threads)
        ivars = ip.getVars()
        for var in self.ap + self.am:
            ivars[var.index].UB = 0.0
        pairs = []
        for u, unit in enumerate(self.units):
            counts = ([c.start_count for c in unit.columns] if start is None else list(start[u]))
            for col, count in zip(unit.columns, counts):
                var = ivars[col.var.index]
                var.VType = gp.GRB.INTEGER
                var.UB = float(unit.n)
                var.Start = float(count)
                pairs.append((u, col, var))
        ip.update()
        t = time.perf_counter()
        ip.optimize()
        dt = time.perf_counter() - t
        self.stats["master_ip_time"] += dt
        out = {"status": int(ip.Status), "cost": None, "bound": None, "time": dt, "theta": None, "assignment": None}
        if ip.SolCount:
            out["cost"] = float(ip.ObjVal) + self.split.obj_const
            out["bound"] = float(ip.ObjBound) + self.split.obj_const
            theta = [np.zeros(len(unit.columns), dtype=int) for unit in self.units]
            position = {id(col): p for unit in self.units for p, col in enumerate(unit.columns)}
            assignment = {}
            for u, col, var in pairs:
                theta[u][position[id(col)]] = int(round(var.X))
            for u, unit in enumerate(self.units):
                chosen = [col for col, count in zip(unit.columns, theta[u]) for _ in range(int(count))]
                if len(chosen) != unit.n:
                    raise RuntimeError(f"unit {u}: the master IP gives {len(chosen)} columns for {unit.n} vehicles")
                assignment.update(dict(zip(unit.vehicles, chosen)))
            out["theta"], out["assignment"] = theta, assignment
        ip.dispose()
        return out

    def dispose(self):
        """Free the Gurobi models and environments."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        for problem in self.problems.values():
            problem.dispose()
        self.problems = {}
        self.master.dispose()
        for env in list(self._envs.values()) + [self._master_env]:
            env.dispose()
        self._envs = {}


# ---------------------------------------------------------------------------------------------- start and schedules
def add_start_columns(cg, starts, time_limit=600.0):
    """The columns of a start: for each vehicle, the column of its block with the integer variables fixed to the start
    `starts` (full-model array, nan where unset) at zero prices. Each is counted in start_count."""
    split = cg.split
    saved = cg.options.pricing_time_limit
    cg.options.pricing_time_limit = time_limit
    try:
        for unit in cg.units:
            problem = cg._problem(unit)
            mask = problem.vtype != "C"
            vectors = []
            for i in unit.vehicles:
                values = starts[split.blocks[i].var_idx]
                fixed = {int(p): float(np.round(values[p])) for p in np.where(mask & np.isfinite(values))[0]}
                vectors.append(cg.column_from_binaries(unit, fixed))
            cg.add_columns(unit, vectors, start=True)
    finally:
        cg.options.pricing_time_limit = saved


def solve_start_master(cg):
    """Solve the master once with the artificials at their cost M_art (the box off), to check that the start columns cover
    the demand; the box (cg.delta) is restored. Returns the dict of ColumnGeneration.solve_master."""
    saved, cg.delta = cg.delta, None
    try:
        return cg.solve_master()
    finally:
        cg.delta = saved


def assemble_full_vector(split, assignment):
    """The vector over the full model of the schedule: vehicle i takes the vector of assignment[i]."""
    full = np.full(len(split.names), np.nan)
    for i, col in assignment.items():
        full[split.blocks[i].var_idx] = col.vector
    if np.isnan(full).any():
        raise ValueError("the assignment does not cover every variable of the model")
    return full


def verify_schedule(model, split, vector, time_limit, threads):
    """Fix every non-continuous variable of the compact model to its value in `vector`, solve with MIPGap 0, restore
    the bounds and return the objective (ObjVal, with ObjCon). Raises RuntimeError if it is not solved to optimality."""
    idx = np.where(split.vtype != "C")[0]
    variables = model.getVars()
    chosen = [variables[v] for v in idx]
    values = [float(np.round(vector[v])) for v in idx]
    model.setAttr("LB", chosen, values)
    model.setAttr("UB", chosen, values)
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = float(time_limit)
    model.Params.Threads = int(threads)
    model.Params.MIPGap = 0.0
    try:
        model.optimize()
        if model.Status != 2 or model.SolCount == 0:
            raise RuntimeError(f"the compact model with the schedule fixed is not solved to optimality "
                               f"(status {model.Status})")
        return float(model.ObjVal)
    finally:
        model.setAttr("LB", chosen, [float(split.lb[v]) for v in idx])
        model.setAttr("UB", chosen, [float(split.ub[v]) for v in idx])
        model.update()


def write_schedule(path, split, vector):
    """Write the integer variables of the schedule as .npz; see the module docstring."""
    arrays = {"full_values": np.asarray(vector, dtype=float)}
    families = defaultdict(list)
    for v in np.where(split.vtype != "C")[0]:
        families[split.names[v].split("[")[0]].append(int(v))
    for family, indices in families.items():
        indices = np.array(indices, dtype=np.int64)
        arrays[f"{family}_index"] = indices
        arrays[f"{family}_value"] = np.round(vector[indices]).astype(np.int64)
        keys = [[int(t) for t in re.findall(r"\d+", split.names[v])] for v in indices]
        if len({len(k) for k in keys}) == 1:
            arrays[f"{family}_key"] = np.array(keys, dtype=np.int64)
    np.savez(path, **arrays)


# ---------------------------------------------------------------------------------------------- the script
def build_parser():
    """The parser of the script (no Gurobi needed)."""
    parser = argparse.ArgumentParser(description="Column generation and price-and-branch by vehicle.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--start", metavar="RESULT.h5", default=None, help="result file of a schedule: the first columns")
    parser.add_argument("--time-limit", type=float, default=3600.0, metavar="S", help="time limit of the column generation")
    parser.add_argument("--pricing-time-limit", type=float, default=600.0, metavar="S",
                        help="Gurobi time limit of each pricing problem")
    parser.add_argument("--pricing-gap", type=float, default=1e-4, metavar="G", help="relative MIP gap of each pricing problem")
    parser.add_argument("--pool", type=int, default=5, metavar="N", help="extra solutions of the pool of each pricing problem")
    parser.add_argument("--smoothing", type=float, default=0.5, metavar="A", help="Wentges smoothing alpha (0: off)")
    parser.add_argument("--center-from-lp", action="store_true",
                        help="solve the compact LP and take its duals of the coverage rows as the first center")
    parser.add_argument("--workers", type=int, default=None, metavar="W",
                        help="pricing problems solved at once (default: min(threads, units)); each gets threads // W threads")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--tol", type=float, default=1e-4, help="relative gap (z_RMP - LB_best) / |z_RMP| to stop")
    parser.add_argument("--m-art", type=float, default=1e8, metavar="M", help="cost of an artificial of a coverage row")
    parser.add_argument("--box", type=float, default=None, metavar="DELTA",
                        help="dual stabilization by a box of half-width DELTA (EUR per coverage row) around the center "
                             "(BoxStep); off by default")
    parser.add_argument("--per-vehicle", action="store_true", help="one unit per vehicle instead of one per class")
    parser.add_argument("--master-ip-time-limit", type=float, default=600.0, metavar="S",
                        help="time limit of the master IP (0: no master IP)")
    parser.add_argument("--master-ip-gap", type=float, default=1e-4, metavar="G", help="relative MIP gap of the master IP")
    parser.add_argument("--best-cost", type=float, default=None, metavar="EUR", help="cost of the best known schedule")
    parser.add_argument("--expected-cost", type=float, default=None, metavar="EUR",
                        help="true cost of the --start schedule (default: the attribute objective of the result file)")
    parser.add_argument("--lp-time-limit", type=float, default=3600.0, metavar="S",
                        help="time limit of the LP of the whole model (--center-from-lp)")
    parser.add_argument("--symmetry-breaking", action="store_true", help="refused: its rows link the vehicles of a class")
    parser.add_argument("--relaxation-rows", action="store_true", help="run option relaxation_rows = true")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES", help="run option relaxation_row_set")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None, help="run option v3_offmission")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="run option v3_form")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None, help="run option mean_dynamics")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="Gurobi parameter NAME to VALUE for the model; repeatable")
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_colgen.md beside the input)")
    parser.add_argument("--schedule-out", metavar="FILE.npz", default=None,
                        help="write the integer variables of the master IP schedule")
    return parser


def members_text(members):
    """The members of a unit as a short text: the first six, then the count."""
    shown = ",".join(str(i) for i in members[:6])
    return shown + (f",... ({len(members)})" if len(members) > 6 else "")


def report_lines(args, options, units, history, stats, result):
    """The report as Markdown lines. result: dict with z_rmp, best_lb, reason, best_cost, start_cost, ip (dict or None),
    polished (cost or None), verified (cost or None)."""
    z, lb = result["z_rmp"], result["best_lb"]
    out = ["# Column generation", "",
           f"- input: `{args.input}`; start: `{args.start}`; stop reason: {result['reason']}",
           f"- options: tol {options.tol:g}, smoothing {options.smoothing:g}, center from LP {args.center_from_lp}, "
           f"pricing time limit {options.pricing_time_limit:g} s, pricing gap {options.pricing_gap:g}, pool {options.pool}, "
           f"workers {options.workers}, threads {options.threads}, M_art {options.m_art:g}, time limit {args.time_limit:g} s, "
           f"master IP time limit {args.master_ip_time_limit:g} s, master IP gap {options.master_ip_gap:g}",
           f"- box (BoxStep) delta {options.box_delta}",
           f"- run options: relaxation_rows {args.relaxation_rows}, relaxation_set {args.relaxation_set}, "
           f"v3_offmission {args.v3_offmission}, v3_form {args.v3_form}, mean_dynamics {args.mean_dynamics}, "
           f"gurobi_param {args.gurobi_param}",
           f"- units: {len(units)} ({'one per vehicle' if args.per_vehicle else 'one per class of identical vehicles'}); "
           f"vehicles per unit: " + "; ".join(f"[{members_text(u.vehicles)}]" for u in units[:20])
           + (" ..." if len(units) > 20 else ""), "",
           "| it.try | t (s) | z_RMP | L(lambda~) | LB_best | gap | alpha | +cols | art | master (s) | pricing wall (s) | "
           "pricing sum (s) | pricing max (s) | optimal |", "|" + "---|" * 14]
    for r in history:
        out.append(f"| {r['it']}.{r['try']} | {r['t']:.1f} | {r['z']:.10g} | {r['lag']:.10g} | {r['lb']:.10g} | "
                   f"{r['gap']:.3e} | {r['alpha']:.2f} | {r['added']} | {r['art']:.3g} | {r['master_time']:.2f} | "
                   f"{r['pricing_wall']:.2f} | {r['pricing_sum']:.1f} | {r['pricing_max']:.1f} | "
                   f"{r['optimal']}/{r['units']} |")
    out += ["", f"- iterations (master solves) {stats['iterations']}, pricing rounds {stats['rounds']}, columns added "
            f"{stats['columns_added']}; master LP time {stats['master_time']:.1f} s; pricing time {stats['pricing_wall']:.1f} s "
            f"(wall), {stats['pricing_sum']:.1f} s (sum of the runtimes); master IP time {stats['master_ip_time']:.1f} s",
            f"- z_RMP: {z:.10g}; LB_best: {lb:.10g}; (z_RMP - LB_best) / z_RMP: {(z - lb) / max(abs(z), 1e-12):.3e}"]
    if options.box_delta is not None:
        out.append(f"- box: initial delta {options.box_delta:g}, final {stats.get('box_delta')}, serious steps "
                   f"{stats.get('serious')}, enlargements {stats.get('box_enlargements')}, largest violation of the box "
                   f"{stats.get('box_violation')}")
    if result.get("start_cost") is not None:
        out.append(f"- cost of the start columns (sum of the columns' costs + ObjCon): {result['start_cost']:.10g}")
    if result.get("best_cost") is not None:
        out.append(f"- best cost given: {result['best_cost']:.10g}; (best cost - LB_best) / best cost: "
                   f"{(result['best_cost'] - lb) / result['best_cost']:.4%}")
    ip = result.get("ip")
    if ip is not None:
        if ip["cost"] is None:
            out.append(f"- master IP: no solution (status {ip['status']}), {ip['time']:.1f} s")
        else:
            out.append(f"- master IP: cost {ip['cost']:.10g} (status {ip['status']}, {ip['time']:.1f} s); its own bound "
                       f"{ip['bound']:.10g} (information only: not a bound for the original problem)")
            if result.get("polished") is not None:
                out.append(f"- the schedule's columns with their continuous variables re-optimised: cost "
                           f"{result['polished']:.10g}")
            if result.get("verified") is not None:
                v = result["verified"]
                out.append(f"- verified cost (compact model with every integer variable fixed): {v:.10g}; final gap "
                           f"(cost - LB_best) / cost: {(v - lb) / v:.4%}")
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.symmetry_breaking:
        parser.error("--symmetry-breaking is refused: its rows link the vehicles of a class")
    from fleet_management.config import read_input
    from gap_split import build_model, solve_lp
    from lagrange_bound import model_data

    data, threads = model_data(args, read_input)
    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_colgen.md")
    print(f"input={input_path} threads={threads}", flush=True)
    cfg, ctx = build_model(data)
    split = split_by_vehicle(ctx.model, cfg.F)
    classes = vehicle_classes(split, cfg.symmetry_classes)
    units = make_units(split, classes, per_vehicle=args.per_vehicle)
    workers = args.workers or min(threads, len(units))
    options = Options(tol=args.tol, smoothing=args.smoothing, pricing_time_limit=args.pricing_time_limit,
                      pricing_gap=args.pricing_gap, pool=args.pool, workers=workers, threads=threads, m_art=args.m_art,
                      master_ip_gap=args.master_ip_gap, box_delta=args.box)
    print(f"split: {cfg.F} vehicles, {len(units)} units, {len(split.link_rows)} coverage rows; workers {workers}, "
          f"{max(1, threads // workers)} thread(s) each", flush=True)

    lmbda_center, start_cost, starts = None, None, None
    if args.start:
        from fleet_management.degradation_model import base
        from solve_case import load_source, prepare_start
        source, _, _ = prepare_start(load_source(args.start), cfg.H1, cfg.H2)
        report = base.apply_binary_warm_start(ctx, source, "start")
        if not report["applied"]:
            raise SystemExit("the start schedule gives no value to any variable (no x in it?)")
        ctx.model.update()
        starts = np.array(ctx.model.getAttr("Start", ctx.model.getVars()), dtype=float)
        starts[np.abs(starts) >= UNSET] = np.nan
    if args.center_from_lp:
        print("---- LP of the compact model (first center) ----", flush=True)
        relaxed = solve_lp(ctx.model, args.lp_time_limit, threads)
        lmbda_center = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
        relaxed.dispose()

    cg = ColumnGeneration(split, units, options)
    try:
        if lmbda_center is not None:
            cg.set_center(lmbda_center)
        if starts is not None:
            print("---- start columns ----", flush=True)
            add_start_columns(cg, starts, args.pricing_time_limit)
            start_cost = sum(col.cost * col.start_count for unit in units for col in unit.columns) + split.obj_const
            expected = args.expected_cost
            if expected is None:
                import h5py
                with h5py.File(args.start, "r") as f:
                    expected = float(f.attrs["objective"]) if "objective" in f.attrs else None
            print(f"cost of the start columns {start_cost:.10g}; expected cost {expected}", flush=True)
            if expected is not None and abs(start_cost - expected) > VERIFY_TOL * max(abs(expected), 1.0):
                print("WARNING: the start columns cost differs from the expected cost by more than a relative 1e-6 "
                      "(a run with a tie-break holds a perturbed objective: give --expected-cost)", flush=True)
            first = solve_start_master(cg)              # with the box, the artificials are cheap: check without it
            print(f"master with the start columns: z_RMP {first['z']:.10g}, artificials {first['art']:.3g}", flush=True)
            if first["art"] > ART_TOL * max(1.0, sum(split.d.values())):
                raise SystemExit(f"ERROR: the start columns leave artificials of {first['art']:.3g} in the master: the "
                                 f"start does not cover the demand")
        print("---- column generation ----", flush=True)
        run = cg.run(args.time_limit)
        print(f"stop: {run['reason']}; z_RMP {run['z_rmp']:.10g}, LB_best {run['best_lb']:.10g}", flush=True)
        result = {"z_rmp": cg.z_rmp, "best_lb": cg.best_lb, "reason": run["reason"], "best_cost": args.best_cost,
                  "start_cost": start_cost, "ip": None, "polished": None, "verified": None}
        if args.master_ip_time_limit > 0:
            print("---- master IP ----", flush=True)
            ip = cg.solve_master_ip(args.master_ip_time_limit)
            result["ip"] = ip
            if ip["cost"] is not None:
                print(f"master IP: cost {ip['cost']:.10g} status {ip['status']} {ip['time']:.1f} s", flush=True)
                unit_of = {i: unit for unit in units for i in unit.vehicles}
                cache, assignment = {}, {}
                for i, col in ip["assignment"].items():
                    if id(col) not in cache:
                        cache[id(col)] = cg.polish(col, unit_of[i])
                    assignment[i] = cache[id(col)]
                full = assemble_full_vector(split, assignment)
                result["polished"] = float(sum(col.cost for col in assignment.values()) + split.obj_const)
                result["verified"] = verify_schedule(ctx.model, split, full, args.time_limit, threads)
                print(f"polished cost {result['polished']:.10g}; verified cost {result['verified']:.10g}", flush=True)
                if abs(result["verified"] - result["polished"]) > VERIFY_TOL * max(abs(result["verified"]), 1.0):
                    raise SystemExit(f"ERROR: the verified cost {result['verified']:.10g} differs from the cost of the "
                                     f"columns {result['polished']:.10g} by more than a relative {VERIFY_TOL:g}")
                if result["polished"] > ip["cost"] + VERIFY_TOL * max(abs(ip["cost"]), 1.0):
                    raise SystemExit(f"ERROR: the polished cost {result['polished']:.10g} exceeds the master IP cost "
                                     f"{ip['cost']:.10g}")
                if args.schedule_out:
                    write_schedule(args.schedule_out, split, full)
                    print(f"schedule file: {args.schedule_out}", flush=True)
        lines = report_lines(args, options, units, cg.history, cg.stats, result)
        print("\n".join(lines))
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"report file  : {out_path}")
    finally:
        cg.dispose()
        ctx.model.dispose()


if __name__ == "__main__":
    main()
