"""Branch-and-price (a prototype) on the column-generation engine colgen.py: the fleet model by vehicle.

Usage: python branch_price.py INPUT [--relaxation-rows] [--relaxation-set v1,v2,v3] [--v3-offmission {daily,max}]
       [--v3-form {plus,drop}] [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE] [--start RESULT.h5]
       [--time-limit S] [--node-time-limit S] [--root-time-limit S] [--pricing-time-limit S] [--pricing-gap G]
       [--pool N] [--smoothing A] [--center-from-lp] [--box DELTA] [--workers W] [--threads N] [--tol T] [--m-art M]
       [--share-pricing | --no-share-pricing] [--heuristic-every N] [--heuristic-time-limit S] [--gap G]
       [--prune-tol T] [--best-cost EUR] [--expected-cost EUR] [--lp-time-limit S] [--out REPORT.md]
       [--schedule-out FILE.npz]

Notation of results/notes/gap_blending_2026-12-22.tex and colgen.py: the blocks X_i of the vehicles, the coverage rows as
the only linking rows, the master problem (6) over the schedules of each vehicle, the Lagrangian bound L(lmbda).

One unit per vehicle (colgen.make_units with per_vehicle), so that branching on the integer variables of one vehicle is
complete: if every integer variable of the aggregated vector sum_s theta_s s of a vehicle is 0 or 1, every column of that
vehicle with theta > 0 has the same integer values, and when this holds for every vehicle the master solution is a
schedule (its continuous variables are re-optimised by ColumnGeneration.polish and the schedule is verified in the
compact model). Units of one class of identical vehicles with equal fixings have one pricing problem: it is priced once
per round and its columns go to every unit of the group (--share-pricing, on by default).

  Node           the fixings of every vehicle (dict vehicle -> {position in the vehicle's local vector: 0 or 1}), the
                 bound (valid for the node: the larger of the parent's bound and the best Lagrangian bound of the node),
                 the depth, how it was created. A node is solved by ColumnGeneration.run(node_time_limit,
                 lb_target = cutoff), cutoff = incumbent - prune_tol |incumbent|. It is closed when its bound reaches the
                 cutoff, when it is infeasible (a vehicle has no schedule with its fixings, or the artificials of the
                 coverage rows stay above 0 after an exact pricing), or when its master solution is a schedule.
  Column pool    every column ever generated, per class (vectors and costs). When a node is activated, the fixings of
                 each vehicle are set (ColumnGeneration.set_fixings deletes the violating columns) and every column of
                 the pool of its class that satisfies them and is not in the master is added back. A vehicle whose
                 fixings do not change gets only the columns that the pool received since its last synchronisation.
  Branching      the fractional integer variables (distance to the nearest integer above 1e-6) of the aggregated vectors,
                 by family of the variable name: first the depot variables x[i,0,k], then the replacements r[...], the
                 repairs m[...], the missions x[i,j,k] with j >= 1, then any other binary; in the first non-empty
                 family the most fractional one (value closest to 1/2), ties by the earliest day (the last integer of the
                 name), then the lowest vehicle. Two children: the variable of that vehicle fixed to 0 and to 1.
  Node selection best bound first, with dives: the child on the side of the rounding (value >= 1/2: the up child) is
                 processed at once, until a node is closed; then the open node of lowest bound is taken.
  Incumbent      the start schedule (its columns), integral nodes, and the master IP over the current columns at the root
                 and every heuristic_every nodes. Each new incumbent is polished, assembled and verified in the compact
                 model (verify_schedule); its verified cost must equal the cost of its columns within a relative 1e-6.
  Global bound   the minimum of the incumbent, the bounds of the open nodes, of the node being solved, and of the nodes
                 that were closed as integral with a bound below their cost (they hold the tolerance of the
                 column generation) or left unresolved after their retries. gap = (incumbent - bound) / incumbent.
                 The run stops at the time limit, at gap <= --gap, or when no node is open.

API (the tests use it; the module needs gurobipy only inside colgen's ColumnGeneration, so the options, the parser and
choose_branching load without it)

  BPOptions(...)                          a dataclass, the options of the search
  Node(id, depth, fixings, bound, via, time_limit)
  choose_branching(candidates) -> tuple   candidates: list of (vehicle, position, name, value); the one to branch on
  branching_key(vehicle, position, name, value) -> tuple      the sort key of that rule
  BranchAndPrice(model, split, units, cg, options)
    .set_start(starts)          starts: numpy array over the full model, nan where unset; adds the start columns, solves
                                the master and takes the start schedule as incumbent
    .run() -> dict              the search; keys reason ("gap", "no open node", "time limit"), incumbent (verified cost or
                                None), bound (global), gap, nodes, time
    .activate(node)             sets the fixings of the node and fills the master from the column pool
    .pool_size(unit)            number of columns of the pool of the class of the unit
    .rows                       one dict per processed node (the log)
    .incumbent_vector, .incumbent_cost, .incumbent_log, .totals()
  report_lines(args, options, bp, result) -> list of Markdown lines
"""
import argparse
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colgen                                                                       # noqa: E402
from colgen import (ART_TOL, UNSET, VERIFY_TOL, add_start_columns, assemble_full_vector,        # noqa: E402
                    make_units, verify_schedule, write_schedule)

FRAC_TOL = 1e-6             # a value farther than this from the nearest integer is fractional
NAME_INT = re.compile(r"\d+")


@dataclass
class BPOptions:
    """The options of the search (see the module docstring)."""
    time_limit: float = 3600.0
    node_time_limit: float = 600.0
    root_time_limit: float = None          # None: node_time_limit
    gap: float = 1e-4
    prune_tol: float = 1e-6
    heuristic_every: int = 20
    heuristic_time_limit: float = 120.0
    verify_time_limit: float = 600.0
    threads: int = 1
    progress_every: float = 60.0
    max_retries: int = 2
    verbose: bool = True


@dataclass
class Node:
    """A node of the search tree: the fixings of every vehicle and a valid lower bound."""
    id: int
    depth: int
    fixings: dict                           # vehicle -> {position: 0.0 or 1.0}
    bound: float = -float("inf")
    via: str = "root"
    time_limit: float = 600.0
    retries: int = 0


# ---------------------------------------------------------------------------------------------- the branching rule
def branching_key(vehicle, position, name, value):
    """Sort key of a fractional variable: family (depot x[i,0,k], r, m, missions x[i,j,k] with j >= 1, other), then
    |value - 1/2| (rounded to 1e-9), the day (the last integer of the name), the vehicle and the position."""
    family = name.split("[")[0]
    ints = [int(t) for t in NAME_INT.findall(name)]
    if family == "x" and len(ints) >= 3:
        rank = 0 if ints[1] == 0 else 3
    else:
        rank = {"r": 1, "m": 2}.get(family, 4)
    return (rank, round(abs(float(value) - 0.5), 9), ints[-1] if ints else 0, int(vehicle), int(position))


def choose_branching(candidates):
    """The variable to branch on among candidates = [(vehicle, position, name, value), ...] (the rule of the docstring)."""
    return min(candidates, key=lambda c: branching_key(*c))


def _gp():
    import gurobipy as gp
    return gp


# ---------------------------------------------------------------------------------------------- the search
class _Pool:
    """The columns ever generated for one class: vectors, costs and keys (append only), and the index of a key."""

    def __init__(self):
        self.vectors, self.costs, self.keys, self.index = [], [], [], {}


class BranchAndPrice:
    """Branch-and-price on a ColumnGeneration with one unit per vehicle; see the module docstring."""

    def __init__(self, model, split, units, cg, options):
        if any(unit.n != 1 for unit in units):
            raise ValueError("branch-and-price needs one unit per vehicle (make_units with per_vehicle=True)")
        self.model, self.split, self.units, self.cg, self.opts = model, split, list(units), cg, options
        self.unit_of = {unit.vehicles[0]: unit for unit in self.units}
        self.pools, self.seen, self._polished = {}, {unit.index: 0 for unit in self.units}, {}
        self.incumbent_cost, self.incumbent_vector, self.incumbent_log = float("inf"), None, []
        self.heap, self.unresolved, self.closed_floor = [], [], float("inf")
        self.rows, self.verify_time, self.nodes_done, self.next_id = [], 0.0, 0, 1
        self.global_bound = -float("inf")
        self.current = None
        self.t0 = time.perf_counter()
        self._stop = threading.Event()
        self.start_cost = None

    # ------------------------------------------------------------------ small helpers
    def now(self):
        return time.perf_counter() - self.t0

    def _remaining(self):
        return self.opts.time_limit - self.now()

    def _cutoff(self):
        if self.incumbent_cost == float("inf"):
            return None
        return self.incumbent_cost - self.opts.prune_tol * abs(self.incumbent_cost)

    def _snap(self):
        stats = self.cg.stats
        return {"master": stats["master_time"], "wall": stats["pricing_wall"], "sum": stats["pricing_sum"],
                "ip": stats["master_ip_time"], "cols": stats["columns_added"], "iters": stats["iterations"],
                "verify": self.verify_time}

    def _pool_of(self, unit):
        key = unit.cls if unit.cls is not None else ("own", unit.index)
        if key not in self.pools:
            self.pools[key] = _Pool()
        return self.pools[key]

    def pool_size(self, unit):
        return len(self._pool_of(unit).vectors)

    def _name(self, vehicle, position):
        return self.split.names[self.split.blocks[vehicle].var_idx[position]]

    def global_bound_now(self):
        """The minimum of the incumbent and of the bounds of the open, current, closed and unresolved nodes."""
        bounds = [entry[0] for entry in list(self.heap)] + [n.bound for n in list(self.unresolved)]
        bounds.append(self.closed_floor)
        if self.current is not None:
            bounds.append(self.current.bound)
        return min(bounds + [self.incumbent_cost])

    def gap_now(self):
        if self.incumbent_cost == float("inf"):
            return float("inf")
        self.global_bound = max(self.global_bound, self.global_bound_now())
        gb = min(self.global_bound, self.incumbent_cost)
        return (self.incumbent_cost - gb) / max(abs(self.incumbent_cost), 1e-12)

    # ------------------------------------------------------------------ the column pool
    def harvest(self):
        """Put every column of the master that the pool does not hold in the pool of its class."""
        for unit in self.units:
            pool = self._pool_of(unit)
            for col in unit.columns:
                i = pool.index.get(col.key)
                if i is None:
                    pool.index[col.key] = len(pool.vectors)
                    pool.vectors.append(col.vector)
                    pool.costs.append(col.cost)
                    pool.keys.append(col.key)
                elif col.cost < pool.costs[i] - 1e-9:
                    pool.vectors[i], pool.costs[i] = col.vector, col.cost

    def _sync(self, unit):
        """Add to the unit the columns that the pool of its class received since the last synchronisation."""
        pool = self._pool_of(unit)
        new = [pool.vectors[i] for i in range(self.seen[unit.index], len(pool.vectors))
               if pool.keys[i] not in unit.by_key]
        if new:
            self.cg.add_columns(unit, new)                     # the columns that violate the fixings are skipped
        self.seen[unit.index] = len(pool.vectors)

    def activate(self, node):
        """Set the fixings of the node on every unit and fill the master from the column pool."""
        for unit in self.units:
            want = {int(p): float(v) for p, v in node.fixings.get(unit.vehicles[0], {}).items()}
            if want != unit.fixings:
                self.cg.set_fixings(unit, want)
                self.seen[unit.index] = 0
            self._sync(unit)

    # ------------------------------------------------------------------ incumbents
    def _polish(self, unit, col):
        key = (unit.cls if unit.cls is not None else ("own", unit.index), col.key)
        if key not in self._polished:
            self._polished[key] = self.cg.polish(col, unit)
        return self._polished[key]

    def _offer(self, assignment, source, is_start=False):
        """Verify and take a schedule (dict vehicle -> Column) as the incumbent if it is cheaper; True if taken."""
        split = self.split
        cost = float(sum(col.cost for col in assignment.values()) + split.obj_const)
        if not is_start and self.incumbent_cost < float("inf") and cost >= self.incumbent_cost - 1e-9 * abs(
                self.incumbent_cost):
            return False
        full = assemble_full_vector(split, assignment)
        t = time.perf_counter()
        verified = verify_schedule(self.model, split, full, self.opts.verify_time_limit, self.opts.threads)
        self.verify_time += time.perf_counter() - t
        if abs(verified - cost) > VERIFY_TOL * max(abs(verified), 1.0):
            message = (f"the verified cost {verified:.10g} of the schedule from {source} differs from the cost of its "
                       f"columns {cost:.10g} by more than a relative {VERIFY_TOL:g}")
            if not is_start:
                raise RuntimeError(message)
            print(f"WARNING: {message} (a start with a perturbed objective: the verified cost is used)", flush=True)
            cost = verified
        if self.incumbent_vector is None or cost < self.incumbent_cost - 1e-9 * max(abs(self.incumbent_cost), 1.0):
            self.incumbent_cost, self.incumbent_vector = cost, full
            self.incumbent_log.append({"t": self.now(), "cost": cost, "source": source, "node": self.nodes_done})
            if self.opts.verbose:
                print(f"incumbent {cost:.10g} from {source} (verified), t {self.now():.1f}s", flush=True)
            return True
        return False

    def set_start(self, starts, time_limit=600.0):
        """The columns of a start schedule (full-model array, nan where unset); its schedule is the first incumbent."""
        add_start_columns(self.cg, starts, time_limit)
        self.start_cost = sum(col.cost * col.start_count for unit in self.units for col in unit.columns) \
            + self.split.obj_const
        assignment = {}
        for unit in self.units:
            chosen = [col for col in unit.columns if col.start_count > 0]
            if len(chosen) != 1:
                raise RuntimeError(f"vehicle {unit.vehicles[0]}: {len(chosen)} start columns, expected 1")
            assignment[unit.vehicles[0]] = chosen[0]
        self._offer(assignment, "start", is_start=True)
        self.harvest()

    def _heuristic(self):
        """The master IP over the current columns (they satisfy the fixings of the node); a verified incumbent."""
        limit = min(self.opts.heuristic_time_limit, max(1.0, self._remaining()))
        ip = self.cg.solve_master_ip(limit)
        if ip["cost"] is None:
            return False
        assignment = {i: self._polish(self.unit_of[i], col) for i, col in ip["assignment"].items()}
        return self._offer(assignment, "master IP")

    # ------------------------------------------------------------------ the node
    def _fractional(self):
        """The fractional integer variables of the aggregated vectors: [(vehicle, position, name, value), ...]."""
        out = []
        for unit in self.units:
            problem = self.cg._problem(unit)
            agg = self.cg.aggregated(unit)
            mask = problem.vtype != "C"
            for pos in np.where(mask & (np.abs(agg - np.round(agg)) > FRAC_TOL))[0]:
                if problem.vtype[pos] != "B":
                    raise NotImplementedError(f"the integer variable {self._name(unit.vehicles[0], int(pos))} is not "
                                              f"binary: branching handles binary variables only")
                out.append((unit.vehicles[0], int(pos), self._name(unit.vehicles[0], int(pos)), float(agg[pos])))
        return out

    def _solve_node(self, limit, cutoff):
        """Run the column generation on the activated node; returns (state, out): state is one of "infeasible",
        "pruned", "converged" (the bound is valid and the master solution is fresh), "partial" (time limit)."""
        cg = self.cg
        out = cg.run(limit, lb_target=cutoff)
        if cg.infeasible or out["reason"] == "infeasible":
            return "infeasible", out
        reason = out["reason"]
        if reason == "pruned":
            return "pruned", out
        if reason == "converged":
            return "converged", out
        if reason == "no column":
            if out["artificial"] <= ART_TOL:
                return "converged", out
            saved = cg.options.pricing_gap
            if saved > 1e-9:                                   # the artificials stay above 0: an exact pricing decides
                cg.options.pricing_gap = 0.0
                try:
                    out = cg.run(max(1.0, limit), lb_target=cutoff)
                finally:
                    cg.options.pricing_gap = saved
                if cg.infeasible or out["reason"] == "infeasible":
                    return "infeasible", out
                if out["reason"] == "pruned":
                    return "pruned", out
                if out["reason"] == "converged" or (out["reason"] == "no column" and out["artificial"] <= ART_TOL):
                    return "converged", out
                if out["reason"] != "no column":
                    return "partial", out
            if cg.history and cg.history[-1]["optimal"] == len(self.units):
                return "infeasible", out
            return "partial", out
        return "partial", out

    def _children(self, node, vehicle, position, name):
        kids = []
        for value in (0.0, 1.0):
            fixings = {v: dict(f) for v, f in node.fixings.items()}
            fixings.setdefault(vehicle, {})[position] = value
            kids.append(Node(self.next_id, node.depth + 1, fixings, node.bound,
                             f"{name}={int(value)} (vehicle {vehicle})", self.opts.node_time_limit))
            self.next_id += 1
        return kids

    def _process(self, node):
        """Solve one node. Returns the child to dive into (or None); the other child goes to the heap."""
        cg, opts = self.cg, self.opts
        self.current = node
        t0, s0 = time.perf_counter(), self._snap()
        self.activate(node)
        s1 = self._snap()
        cg.reset_bounds()
        limit = min(node.time_limit, max(1.0, self._remaining()))
        cutoff = self._cutoff()
        state, out = self._solve_node(limit, cutoff)
        self.harvest()
        row = {"node": node.id, "depth": node.depth, "via": node.via, "branch": None, "z": cg.z_rmp,
               "reason": out["reason"], "readded": s1["cols"] - s0["cols"]}
        dive = None
        outcome = None
        if state == "infeasible":
            outcome = "infeasible"
        elif state == "pruned":
            node.bound = max(node.bound, cg.best_lb)
            outcome = "pruned"
        else:
            node.bound = max(node.bound, cg.best_lb)
            if (self.nodes_done % opts.heuristic_every == 0) and state == "converged":
                self._heuristic()
            cutoff = self._cutoff()
            if cutoff is not None and node.bound >= cutoff:
                outcome = "pruned"
            else:
                cands = self._fractional() if out["artificial"] is not None else []
                if cands:
                    vehicle, position, name, value = choose_branching(cands)
                    row["branch"] = f"{name} = {value:.3f}"
                    kids = self._children(node, vehicle, position, name)
                    up, down = kids[1], kids[0]
                    dive, other = (up, down) if value >= 0.5 else (down, up)
                    heappush(self.heap, (other.bound, other.id, other))
                    outcome = "branched"
                elif out["artificial"] is not None and out["artificial"] <= ART_TOL:
                    assignment = {}
                    for unit in self.units:
                        theta = cg.master_values()["theta"][unit.index]
                        assignment[unit.vehicles[0]] = self._polish(unit, unit.columns[int(np.argmax(theta))])
                    self._offer(assignment, f"node {node.id} (integral)")
                    cutoff = self._cutoff()
                    if state == "converged":
                        outcome = "integral"
                        if cutoff is None or node.bound < cutoff:
                            self.closed_floor = min(self.closed_floor, node.bound)
                    else:
                        outcome = self._requeue(node)
                else:
                    outcome = self._requeue(node)
        s2 = self._snap()
        dt = time.perf_counter() - t0
        row.update(outcome=outcome, bound=node.bound, iters=s2["iters"] - s1["iters"], cols=s2["cols"] - s1["cols"],
                   t=dt, master=s2["master"] - s0["master"], wall=s2["wall"] - s0["wall"], sum=s2["sum"] - s0["sum"],
                   ip=s2["ip"] - s0["ip"], verify=s2["verify"] - s0["verify"])
        row["other"] = max(0.0, dt - row["master"] - row["wall"] - row["ip"] - row["verify"])
        row["inc"], row["open"] = self.incumbent_cost, len(self.heap) + (1 if dive is not None else 0)
        self.rows.append(row)
        self.nodes_done += 1
        self.current = dive
        if opts.verbose:
            print(self._node_line(row), flush=True)
        return dive

    def _requeue(self, node):
        """A node whose column generation stopped at its time limit without a branching variable: again, with twice the
        time; after max_retries it stays unresolved (its bound stays in the global bound)."""
        node.retries += 1
        node.time_limit *= 2.0
        if node.retries > self.opts.max_retries:
            self.unresolved.append(node)
            return "unresolved"
        heappush(self.heap, (node.bound, node.id, node))
        return "requeued"

    # ------------------------------------------------------------------ the search
    def _pop(self):
        cutoff = self._cutoff()
        while self.heap:
            bound, _, node = heappop(self.heap)
            if cutoff is not None and bound >= cutoff:
                continue                                    # closed by the bound of its parent
            return node
        return None

    def run(self):
        """The search; see the module docstring."""
        opts = self.opts
        root = Node(self.next_id, 0, {}, -float("inf"), "root",
                    opts.root_time_limit if opts.root_time_limit else opts.node_time_limit)
        self.next_id += 1
        current, stop = root, None
        progress = None
        if opts.progress_every > 0:
            progress = threading.Thread(target=self._progress_loop, daemon=True)
            progress.start()
        try:
            while True:
                self.current = current
                if self._remaining() <= 0:
                    stop = "time limit"
                    break
                if current is None:
                    current = self._pop()
                    self.current = current
                    if current is None:
                        stop = "no open node"
                        break
                if self.gap_now() <= opts.gap:
                    stop = "gap"
                    break
                current = self._process(current)
        finally:
            self._stop.set()
        if current is not None:
            heappush(self.heap, (current.bound, current.id, current))
        self.current = None
        self.global_bound = max(self.global_bound, self.global_bound_now())
        gap = self.gap_now()
        return {"reason": stop, "incumbent": None if self.incumbent_vector is None else self.incumbent_cost,
                "bound": min(self.global_bound, self.incumbent_cost), "gap": gap, "nodes": self.nodes_done,
                "time": self.now()}

    # ------------------------------------------------------------------ logs
    @staticmethod
    def _node_line(r):
        return (f"node {r['node']} d{r['depth']} via {r['via']} | {r['outcome']} | branch {r['branch']} | bound "
                f"{r['bound']:.8g} z_RMP {r['z']:.8g} | it {r['iters']} +cols {r['cols']} (pool {r['readded']}) | "
                f"{r['t']:.1f}s = master {r['master']:.1f} pricing {r['wall']:.1f} (sum {r['sum']:.1f}) IP {r['ip']:.1f} "
                f"verify {r['verify']:.1f} other {r['other']:.1f} | inc {r['inc']:.10g} open {r['open']}")

    def _progress_loop(self):
        while not self._stop.wait(self.opts.progress_every):
            gap = self.gap_now()
            print(f"progress t {self.now():.0f}s nodes {self.nodes_done} open {len(self.heap)} incumbent "
                  f"{self.incumbent_cost:.10g} bound {min(self.global_bound, self.incumbent_cost):.10g} gap {gap:.3e}",
                  flush=True)

    def totals(self):
        """Sums over the nodes: time, master LP, pricing (wall and sum), master IP, verify, other, iterations, columns."""
        keys = ("t", "master", "wall", "sum", "ip", "verify", "other", "iters", "cols", "readded")
        return {k: sum(r[k] for r in self.rows) for k in keys}


# ---------------------------------------------------------------------------------------------- the script
def build_parser():
    """The parser of the script (no Gurobi needed)."""
    parser = argparse.ArgumentParser(description="Branch-and-price by vehicle on the column generation of colgen.py.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--start", metavar="RESULT.h5", default=None, help="result file of a schedule: the first incumbent")
    parser.add_argument("--time-limit", type=float, default=3600.0, metavar="S", help="time limit of the search")
    parser.add_argument("--node-time-limit", type=float, default=600.0, metavar="S",
                        help="time limit of the column generation of a node")
    parser.add_argument("--root-time-limit", type=float, default=None, metavar="S",
                        help="time limit of the column generation of the root (default: --node-time-limit)")
    parser.add_argument("--pricing-time-limit", type=float, default=600.0, metavar="S",
                        help="Gurobi time limit of each pricing problem")
    parser.add_argument("--pricing-gap", type=float, default=1e-4, metavar="G", help="relative MIP gap of each pricing problem")
    parser.add_argument("--pool", type=int, default=5, metavar="N", help="extra solutions of the pool of each pricing problem")
    parser.add_argument("--smoothing", type=float, default=0.5, metavar="A", help="Wentges smoothing alpha (0: off)")
    parser.add_argument("--center-from-lp", action="store_true",
                        help="solve the compact LP and take its duals of the coverage rows as the first center")
    parser.add_argument("--box", type=float, default=None, metavar="DELTA",
                        help="dual stabilization by a box of half-width DELTA (EUR per coverage row) around the center "
                             "(BoxStep, see colgen.py); off by default")
    parser.add_argument("--workers", type=int, default=None, metavar="W",
                        help="pricing problems solved at once (default: min(threads, units)); each gets threads // W threads")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--tol", type=float, default=1e-4, help="relative gap (z_RMP - LB_best) / |z_RMP| to stop a node")
    parser.add_argument("--m-art", type=float, default=1e8, metavar="M", help="cost of an artificial of a coverage row")
    parser.add_argument("--share-pricing", action=argparse.BooleanOptionalAction, default=True,
                        help="price once the units of a class with equal fixings (default: on)")
    parser.add_argument("--heuristic-every", type=int, default=20, metavar="N",
                        help="master IP over the current columns at the root and every N nodes")
    parser.add_argument("--heuristic-time-limit", type=float, default=120.0, metavar="S",
                        help="time limit of each master IP")
    parser.add_argument("--gap", type=float, default=1e-4, metavar="G", help="stop when (incumbent - bound) / incumbent <= G")
    parser.add_argument("--prune-tol", type=float, default=1e-6, metavar="T",
                        help="a node is pruned when its bound >= incumbent - T |incumbent|")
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
                        help="report file (default: <input stem>_bnp.md beside the input)")
    parser.add_argument("--schedule-out", metavar="FILE.npz", default=None,
                        help="write the integer variables of the final incumbent")
    return parser


def report_lines(args, options, bp, result):
    """The report as Markdown lines."""
    cg, rows = bp.cg, bp.rows
    out = ["# Branch-and-price", "",
           f"- input: `{args.input}`; start: `{args.start}`; stop reason: {result['reason']}",
           f"- options: time limit {options.time_limit:g} s, node time limit {options.node_time_limit:g} s, root time limit "
           f"{options.root_time_limit or options.node_time_limit:g} s, gap {options.gap:g}, prune tolerance "
           f"{options.prune_tol:g}, heuristic every {options.heuristic_every} nodes ({options.heuristic_time_limit:g} s), "
           f"share pricing {cg.options.share_pricing}",
           f"- column generation: tol {cg.options.tol:g}, smoothing {cg.options.smoothing:g}, center from LP "
           f"{getattr(args, 'center_from_lp', None)}, pricing time limit {cg.options.pricing_time_limit:g} s, pricing gap "
           f"{cg.options.pricing_gap:g}, pool {cg.options.pool}, workers {cg.options.workers}, threads "
           f"{cg.options.threads}, M_art {cg.options.m_art:g}, box delta {cg.options.box_delta} (final {cg.delta}, serious "
           f"steps {cg.stats.get('serious')}, enlargements {cg.stats.get('box_enlargements')})",
           f"- run options: relaxation_rows {getattr(args, 'relaxation_rows', None)}, relaxation_set "
           f"{getattr(args, 'relaxation_set', None)}, v3_offmission {getattr(args, 'v3_offmission', None)}, v3_form "
           f"{getattr(args, 'v3_form', None)}, mean_dynamics {getattr(args, 'mean_dynamics', None)}, gurobi_param "
           f"{getattr(args, 'gurobi_param', None)}",
           f"- units: {len(bp.units)} (one per vehicle); column pools: {len(bp.pools)} classes, "
           f"{sum(len(p.vectors) for p in bp.pools.values())} columns", ""]
    if rows:
        r = rows[0]
        out += ["## Root", "",
                f"- z_RMP {r['z']:.10g}; bound {r['bound']:.10g}; (z_RMP - bound) / z_RMP "
                f"{(r['z'] - r['bound']) / max(abs(r['z']), 1e-12):.3e}; master solves {r['iters']}; columns added "
                f"{r['cols']}; time {r['t']:.1f} s; outcome {r['outcome']}", ""]
    out += ["## Nodes", "",
            "| node | depth | via | outcome | branch variable (value) | bound | z_RMP | it | +cols | pool | t (s) | master | "
            "pricing wall | pricing sum | master IP | verify | other | incumbent | open |", "|" + "---|" * 19]
    shown = rows if len(rows) <= 250 else rows[:200] + rows[-50:]
    for k, r in enumerate(shown):
        if len(rows) > 250 and k == 200:
            out.append("| ... | | | | | | | | | | | | | | | | | | |")
        out.append(f"| {r['node']} | {r['depth']} | {r['via']} | {r['outcome']} | {r['branch'] or ''} | {r['bound']:.10g} | "
                   f"{r['z']:.10g} | {r['iters']} | {r['cols']} | {r['readded']} | {r['t']:.1f} | {r['master']:.1f} | "
                   f"{r['wall']:.1f} | {r['sum']:.1f} | {r['ip']:.1f} | {r['verify']:.1f} | {r['other']:.1f} | "
                   f"{r['inc']:.10g} | {r['open']} |")
    tot = bp.totals()
    out += ["", "## Totals and time split", "",
            f"- nodes processed {len(rows)}; master solves {tot['iters']}; columns priced {tot['cols']}; columns "
            f"re-added from the pool {tot['readded']}; search time {result['time']:.1f} s",
            f"- time in the nodes {tot['t']:.1f} s = master LP {tot['master']:.1f} + pricing wall {tot['wall']:.1f} "
            f"(sum of the runtimes {tot['sum']:.1f}) + master IP heuristic {tot['ip']:.1f} + verification "
            f"{tot['verify']:.1f} + bookkeeping (the rest: fixings, pool, aggregation, polish) {tot['other']:.1f}",
           ]
    if tot["t"] > 0:
        out.append(f"- shares of the node time: master LP {tot['master'] / tot['t']:.1%}, pricing "
                   f"{tot['wall'] / tot['t']:.1%}, master IP {tot['ip'] / tot['t']:.1%}, verification "
                   f"{tot['verify'] / tot['t']:.1%}, bookkeeping {tot['other'] / tot['t']:.1%}")
    out += ["", "## Incumbents", ""]
    for entry in bp.incumbent_log:
        out.append(f"- t {entry['t']:.1f} s, after {entry['node']} nodes: {entry['cost']:.10g} from {entry['source']}")
    out += ["", "## Result", ""]
    if result["incumbent"] is None:
        out.append("- no incumbent")
    else:
        out.append(f"- final incumbent (verified in the compact model): {result['incumbent']:.10g}")
    out.append(f"- global bound: {result['bound']:.10g}; gap (incumbent - bound) / incumbent: {result['gap']:.3e}")
    if getattr(args, "best_cost", None) is not None and result["incumbent"] is not None:
        out.append(f"- best cost given: {args.best_cost:.10g}; (best cost - bound) / best cost: "
                   f"{(args.best_cost - result['bound']) / args.best_cost:.4%}")
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.symmetry_breaking:
        parser.error("--symmetry-breaking is refused: its rows link the vehicles of a class")
    from fleet_management.config import read_input
    from gap_split import build_model, solve_lp
    from lagrange_bound import model_data
    from dw_core import split_by_vehicle, vehicle_classes

    data, threads = model_data(args, read_input)
    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_bnp.md")
    print(f"input={input_path} threads={threads}", flush=True)
    cfg, ctx = build_model(data)
    split = split_by_vehicle(ctx.model, cfg.F)
    classes = vehicle_classes(split, cfg.symmetry_classes)
    units = make_units(split, classes, per_vehicle=True)
    workers = args.workers or min(threads, len(units))
    options = colgen.Options(tol=args.tol, smoothing=args.smoothing, pricing_time_limit=args.pricing_time_limit,
                             pricing_gap=args.pricing_gap, pool=args.pool, workers=workers, threads=threads,
                             m_art=args.m_art, share_pricing=args.share_pricing, rc_scale="cost",
                             box_delta=args.box)
    bp_options = BPOptions(time_limit=args.time_limit, node_time_limit=args.node_time_limit,
                           root_time_limit=args.root_time_limit, gap=args.gap, prune_tol=args.prune_tol,
                           heuristic_every=args.heuristic_every, heuristic_time_limit=args.heuristic_time_limit,
                           threads=threads)
    print(f"split: {cfg.F} vehicles, {len(units)} units in {len(classes)} classes, {len(split.link_rows)} coverage rows; "
          f"workers {workers}, share pricing {args.share_pricing}", flush=True)

    lmbda_center, starts = None, None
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

    cg = colgen.ColumnGeneration(split, units, options)
    bp = BranchAndPrice(ctx.model, split, units, cg, bp_options)
    try:
        if lmbda_center is not None:
            cg.set_center(lmbda_center)
        if starts is not None:
            print("---- start columns ----", flush=True)
            bp.set_start(starts, args.pricing_time_limit)
            expected = args.expected_cost
            if expected is None:
                import h5py
                with h5py.File(args.start, "r") as f:
                    expected = float(f.attrs["objective"]) if "objective" in f.attrs else None
            print(f"cost of the start columns {bp.start_cost:.10g}; expected cost {expected}", flush=True)
            if expected is not None and abs(bp.start_cost - expected) > VERIFY_TOL * max(abs(expected), 1.0):
                print("WARNING: the start columns cost differs from the expected cost by more than a relative 1e-6 "
                      "(a run with a tie-break holds a perturbed objective: give --expected-cost)", flush=True)
            first = colgen.solve_start_master(cg)
            print(f"master with the start columns: z_RMP {first['z']:.10g}, artificials {first['art']:.3g}", flush=True)
            if first["art"] > ART_TOL * max(1.0, sum(split.d.values())):
                raise SystemExit(f"ERROR: the start columns leave artificials of {first['art']:.3g} in the master: the "
                                 f"start does not cover the demand")
        print("---- branch and price ----", flush=True)
        result = bp.run()
        print(f"stop: {result['reason']}; incumbent {result['incumbent']}, bound {result['bound']:.10g}, "
              f"gap {result['gap']:.3e}, nodes {result['nodes']}", flush=True)
        lines = report_lines(args, bp_options, bp, result)
        print("\n".join(lines))
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"report file  : {out_path}")
        if args.schedule_out and bp.incumbent_vector is not None:
            write_schedule(args.schedule_out, split, bp.incumbent_vector)
            print(f"schedule file: {args.schedule_out}", flush=True)
    finally:
        cg.dispose()
        ctx.model.dispose()


if __name__ == "__main__":
    main()
