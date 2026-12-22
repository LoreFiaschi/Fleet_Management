"""Lagrangian decomposition of the problem of one vehicle by groups of its components, by column generation (a prototype).

Usage: python bus_decomposition.py INPUT --vehicle I --groups SPEC [--relaxation-rows] [--relaxation-set v1,v2,v3]
       [--v3-offmission {daily,max}] [--v3-form {plus,drop}] [--mean-dynamics {rows,removal}] [--gurobi-param NAME=VALUE]
       [--time-limit S] [--group-time-limit S] [--start-time-limit S] [--box DELTA] [--box-rel R] [--stall N] [--pool N]
       [--center-from-lp | --no-center-from-lp] [--tol T] [--primal-every N] [--primal-time-limit S] [--lp-time-limit S] [--threads N] [--out REPORT.md]

Notation of results/notes/gap_blending_2026-12-22.tex and dw_core.py. The model is built as lagrange_bound.py builds it,
solved as an LP, and lambda* is the attribute Pi of the coverage rows. The vehicle problem is
v_i(lambda*) = min {(c_i - A_i^T lambda*)^T w : w in X_i}. The components of the vehicle are split into groups g = 1..G
(--groups: groups separated by ";", each a comma list of case-insensitive substrings of the component names, for example
"tire;battery;inverter" or "steer;drive 1;drive 2;battery;inverter"; every component that has variables in the vehicle
is in exactly one group). Y_g is the vehicle problem with only the components of group g (dw_core.VehicleProblem,
components): its vector holds the shared variables (x and zeta, the variables of the vehicle as a whole) and the
variables of group g. Lagrangian decomposition (Pochet and Wolsey 2006, Sec. 6.3.3, p. 201): each group has its own copy
of the shared variables, the rows that equate the copies are dualized, and the bound is
min {c w : w in conv(Y_1) and ... and conv(Y_G)}.

Cost split. The costs of the shared variables (the depot cost on x[i,0,k] and -lambda*_jk on x[i,j,k]) belong to group 1;
each group keeps the costs of its own components. For w feasible for the vehicle, the sum over g of the cost of group g
at the projection of w is the vehicle objective.

Master LP (Dantzig-Wolfe over the groups), columns s of group g with local vector y_s and cost c_s:
    min  sum_g sum_s c_s theta_gs
    s.t. sum_s theta_1s x_p(s) - sum_s theta_gs x_p(s) = 0      g >= 2, every shared variable p     (dual u_gp)
         sum_s theta_gs = 1                                      every g                              (dual pi_g)
         theta >= 0.
Pricing at (u, pi): group 1 minimizes c_1(w) - sum_{g>=2} sum_p u_gp x_p(w), group g >= 2 minimizes
c_g(w) + sum_p u_gp x_p(w); a column enters if its priced value minus pi_g is below -1e-6 max(1, |pi_g|). Every group MIP
is solved to a gap of 1e-6 within --group-time-limit; its ObjBound is used. The Lagrangian bound at a round is
L = sum_g ObjBound_g, valid for every u (it is a lower bound on the vehicle optimum); L_best is the largest. The run
stops when z_master - L_best <= tol max(1, |z_master|) with the artificials at 0, when no column enters, or at the time
limit.

Stabilization (BoxStep, as colgen.py): artificial variables on the linking rows with costs center_p + d_p and
d_p - center_p keep every dual u_p in [center_p - d_p, center_p + d_p], d_p = scale max(--box, --box-rel |center_p|). The
center moves to the duals of every new best L. The scale (1 at first) doubles when the box binds (artificials above 0)
and no column enters, and when L_best has not improved for --stall rounds. With --box 0 there is no box and the
artificials cost 1e8. First center (--center-from-lp, default): the duals of the rows that equate the copies in the LP of
the copy formulation (every group's LP with its own copy of the shared variables, the cost split, the rows x^1_p = x^g_p),
whose value is checked to equal the vehicle LP within 1e-6 relative; then L(u) >= v^LP at round 0 (checked and logged).
With --no-center-from-lp --box-rel 0 the first center is 0 and the box is the absolute one. --pool N adds the pool
solutions of every group MIP as columns (those of negative reduced cost). Every round logs the share of the gap between
v^LP and the best primal value that L_best closes.

Start: the whole vehicle problem at lambda* is solved for --start-time-limit seconds; its best solution, projected on
every group, gives the first columns (so the master is feasible); each group is also solved at the first center (round 0, which
gives the first L). Primal side: every --primal-every rounds and at the end, the group-1 columns with theta > 1e-6 (at
most 5, largest first, each shared vector once) fix the shared variables of the whole vehicle problem, which is solved
(--primal-time-limit); the best feasible vehicle value is kept (the start solution counts).

API: Decomposition(split, i, groups, lmbda, threads, env), Master(G, n_shared, delta, m_art), Options, run(dec, opts, log),
parse_groups, check_groups, components_with_variables, report_lines. A module needs gurobipy only inside the classes.
"""
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dw_core import VehicleProblem, variable_component                          # noqa: E402
from lagrange_bound import component_indices, model_data                        # noqa: E402

ART_TOL = 1e-6              # artificials at or below this count as 0
PRIMAL_TOL = 1e-6           # tolerance of the feasibility check of a vehicle schedule
MAX_PRIMAL_COLUMNS = 5      # group-1 columns tried by one primal step
THETA_TOL = 1e-6


@dataclass
class Options:
    """The options of the run (see the module docstring)."""
    time_limit: float = 3600.0
    group_time_limit: float = 600.0
    start_time_limit: float = 60.0
    box: float = 50.0               # box_min: the least half-width of the box per variable; 0 or None: no box
    box_rel: float = 0.2            # the half-width of the box is at least box_rel |center_p|
    stall: int = 3                  # rounds without a better L_best after which the box doubles
    pool: int = 3                   # pool solutions of each group MIP added as columns, besides the best
    center_from_lp: bool = True     # the first center u: the duals of the copy LP (else 0)
    lp_time_limit: float = 3600.0
    tol: float = 1e-6
    primal_every: int = 5
    primal_time_limit: float = 120.0
    group_gap: float = 1e-6
    start_gap: float = 1e-4
    rc_tol: float = 1e-6
    m_art: float = 1e8
    verbose: bool = True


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


# ---------------------------------------------------------------------------------------------- the groups
def parse_groups(text, names):
    """The groups of --groups as lists of component indices: the groups are separated by ";", each is a comma list of
    case-insensitive substrings of `names`. SystemExit for an empty group or a substring that matches no component."""
    parts = [p.strip() for p in text.split(";")]
    if not text.strip() or any(not p for p in parts):
        raise SystemExit(f"--groups: '{text}' has an empty group")
    return [component_indices(p, names) for p in parts]


def check_groups(groups, names, with_variables):
    """SystemExit unless the groups partition the components that have variables: a component in two groups, a
    component with variables in no group and a group without any component that has variables are refused."""
    seen = {}
    for g, group in enumerate(groups):
        for l in group:
            if l in seen:
                raise SystemExit(f"--groups: the component '{names[l]}' is in group {seen[l] + 1} and in group {g + 1}")
            seen[l] = g
        if not any(l in with_variables for l in group):
            raise SystemExit(f"--groups: group {g + 1} holds no component with variables in this vehicle")
    missing = sorted(set(with_variables) - set(seen))
    if missing:
        raise SystemExit(f"--groups: the components {[names[l] for l in missing]} have variables but are in no group")


def components_with_variables(split, i):
    """The set of the components that have a variable in the block of vehicle i."""
    found = {variable_component(split.names[v]) for v in split.blocks[i].var_idx}
    found.discard(None)
    return found


# ---------------------------------------------------------------------------------------------- the decomposition
class Decomposition:
    """The vehicle problem of vehicle i at the prices lmbda and its groups.

    full: the whole vehicle problem (objective c_i - A_i^T lmbda); problems[g]: group g (dw_core.VehicleProblem with the
    components groups[g]); shared_idx: indices in the full model of the shared variables (x, zeta), in increasing order;
    shared_pos[g]: their positions in the vector of problem g; full_pos: in the vector of the whole vehicle problem;
    proj[g]: the positions in the whole vehicle vector of the variables of group g; base_cost[g]: the cost vector of group g
    (the cost split: group 0 holds the costs of the shared variables, with the prices; the others hold zero there)."""

    def __init__(self, split, i, groups, lmbda, threads=1, env=None):
        self.split, self.i, self.threads, self.env = split, i, int(threads), env
        self.groups = [sorted(int(l) for l in g) for g in groups]
        self.lmbda = {key: float(v) for key, v in dict(lmbda).items()}
        self.full = VehicleProblem(split, i, self.threads, env)
        self.full.set_prices(self.lmbda)
        self.problems = [VehicleProblem(split, i, self.threads, env, components=g) for g in self.groups]
        self.shared_idx = np.array([v for v in self.full.var_idx if variable_component(split.names[v]) is None],
                                   dtype=np.int64)
        self.shared_pos = [np.array([p.local(int(v)) for v in self.shared_idx], dtype=np.int64) for p in self.problems]
        self.full_pos = np.array([self.full.local(int(v)) for v in self.shared_idx], dtype=np.int64)
        self.proj = [np.searchsorted(self.full.var_idx, p.var_idx) for p in self.problems]
        self.base_cost = []
        for g, p in enumerate(self.problems):
            cost = p.c.copy()
            if g == 0:
                for key, loc in p.link_local.items():
                    cost[loc] -= self.lmbda[key]
            else:
                cost[self.shared_pos[g]] = 0.0
            self.base_cost.append(cost)
        self.n_groups, self.n_shared = len(self.groups), len(self.shared_idx)
        self._zeros = [{key: 0.0 for key in p.link_local} for p in self.problems]

    def project(self, w, g):
        """The vector of problem g of the vector w of the whole vehicle problem."""
        return np.asarray(w, dtype=float)[self.proj[g]]

    def group_cost(self, g, y):
        """The cost of group g at its vector y (no prices of the duals u)."""
        return float(self.base_cost[g] @ np.asarray(y, dtype=float))

    def set_prices(self, g, u):
        """The objective of group g at the duals u (array of shape (G - 1, n_shared)): the cost split, minus the sum of the
        rows of u for group 0, plus its own row for the others."""
        u = np.asarray(u, dtype=float).reshape(self.n_groups - 1, self.n_shared)
        add = -u.sum(axis=0) if g == 0 else u[g - 1]
        p = self.problems[g]
        obj = self.base_cost[g][self.shared_pos[g]] + add
        extra = {int(idx): float(obj[t] - p.c[self.shared_pos[g][t]]) for t, idx in enumerate(self.shared_idx)}
        p.set_prices(self._zeros[g], extra)

    def copy_lp(self, time_limit=3600.0):
        """The LP of the copy formulation: the LP relaxation of every group with its own copy of the shared variables, the
        cost split, and the rows x^1_p = x^g_p (g >= 2). Returns (value, u): u the duals of these rows, array (G - 1, P).
        Its value is the vehicle LP v^LP, and u is the center of the Lagrangian dual: the LPs of the groups at u add up to
        v^LP."""
        gp = _gp()
        md = gp.Model("busdec_copy_lp", env=self.env)
        md.Params.OutputFlag = 0
        md.Params.Threads = self.threads
        md.Params.TimeLimit = float(time_limit)
        md.Params.Method = 2
        xs = []
        for g, p in enumerate(self.problems):
            x = md.addMVar(len(p.c), lb=p.lb, ub=p.ub, obj=self.base_cost[g], vtype=gp.GRB.CONTINUOUS)
            xs.append(x)
            for s in "<>=":
                idx = np.where(p.sense == s)[0]
                if len(idx):
                    md.addMConstr(p.A[idx], x, s, p.rhs[idx])
        md.update()
        lists = [x.tolist() for x in xs]
        rows = []
        for g in range(1, self.n_groups):
            for t in range(self.n_shared):
                expr = gp.LinExpr([1.0, -1.0], [lists[0][self.shared_pos[0][t]], lists[g][self.shared_pos[g][t]]])
                rows.append(md.addLConstr(expr, gp.GRB.EQUAL, 0.0))
        md.optimize()
        if md.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"the LP of the copy formulation is not solved to optimality (status {md.Status})")
        value = float(md.ObjVal)
        u = (np.array(md.getAttr("Pi", rows), dtype=float) if rows else np.zeros(0)).reshape(self.n_groups - 1,
                                                                                         self.n_shared)
        md.dispose()
        return value, u

    def feasible(self, w, tol=PRIMAL_TOL):
        """True if w satisfies the bounds, the rows and the integrality of the whole vehicle problem."""
        f, w = self.full, np.asarray(w, dtype=float)
        if np.any(w < f.lb - tol) or np.any(w > f.ub + tol):
            return False
        integral = f.vtype != "C"
        if np.any(np.abs(w[integral] - np.round(w[integral])) > tol):
            return False
        act = f.A @ w
        for s, ok in (("<", act <= f.rhs + tol), (">", act >= f.rhs - tol), ("=", np.abs(act - f.rhs) <= tol)):
            if not np.all(ok[f.sense == s]):
                return False
        return True

    def dispose(self):
        self.full.dispose()
        for p in self.problems:
            p.dispose()


# ---------------------------------------------------------------------------------------------- the master
class Master:
    """The master LP over the columns of the groups (see the module docstring), with the box on the duals."""

    def __init__(self, n_groups, n_shared, delta=None, m_art=1e8, box_rel=0.0):
        gp = _gp()
        self.G, self.P, self.m_art = int(n_groups), int(n_shared), float(m_art)
        self.box_min = None if not delta else float(delta)
        self.box_rel, self.scale = float(box_rel), 1.0
        self.center = np.zeros((self.G - 1, self.P))
        self._applied = None
        self.box_violation = 0.0
        self._env = _new_env()
        md = gp.Model("busdec_master", env=self._env)
        md.Params.OutputFlag = 0
        md.Params.Method = 0
        self.md = md
        self.ap, self.am, self.link = [], [], []
        for g in range(self.G - 1):
            for t in range(self.P):
                ap, am = md.addVar(obj=self.m_art), md.addVar(obj=self.m_art)
                self.ap.append(ap)
                self.am.append(am)
                self.link.append(md.addConstr(ap - am == 0.0, name=f"link_{g + 1}_{t}"))
        self.conv = [md.addLConstr(gp.LinExpr(), gp.GRB.EQUAL, 1.0, name=f"conv_{g}") for g in range(self.G)]
        md.update()
        self.cols = [[] for _ in range(self.G)]         # dicts: vector, cost, key, var
        self.by_key = [dict() for _ in range(self.G)]
        self.changed = 0

    @property
    def delta(self):
        """The least half-width of the box now (box_min times the scale); None without a box."""
        return None if self.box_min is None else self.box_min * self.scale

    def set_box(self, center, scale=None):
        """The box [center_p - d_p, center_p + d_p] for the duals, d_p = scale max(box_min, box_rel |center_p|) (no box if
        box_min is None: the artificials cost m_art). scale None keeps the scale."""
        self.center = np.array(center, dtype=float).reshape(self.G - 1, self.P)
        if scale is not None:
            self.scale = float(scale)

    def deltas(self):
        """The half-widths d_p of the box, array (G - 1, P); None without a box."""
        if self.box_min is None:
            return None
        return self.scale * np.maximum(self.box_min, self.box_rel * np.abs(self.center))

    def _apply_box(self):
        state = (self.center.tobytes(), self.scale)
        if self._applied == state:
            return
        c, d = self.center.ravel(), self.deltas()
        d = None if d is None else d.ravel()
        for r in range(len(self.ap)):
            if d is None:
                self.ap[r].Obj = self.am[r].Obj = self.m_art
            else:
                self.ap[r].Obj = c[r] + d[r]
                self.am[r].Obj = d[r] - c[r]
        self.md.update()
        self._applied = state

    def add_column(self, g, vector, cost, shared, mask):
        """Add the column of group g: its local vector, cost, the values of the shared variables (array of length n_shared)
        and the mask of its integer variables (for the key). Returns True if it is new; a duplicate gets the lower cost."""
        gp = _gp()
        key = np.round(vector[mask]).astype(np.int32).tobytes()
        old = self.by_key[g].get(key)
        if old is not None:
            if cost < old["cost"] - 1e-9:
                old["cost"], old["vector"] = float(cost), vector
                old["var"].Obj = float(cost)
                self.changed += 1
            return False
        coef = -1.0 if g >= 1 else 1.0
        rows, vals = [self.conv[g]], [1.0]
        for t in np.where(np.abs(shared) > 1e-9)[0]:
            if g == 0:
                rows += [self.link[(h - 1) * self.P + t] for h in range(1, self.G)]
                vals += [float(shared[t])] * (self.G - 1)
            else:
                rows.append(self.link[(g - 1) * self.P + t])
                vals.append(coef * float(shared[t]))
        var = self.md.addVar(obj=float(cost), lb=0.0, column=gp.Column(vals, rows))
        col = {"vector": vector, "cost": float(cost), "key": key, "var": var}
        self.cols[g].append(col)
        self.by_key[g][key] = col
        self.changed += 1
        return True

    def solve(self):
        """Solve the master LP; dict z, u (array (G - 1, P)), pi (array G), art, time, theta (list of arrays per group)."""
        gp = _gp()
        self._apply_box()
        t = time.perf_counter()
        self.md.optimize()
        dt = time.perf_counter() - t
        if self.md.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"the master LP is not solved to optimality (status {self.md.Status})")
        u = (np.array(self.md.getAttr("Pi", self.link), dtype=float) if self.link else np.zeros(0)).reshape(
            self.G - 1, self.P)
        if self.box_min is not None and u.size:
            self.box_violation = max(self.box_violation, float(np.max(np.abs(u - self.center) - self.deltas())), 0.0)
        theta = [np.array(self.md.getAttr("X", [c["var"] for c in cols]), dtype=float) if cols else np.zeros(0)
                 for cols in self.cols]
        art = float(sum(self.md.getAttr("X", self.ap)) + sum(self.md.getAttr("X", self.am))) if self.ap else 0.0
        return {"z": float(self.md.ObjVal), "u": u, "pi": np.array(self.md.getAttr("Pi", self.conv), dtype=float),
                "art": art, "time": dt, "theta": theta, "stamp": self.changed}

    def dispose(self):
        self.md.dispose()
        self._env.dispose()


# ---------------------------------------------------------------------------------------------- the run
def _share(L_best, vlp, primal):
    """The share of the gap between v^LP and the best primal value that L_best closes (nan without a gap)."""
    if primal is None or primal <= vlp + 1e-9:
        return float("nan")
    return (L_best - vlp) / (primal - vlp)


def run(dec, opts, log=print, vlp=None):
    """Run the column generation on the Decomposition `dec`; returns a dict: reason, z_master, L_best, best_primal,
    best_vector (the best schedule of the vehicle, vector over the whole vehicle problem; None without one), history (one
    dict per round), stats (times and counts), box_violation, delta, start (dict), columns (per group), L0 (the bound at
    the first center), center_ok (with the center from the LP: L0 >= v^LP within 1e-6 relative), copy_lp (its value),
    vlp, master (the Master, kept for the caller to dispose of). vlp: the vehicle LP value (solved here if None).

    With opts.center_from_lp the first center is the duals of the rows that equate the copies in the LP of the copy
    formulation (Decomposition.copy_lp), whose value must equal v^LP within 1e-6 relative (else RuntimeError); round 0
    prices the groups there. The box of the duals has the half-width scale max(box, box_rel |center_p|) per variable; the
    scale doubles when the box binds with no column entering and when L_best has not improved for opts.stall rounds."""
    t0 = time.perf_counter()
    G, P = dec.n_groups, dec.n_shared
    delta = float(opts.box) if opts.box else None
    master = Master(G, P, delta, opts.m_art, opts.box_rel)
    masks = [p.vtype != "C" for p in dec.problems]
    stats = {"master": 0.0, "groups": 0.0, "primal": 0.0, "start": 0.0, "rounds": 0, "columns": 0, "master_solves": 0,
             "primal_solves": 0, "center_lp": 0.0}
    best = {"value": None, "vector": None}
    tried = set()

    def elapsed():
        return time.perf_counter() - t0

    def add(g, y):
        y = np.asarray(y, dtype=float)
        new = master.add_column(g, y, dec.group_cost(g, y), y[dec.shared_pos[g]], masks[g])
        stats["columns"] += int(new)
        return new

    def say(text):
        if opts.verbose:
            log(text)

    if vlp is None:
        vlp = dec.full.solve_lp(opts.lp_time_limit)
    center, copy_value, center_time = np.zeros((G - 1, P)), None, 0.0
    if opts.center_from_lp:
        tc = time.perf_counter()
        copy_value, center = dec.copy_lp(opts.lp_time_limit)
        center_time = time.perf_counter() - tc
        stats["center_lp"] = center_time
        say(f"copy LP: value {copy_value:.10g}, vehicle LP {vlp:.10g}, {center_time:.1f} s; first center: largest |u| "
            f"{float(np.max(np.abs(center))) if center.size else 0.0:.6g}")
        if abs(copy_value - vlp) > 1e-6 * max(1.0, abs(vlp)):
            raise RuntimeError(f"the LP of the copy formulation ({copy_value:.10g}) differs from the vehicle LP "
                               f"({vlp:.10g}) by more than a relative 1e-6")

    # ---- start: the whole vehicle problem, projected on the groups
    ts = time.perf_counter()
    res = dec.full.solve_mip(opts.start_time_limit, opts.start_gap)
    start = {"value": res["ObjVal"], "bound": res["ObjBound"], "optimal": res["optimal"], "time": res["runtime"]}
    if res["solutions"]:
        w = res["solutions"][0]
        for g in range(G):
            add(g, dec.project(w, g))
        best["value"], best["vector"] = float(res["ObjVal"]), w.copy()
    stats["start"] = time.perf_counter() - ts
    say(f"start: whole vehicle problem value {res['ObjVal']}, bound {res['ObjBound']:.8g}, {res['runtime']:.1f} s")

    def price(u, tag):
        """Solve every group at the duals u; returns the list of results, the bound L and the wall time."""
        results, wall = [], 0.0
        for g in range(G):
            dec.set_prices(g, u)
            limit = min(opts.group_time_limit, max(1.0, opts.time_limit - elapsed())) if tag else opts.group_time_limit
            r = dec.problems[g].solve_mip(limit, opts.group_gap, opts.pool)
            wall += r["runtime"]
            results.append(r)
        if any(r["ObjBound"] == float("inf") for r in results):
            raise RuntimeError("a group problem is infeasible")
        return results, sum(r["ObjBound"] for r in results), wall

    def primal(theta0):
        """Fix the shared variables of the whole vehicle problem to those of the group-1 columns with the largest theta."""
        tp = time.perf_counter()
        order = [s for s in np.argsort(-theta0) if theta0[s] > THETA_TOL][:MAX_PRIMAL_COLUMNS]
        for s in order:
            vec = master.cols[0][s]["vector"][dec.shared_pos[0]]
            key = np.round(vec).astype(np.int32).tobytes()
            if key in tried:
                continue
            tried.add(key)
            fix = {}
            for t, pos in enumerate(dec.full_pos):
                fix[int(pos)] = float(np.round(vec[t])) if dec.full.vtype[pos] != "C" else float(vec[t])
            dec.full.set_fixings(fix)
            r = dec.full.solve_mip(opts.primal_time_limit, opts.group_gap)
            dec.full.set_fixings({})
            stats["primal_solves"] += 1
            if r["solutions"] and (best["value"] is None or r["ObjVal"] < best["value"] - 1e-9):
                best["value"], best["vector"] = float(r["ObjVal"]), r["solutions"][0].copy()
        stats["primal"] += time.perf_counter() - tp

    # ---- round 0: every group at the first center
    u = center
    results, L, wall = price(u, False)
    stats["groups"] += wall
    for g in range(G):
        for vec in results[g]["solutions"]:
            add(g, vec)
    L_best, L0 = L, L
    center_ok = None
    if opts.center_from_lp:
        center_ok = L0 >= vlp - 1e-6 * max(1.0, abs(vlp))
        say(f"L at the LP center {L0:.10g} against the vehicle LP {vlp:.10g}: {'OK' if center_ok else 'VIOLATED'}")
    history = [{"round": 0, "t": elapsed(), "z": float("nan"), "L": L, "L_best": L_best, "gap": float("nan"),
                "added": [int(len(master.cols[g])) for g in range(G)], "times": [r["runtime"] for r in results],
                "optimal": [r["optimal"] for r in results], "delta": delta, "primal": best["value"], "art": float("nan"),
                "share": _share(L_best, vlp, best["value"])}]
    say(_line(history[0]))
    master.set_box(center)
    reason, m, last_improve = None, None, 0
    while reason is None:
        if elapsed() > opts.time_limit:
            reason = "time limit"
            break
        m = master.solve()
        stats["master"] += m["time"]
        stats["master_solves"] += 1
        z, u, pi, art = m["z"], m["u"], m["pi"], m["art"]
        results, L, wall = price(u, True)
        stats["groups"] += wall
        stats["rounds"] += 1
        if L > L_best:
            if L > L_best + 1e-9 * max(1.0, abs(L_best)):
                last_improve = stats["rounds"]
            L_best = L
            master.set_box(u)                                     # a serious step: the center moves to these duals
        added = []
        for g in range(G):
            n = 0
            for vec in results[g]["solutions"]:
                value = float(dec.problems[g].obj @ vec)
                if value - pi[g] < -opts.rc_tol * max(1.0, abs(pi[g])):
                    n += int(add(g, vec))
            added.append(n)
        row = {"round": stats["rounds"], "t": elapsed(), "z": z, "L": L, "L_best": L_best,
               "gap": (z - L_best) / max(1.0, abs(z)), "added": added, "times": [r["runtime"] for r in results],
               "optimal": [r["optimal"] for r in results], "delta": master.delta, "primal": best["value"], "art": art}
        if opts.primal_every and stats["rounds"] % opts.primal_every == 0:
            primal(m["theta"][0])
            row["primal"] = best["value"]
        row["share"] = _share(L_best, vlp, best["value"])
        history.append(row)
        say(_line(row))
        if art <= ART_TOL and z - L_best <= opts.tol * max(1.0, abs(z)):
            reason = "converged"
        elif not any(added):
            if master.delta is not None and art > ART_TOL:        # the box binds: enlarge it, recentre at u
                master.set_box(u, master.scale * 2.0)
                last_improve = stats["rounds"]
            else:
                reason = "no column"
        if reason is None and master.delta is not None and stats["rounds"] - last_improve >= opts.stall:
            master.set_box(master.center, master.scale * 2.0)    # L_best stalls: enlarge the box
            last_improve = stats["rounds"]
    if m is None or m["stamp"] != master.changed:                 # fresh theta for the final primal step
        m = master.solve()
        stats["master"] += m["time"]
        stats["master_solves"] += 1
    primal(m["theta"][0])
    if history:
        history[-1]["primal"] = best["value"]
        history[-1]["share"] = _share(L_best, vlp, best["value"])
    return {"reason": reason, "z_master": m["z"], "L_best": L_best, "L0": L0, "best_primal": best["value"],
            "best_vector": best["vector"], "history": history, "stats": stats, "box_violation": master.box_violation,
            "delta": master.delta, "start": start, "columns": [len(c) for c in master.cols], "master": master,
            "time": elapsed(), "artificial": m["art"], "center_ok": center_ok, "copy_lp": copy_value, "vlp": vlp}


def _line(r):
    z = "-" if r["z"] != r["z"] else f"{r['z']:.8g}"
    gap = "-" if r["gap"] != r["gap"] else f"{r['gap']:.2e}"
    primal = "-" if r["primal"] is None else f"{r['primal']:.8g}"
    share = r.get("share", float("nan"))
    share = "-" if share != share else format(share, ".2%")
    return (f"round {r['round']:3d} t {r['t']:8.1f}s z {z} L {r['L']:.8g} L_best {r['L_best']:.8g} gap {gap} "
            f"cols {r['added']} group s {[round(t, 1) for t in r['times']]} optimal {[int(o) for o in r['optimal']]} "
            f"box {'-' if r['delta'] is None else format(r['delta'], 'g')} primal {primal} share closed {share}")


# ---------------------------------------------------------------------------------------------- the script
def build_parser():
    """The parser of the script (no Gurobi needed)."""
    parser = argparse.ArgumentParser(description="Lagrangian decomposition of one vehicle by groups of components.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--vehicle", type=int, required=True, metavar="I", help="the vehicle")
    parser.add_argument("--groups", required=True, metavar="SPEC",
                        help="groups separated by ';', each a comma list of substrings of the component names, for "
                             "example 'tire;battery;inverter'")
    parser.add_argument("--time-limit", type=float, default=3600.0, metavar="S", help="time limit of the run")
    parser.add_argument("--group-time-limit", type=float, default=600.0, metavar="S",
                        help="Gurobi time limit of each group problem")
    parser.add_argument("--start-time-limit", type=float, default=60.0, metavar="S",
                        help="Gurobi time limit of the whole vehicle problem that gives the start columns")
    parser.add_argument("--box", "--box-min", dest="box_min", type=float, default=50.0, metavar="DELTA",
                        help="least half-width of the box on the duals, EUR per shared variable (0: no box)")
    parser.add_argument("--box-rel", type=float, default=0.2, metavar="R",
                        help="the half-width of the box is at least R |center_p| (0: the box of --box only)")
    parser.add_argument("--stall", type=int, default=3, metavar="N",
                        help="rounds without a better L_best after which the box doubles")
    parser.add_argument("--pool", type=int, default=3, metavar="N",
                        help="pool solutions of each group MIP added as columns, besides the best")
    parser.add_argument("--center-from-lp", action=argparse.BooleanOptionalAction, default=True,
                        help="first center of the duals: those of the LP of the copy formulation (--no-center-from-lp: 0)")
    parser.add_argument("--tol", type=float, default=1e-6, help="relative gap (z_master - L_best) / max(1, |z_master|)")
    parser.add_argument("--primal-every", type=int, default=5, metavar="N", help="rounds between the primal steps (0: end only)")
    parser.add_argument("--primal-time-limit", type=float, default=120.0, metavar="S",
                        help="Gurobi time limit of each fixed whole-vehicle problem")
    parser.add_argument("--lp-time-limit", type=float, default=3600.0, metavar="S",
                        help="time limit of the LP of the whole model and of the vehicle LP")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--symmetry-breaking", action="store_true", help="refused: its rows link the vehicles of a class")
    parser.add_argument("--relaxation-rows", action="store_true", help="run option relaxation_rows = true")
    parser.add_argument("--relaxation-set", default=None, metavar="NAMES", help="run option relaxation_row_set")
    parser.add_argument("--v3-offmission", choices=("daily", "max"), default=None, help="run option v3_offmission")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="run option v3_form")
    parser.add_argument("--mean-dynamics", choices=("rows", "removal"), default=None, help="run option mean_dynamics")
    parser.add_argument("--gurobi-param", action="append", default=[], metavar="NAME=VALUE",
                        help="Gurobi parameter NAME to VALUE for the model; repeatable")
    parser.add_argument("--out", metavar="REPORT.md", default=None,
                        help="report file (default: <input stem>_busdec.md beside the input)")
    return parser


def report_lines(args, names, groups, dec, vlp, result):
    """The report as Markdown lines."""
    h, st = result["history"], result["stats"]
    out = ["# Lagrangian decomposition of one vehicle by groups of components", "",
           f"- input: `{args.input}`; vehicle {args.vehicle}; stop reason: {result['reason']}",
           f"- options: time limit {args.time_limit:g} s, group time limit {args.group_time_limit:g} s, start time limit "
           f"{args.start_time_limit:g} s, box min {args.box_min:g}, box rel {args.box_rel:g}, stall {args.stall}, pool {args.pool}, "
           f"center from LP {args.center_from_lp}, tol {args.tol:g}, primal every {args.primal_every}, primal time "
           f"limit {args.primal_time_limit:g} s, threads {args.threads}",
           f"- run options: relaxation_rows {args.relaxation_rows}, relaxation_set {args.relaxation_set}, "
           f"v3_offmission {args.v3_offmission}, v3_form {args.v3_form}, mean_dynamics {args.mean_dynamics}, "
           f"gurobi_param {args.gurobi_param}",
           f"- whole vehicle problem: " + ", ".join(f"{k} {v}" for k, v in dec.full.size().items())
           + f"; shared variables (x, zeta): {dec.n_shared}",
           "", "| group | components | variables | binaries | rows | nonzeros | columns |", "|---|---|---:|---:|---:|---:|---:|"]
    for g, p in enumerate(dec.problems):
        s = p.size()
        out.append(f"| {g + 1} | {', '.join(names[l] for l in groups[g])} | {s['variables']} | {s['binaries']} | {s['rows']} | "
                   f"{s['nonzeros']} | {result['columns'][g]} |")
    out += ["", f"- vehicle LP v^LP at lambda*: {vlp:.10g}",
            f"- start (whole vehicle problem, {result['start']['time']:.1f} s, optimal {result['start']['optimal']}): "
            f"value {result['start']['value']}, bound {result['start']['bound']:.10g}", "",
            "| round | t (s) | z_master | L | L_best | gap | columns per group | group MIP times (s) | optimal | box | "
            "best primal | share closed |", "|" + "---|" * 12]
    for r in h:
        z = "-" if r["z"] != r["z"] else f"{r['z']:.10g}"
        gap = "-" if r["gap"] != r["gap"] else f"{r['gap']:.2e}"
        share = r.get("share", float("nan"))
        out.append(f"| {r['round']} | {r['t']:.1f} | {z} | {r['L']:.10g} | {r['L_best']:.10g} | {gap} | {r['added']} | "
                   f"{[round(t, 1) for t in r['times']]} | {[int(o) for o in r['optimal']]} | "
                   f"{'-' if r['delta'] is None else format(r['delta'], 'g')} | "
                   f"{'-' if r['primal'] is None else format(r['primal'], '.10g')} | "
                   f"{'-' if share != share else format(share, '.2%')} |")
    best = result["best_primal"]
    out += ["", f"- final L_best: {result['L_best']:.10g}; z_master: {result['z_master']:.10g} (artificials "
            f"{result['artificial']:.3g}); best primal value: {best if best is None else format(best, '.10g')}",
            f"- box: least half-width initial {args.box_min:g}, relative {args.box_rel:g}, final least half-width {result['delta']}, largest violation {result['box_violation']:.3g}",
            f"- first center from the LP of the copy formulation: {args.center_from_lp}; its value "
            f"{result.get('copy_lp')}; L at the first center {result['history'][0]['L']:.10g} against v^LP {vlp:.10g} "
            f"(check: {result.get('center_ok')}), copy LP {st.get('center_lp', 0.0):.1f} s",
            f"- share of the gap between v^LP and the best primal value closed by L_best: "
            f"{'-' if result['history'][-1].get('share') != result['history'][-1].get('share') else format(result['history'][-1]['share'], '.2%')}",
            f"- total time {result['time']:.1f} s: master LP {st['master']:.1f} s ({st['master_solves']} solves), group MIPs "
            f"{st['groups']:.1f} s ({st['rounds']} rounds, plus round 0), primal {st['primal']:.1f} s "
            f"({st['primal_solves']} fixed solves), start {st['start']:.1f} s",
            "", f"- vehicle LP / Lagrangian decomposition bound / best schedule: {vlp:.10g} / {result['L_best']:.10g} / "
            f"{best if best is None else format(best, '.10g')}"]
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.symmetry_breaking:
        parser.error("--symmetry-breaking is refused: its rows link the vehicles of a class")
    if args.box_min < 0 or args.box_rel < 0:
        parser.error("--box and --box-rel must be 0 or positive")

    from fleet_management.config import read_input
    from dw_core import split_by_vehicle
    from gap_split import build_model, solve_lp

    data, threads = model_data(args, read_input)
    args.threads = threads
    input_path = Path(args.input).resolve()
    out_path = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_busdec.md")
    print(f"input={input_path} vehicle={args.vehicle} groups={args.groups} threads={threads}", flush=True)

    cfg, ctx = build_model(data)
    names = list(cfg.component_names) or [f"component {l}" for l in range(cfg.L)]
    if not 0 <= args.vehicle < cfg.F:
        raise SystemExit(f"--vehicle: {args.vehicle} is not a vehicle in 0..{cfg.F - 1}")
    groups = parse_groups(args.groups, names)
    split = split_by_vehicle(ctx.model, cfg.F)
    check_groups(groups, names, components_with_variables(split, args.vehicle))

    print("---- LP of the whole model ----", flush=True)
    relaxed = solve_lp(ctx.model, args.lp_time_limit, threads)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    ctx.model.dispose()

    dec = Decomposition(split, args.vehicle, groups, lmbda, threads)
    for g, p in enumerate(dec.problems):
        print(f"group {g + 1}: {[names[l] for l in groups[g]]} {p.size()}", flush=True)
    vlp = dec.full.solve_lp(args.lp_time_limit)
    print(f"vehicle LP v^LP {vlp:.10g}", flush=True)

    opts = Options(time_limit=args.time_limit, group_time_limit=args.group_time_limit,
                   start_time_limit=args.start_time_limit, box=args.box_min, box_rel=args.box_rel, stall=args.stall,
                   pool=args.pool, center_from_lp=args.center_from_lp, lp_time_limit=args.lp_time_limit, tol=args.tol,
                   primal_every=args.primal_every, primal_time_limit=args.primal_time_limit)
    print("---- column generation ----", flush=True)
    result = run(dec, opts, lambda text: print(text, flush=True), vlp)
    result["master"].dispose()
    lines = report_lines(args, names, groups, dec, vlp, result)
    print("\n".join(lines))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"report file  : {out_path}")
    dec.dispose()


if __name__ == "__main__":
    main()
