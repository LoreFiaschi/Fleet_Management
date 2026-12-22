"""Core of a Dantzig-Wolfe decomposition of the fleet model by vehicle (a prototype).

The model is read as it is built (library build_fleet, then Model.update()). Its rows are of two kinds: the coverage
rows demand_{j}_{k} (sum over i of x[i,j,k] = d), the only rows that link two vehicles, and the rows of one vehicle
(assignment, depot, dynamics, replacement, reliability, loop rows). The variables are split by vehicle through the rows
that are not coverage rows. Notation of results/notes/gap_blending_2026-12-22.tex: w_i the variables of vehicle i, X_i
its set with binary values, P_i its LP relaxation, A_i w_i = (x[i,j,k]) the part of w_i in the coverage rows.

  split_by_vehicle(model, F)        the blocks of the model: a Split.
  VehicleProblem(split, i, threads, components=None) the vehicle problem min (c_i - A_i^T lmbda)^T w_i over X_i (MIP)
                                    or P_i (LP); with a set of components, only their variables and rows (a relaxation).
  variable_component(name)          the component of a variable of the model, None for x and zeta, else an error.
  vehicle_classes(split, classes)   the classes of identical vehicles, verified on the blocks.

A vector of a vehicle is a numpy array over the vehicle's variables in the order of Split.blocks[i].var_idx (the
creation order of the full model). The module needs gurobipy only inside VehicleProblem, so the splitting and the
classes load without it (they need a built model, a numpy / scipy copy of it is enough for the tests).
"""
import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

X_NAME = re.compile(r"^x\[(\d+),(\d+),(\d+)\]$")
DEMAND_NAME = re.compile(r"^demand_(\d+)_(\d+)$")
FIRST_INT = re.compile(r"\d+")
INF = 1e100        # bounds at or beyond this are infinite
# Variable families of the model (degradation_model/base.py), by what they belong to: the number of indices of the name
# family[i,...]. Vehicle as a whole: the assignment x[i,j,k] and the mission binary zeta[i,j]. Component l of vehicle i
# (l is the second index): m, r (interventions), mu, v, R, K (tracked quantities), gmu, gv, gR, gK (anchors), z (repair
# cost), n (selector), w (segment binaries, with the segment p), rdeg, rmw, rmv (removed degradation); the starts of the
# repetition ymu_{i}_{l}, ygmu_{i}_{l}, ... are matched by START_NAME.
VEHICLE_FAMILIES = {"x": 3, "zeta": 2}
COMPONENT_FAMILIES = {"m": 3, "r": 3, "mu": 3, "v": 3, "R": 3, "K": 3, "gmu": 3, "gv": 3, "gR": 3, "gK": 3, "z": 3,
                      "n": 3, "w": 4, "rdeg": 3, "rmw": 3, "rmv": 3}
INDEXED_NAME = re.compile(r"^([A-Za-z]+)\[(\d+(?:,\d+)*)\]$")
START_NAME = re.compile(r"^yg?(mu|v|R|K)_(\d+)_(\d+)$")


@dataclass
class VehicleBlock:
    """The variables and rows of one vehicle.

    i: the vehicle; var_idx, row_idx: sorted indices of its variables and of its rows (not coverage rows) in the full
    model; link: dict (j, k) -> index in the full model of x[i,j,k], for each coverage row (j, k) that holds it."""
    i: int
    var_idx: np.ndarray
    row_idx: np.ndarray
    link: dict = field(default_factory=dict)


@dataclass
class Split:
    """The model in block form.

    F; blocks[i] a VehicleBlock; A the matrix of the rows (CSR), c, lb, ub, vtype ("C", "B", "I", ...), names the
    variables' data in the full model's order; sense, rhs, row_names the rows' data; obj_const the objective constant
    (ObjCon); d dict (j, k) -> right-hand side of the coverage row; link_rows dict (j, k) -> index of the coverage
    row; orphan_rows the indices of rows without a variable (counted, assigned to no vehicle)."""
    F: int
    blocks: list
    A: sp.csr_matrix
    c: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    vtype: np.ndarray
    names: list
    sense: np.ndarray
    rhs: np.ndarray
    row_names: list
    obj_const: float
    d: dict
    link_rows: dict
    orphan_rows: list

    def local(self, i, idx):
        """Position in the vector of vehicle i of the variable with index `idx` of the full model."""
        var_idx = self.blocks[i].var_idx
        pos = int(np.searchsorted(var_idx, idx))
        if pos >= len(var_idx) or var_idx[pos] != idx:
            raise KeyError(f"variable {idx} ({self.names[idx]}) is not a variable of vehicle {i}")
        return pos


def _read_model(model):
    """The data of the linear model as numpy / scipy objects; raise if it has quadratic or general constraints."""
    if model.NumQConstrs or model.NumGenConstrs or model.NumSOS or model.NumQNZs:
        raise ValueError("the model has quadratic terms, general constraints or SOS sets: the split by vehicle "
                         "handles linear rows and a linear objective only")
    variables, constrs = model.getVars(), model.getConstrs()
    A = model.getA().tocsr()
    A.sort_indices()
    return dict(A=A,
                c=np.array(model.getAttr("Obj", variables), dtype=float),
                lb=np.array(model.getAttr("LB", variables), dtype=float),
                ub=np.array(model.getAttr("UB", variables), dtype=float),
                vtype=np.array(model.getAttr("VType", variables), dtype="<U1"),
                names=list(model.getAttr("VarName", variables)),
                sense=np.array(model.getAttr("Sense", constrs), dtype="<U1"),
                rhs=np.array(model.getAttr("RHS", constrs), dtype=float),
                row_names=list(model.getAttr("ConstrName", constrs)),
                obj_const=float(model.ObjCon))


def split_by_vehicle(model, F):
    """Split the built model (after model.update()) into the F vehicle blocks and the coverage rows.

    The coverage rows are the rows named demand_{j}_{k}. The blocks are the connected components of the bipartite
    graph of the variables and the other rows, each mapped to the vehicle i of its variables x[i,j,k] (exactly one i,
    else ValueError); a variable in no such row, and every variable of a block without a variable x[i,j,k] (a cell with zero increments and no
    repair or replacement), goes to the vehicle of the first integer of its name (all those of one block must agree). A row that holds
    no variable is listed in orphan_rows. ValueError if the model is not linear, a coverage row holds a variable
    other than x[i,j,k] with coefficient 1, or a vehicle has no variable."""
    return split_arrays(_read_model(model), F)


def split_arrays(data, F):
    """split_by_vehicle on the data of a model as a dict (the keys of _read_model); separate for the tests."""
    A, names, sense, rhs, row_names = data["A"], data["names"], data["sense"], data["rhs"], data["row_names"]
    m, n = A.shape
    is_link = np.array([bool(DEMAND_NAME.match(r)) for r in row_names], dtype=bool)
    link_rows = {}
    for r in np.where(is_link)[0]:
        j, k = (int(t) for t in DEMAND_NAME.match(row_names[r]).groups())
        if sense[r] != "=":
            raise ValueError(f"the coverage row {row_names[r]} is not an equality")
        link_rows[j, k] = int(r)
    d = {key: float(rhs[r]) for key, r in link_rows.items()}

    nl = np.where(~is_link)[0]
    sub = A[nl, :].tocsr()
    sub.eliminate_zeros()
    pattern = sub.copy()
    pattern.data = np.ones_like(pattern.data)
    m_nl = len(nl)
    graph = sp.bmat([[None, pattern.T], [pattern, None]], format="csr")
    _, labels = connected_components(graph, directed=False)
    var_label, row_label = labels[:n], labels[n:]

    x_vehicle = np.full(n, -1, dtype=np.int64)
    for v, name in enumerate(names):
        mt = X_NAME.match(name)
        if mt:
            x_vehicle[v] = int(mt.group(1))
    row_nnz = np.diff(sub.indptr)
    col_nnz = np.diff(sub.tocsc().indptr)
    vehicles_of = {}
    for v in range(n):
        if col_nnz[v] and x_vehicle[v] >= 0:
            vehicles_of.setdefault(var_label[v], set()).add(int(x_vehicle[v]))
    named = {}                                  # component without a variable x[i,j,k]: vehicles of the names' first integers
    for v in range(n):
        if col_nnz[v] and var_label[v] not in vehicles_of:
            found = FIRST_INT.search(names[v])
            if found is None:
                raise ValueError(f"variable {names[v]} is in a block without a variable x[i,j,k] and its name holds "
                                 f"no vehicle index")
            named.setdefault(var_label[v], set()).add(int(found.group()))
    for label, owners in named.items():
        if len(owners) != 1:
            raise ValueError(f"a block of the model without a variable x[i,j,k] has variables of {len(owners)} "
                             f"vehicles ({sorted(owners)}) by the first integer of their names")
    vehicle_of_var = np.full(n, -1, dtype=np.int64)
    for v in range(n):
        if col_nnz[v] == 0:                                     # in no row: the first integer of its name
            found = FIRST_INT.search(names[v])
            if found is None:
                raise ValueError(f"variable {names[v]} is in no row and its name holds no vehicle index")
            vehicle_of_var[v] = int(found.group())
        else:
            owners = vehicles_of.get(var_label[v]) or named.get(var_label[v], set())
            if len(owners) != 1:
                raise ValueError(f"a block of the model (it holds {names[v]}) has {len(owners)} vehicles "
                                 f"({sorted(owners)}): a row that is not a coverage row links vehicles, or the "
                                 f"block has no variable x[i,j,k]")
            vehicle_of_var[v] = next(iter(owners))
    if n and (vehicle_of_var.min() < 0 or vehicle_of_var.max() >= F):
        raise ValueError(f"a variable maps to a vehicle outside 0..{F - 1}")

    row_vehicle = np.full(m, -1, dtype=np.int64)
    orphan = []
    comp_vehicle = {int(label): int(vehicle_of_var[v]) for v, label in enumerate(var_label)}
    for a, r in enumerate(nl):
        if row_nnz[a] == 0:
            orphan.append(int(r))
        else:
            row_vehicle[r] = comp_vehicle[int(row_label[a])]

    link = [dict() for _ in range(F)]
    for (j, k), r in link_rows.items():
        start, stop = A.indptr[r], A.indptr[r + 1]
        for v, coef in zip(A.indices[start:stop], A.data[start:stop]):
            mt = X_NAME.match(names[v])
            if not mt or (int(mt.group(2)), int(mt.group(3))) != (j, k):
                raise ValueError(f"the coverage row {row_names[r]} holds {names[v]}, not an x[i,{j},{k}]")
            if abs(coef - 1.0) > 1e-12:
                raise ValueError(f"the coefficient of {names[v]} in {row_names[r]} is {coef}, not 1")
            i = int(mt.group(1))
            if i >= F or vehicle_of_var[v] != i or (j, k) in link[i]:
                raise ValueError(f"{names[v]} in {row_names[r]} is out of range or repeated")
            link[i][j, k] = int(v)

    blocks = []
    for i in range(F):
        var_idx = np.where(vehicle_of_var == i)[0]
        if len(var_idx) == 0:
            raise ValueError(f"vehicle {i} has no variable")
        blocks.append(VehicleBlock(i, var_idx, np.where(row_vehicle == i)[0], link[i]))
    return Split(F, blocks, A, data["c"], data["lb"], data["ub"], data["vtype"], names, sense, rhs, row_names,
                 data["obj_const"], d, link_rows, orphan)


def _gurobi():
    import gurobipy as gp
    return gp


def variable_component(name):
    """The component l of the variable `name` of the full model, or None for a variable of the vehicle as a whole
    (x[i,j,k], zeta[i,j]). ValueError for a name of a family that is not listed (a new family must be mapped)."""
    mt = INDEXED_NAME.match(name)
    if mt:
        family, idx = mt.group(1), [int(t) for t in mt.group(2).split(",")]
        if family in VEHICLE_FAMILIES and len(idx) == VEHICLE_FAMILIES[family]:
            return None
        if family in COMPONENT_FAMILIES and len(idx) == COMPONENT_FAMILIES[family]:
            return idx[1]
    mt = START_NAME.match(name)
    if mt:
        return int(mt.group(3))
    raise ValueError(f"variable {name}: its family is not mapped to a component or to the vehicle (dw_core.py)")


class VehicleProblem:
    """The vehicle problem of vehicle i: two Gurobi models built from the submatrix of its rows and variables, a MIP
    with the original types and its LP relaxation (built when first used), with the objective c_i - A_i^T lmbda.

    components: None for the whole vehicle; else a set of component indices: the problem keeps the variables of the
    vehicle as a whole (x, zeta) and those of these components, drops the other variables and every row that holds a
    dropped variable, and keeps the costs of the kept variables. It is a relaxation of the whole vehicle problem when the
    dropped variables have non-negative costs. ValueError if a row holds a kept and a dropped component variable (the
    components are then linked by more than x and zeta). The vectors (set_fixings, column, solutions) are over the kept
    variables: var_idx (indices in the full model), names, vtype; row_idx the kept rows."""

    def __init__(self, split, i, threads=1, env=None, components=None, name_rows=False, drop_rows=None):
        self.split, self.i, self.threads, self.env = split, i, int(threads), env
        block = split.blocks[i]
        self.block = block
        self.components = None if components is None else {int(l) for l in components}
        self.name_rows = bool(name_rows)
        var_idx, row_idx = block.var_idx, block.row_idx
        if drop_rows:                                           # rows whose name starts with one of these prefixes
            prefixes = tuple(drop_rows)
            row_idx = row_idx[np.array([not split.row_names[r].startswith(prefixes) for r in row_idx], dtype=bool)]
        A = split.A[row_idx][:, var_idx].tocsr()
        if self.components is not None:
            comp_of = [variable_component(split.names[v]) for v in var_idx]
            keep = np.array([c is None or c in self.components for c in comp_of], dtype=bool)
            kept_comp = np.array([c is not None and c in self.components for c in comp_of], dtype=bool)
            pattern = abs(A)
            pattern.eliminate_zeros()
            pattern.data = np.ones_like(pattern.data)
            has_dropped = np.asarray(pattern @ (~keep).astype(float)).ravel() > 0
            has_kept = np.asarray(pattern @ kept_comp.astype(float)).ravel() > 0
            bad = np.where(has_dropped & has_kept)[0]
            if len(bad):
                raise ValueError(f"vehicle {i}: the row {split.row_names[row_idx[bad[0]]]} holds a kept and a dropped "
                                 f"component variable ({len(bad)} such rows): the components are linked by more than "
                                 f"the variables of the vehicle")
            keep_row = ~has_dropped
            A = A[keep_row][:, keep].tocsr()
            var_idx, row_idx = var_idx[keep], row_idx[keep_row]
        self.var_idx, self.row_idx = var_idx, row_idx
        self.names = [split.names[v] for v in var_idx]
        self.A = A
        self.c = split.c[var_idx].copy()                        # original costs c_i
        self.lb, self.ub = split.lb[var_idx], split.ub[var_idx]                 # the bounds of the model
        self.cur_lb, self.cur_ub = self.lb.copy(), self.ub.copy()               # the bounds in use (with fixings)
        self.fixings = {}
        self.vtype = split.vtype[var_idx]
        self.sense, self.rhs = split.sense[row_idx], split.rhs[row_idx]
        self.link_local = {key: self.local(idx) for key, idx in block.link.items()}
        self.obj = self.c.copy()                                # the current objective
        self._models = {}

    def local(self, idx):
        """Position in the vector of this problem of the variable with index `idx` of the full model (KeyError if it
        is not one of the kept variables of the vehicle)."""
        pos = int(np.searchsorted(self.var_idx, idx))
        if pos >= len(self.var_idx) or self.var_idx[pos] != idx:
            raise KeyError(f"variable {idx} ({self.split.names[idx]}) is not a kept variable of vehicle {self.i}")
        return pos

    def size(self):
        """Counts of the problem: dict variables, binaries (types B), integers (types B and I), rows, nonzeros."""
        return {"variables": len(self.var_idx), "binaries": int(np.sum(self.vtype == "B")),
                "integers": int(np.sum((self.vtype == "B") | (self.vtype == "I"))), "rows": len(self.row_idx),
                "nonzeros": int(self.A.nnz)}

    def _build(self, integral):
        gp = _gurobi()
        md = gp.Model(f"vehicle_{self.i}{'' if integral else '_lp'}", env=self.env)
        md.Params.OutputFlag = 0
        md.Params.Threads = self.threads
        x = md.addMVar(len(self.c), lb=self.cur_lb, ub=self.cur_ub, obj=self.obj, vtype=gp.GRB.CONTINUOUS)
        if integral:
            md.update()
            md.setAttr("VType", md.getVars(), [str(t) for t in self.vtype])
        order = []
        for s in "<>=":
            idx = np.where(self.sense == s)[0]
            if len(idx):
                md.addMConstr(self.A[idx], x, s, self.rhs[idx])
                order.extend(idx.tolist())
        md.update()
        if self.name_rows:                                      # the names of the full model's rows
            md.setAttr("ConstrName", md.getConstrs(), [self.split.row_names[self.row_idx[a]] for a in order])
            md.update()
        self._models[integral] = (md, x)
        return md, x

    def _model(self, integral):
        return self._models[integral] if integral in self._models else self._build(integral)

    def set_fixings(self, fixings):
        """Fix local variables: dict position in the vehicle's vector -> value (0 or 1 for a binary). The bounds of every
        other variable are those of the model, so a call replaces the earlier fixings; {} restores all the bounds."""
        lb, ub = self.lb.copy(), self.ub.copy()
        for pos, value in fixings.items():
            lb[int(pos)] = ub[int(pos)] = float(value)
        self.cur_lb, self.cur_ub, self.fixings = lb, ub, dict(fixings)
        for md, x in self._models.values():
            x.setAttr("LB", lb)
            x.setAttr("UB", ub)
            md.update()

    def set_prices(self, lmbda, extra=None):
        """The objective c_i - sum_{j,k} lmbda[j,k] x[i,j,k] + sum extra[v] w_v.

        lmbda: dict (j, k) -> price, or an array indexed [j - 1, k]; extra: dict variable index of the full model ->
        added cost (the branching rows of a master problem); None for no extra cost."""
        obj = self.c.copy()
        for (j, k), loc in self.link_local.items():
            obj[loc] -= float(lmbda[j, k]) if isinstance(lmbda, dict) else float(lmbda[j - 1][k])
        for idx, cost in (extra or {}).items():
            obj[self.local(idx)] += float(cost)
        self.obj = obj
        for md, x in self._models.values():
            x.setAttr("Obj", obj)
            md.update()

    def solve_lp(self, time_limit):
        """Solve the LP relaxation, return its value v_i^LP; the vector is kept in self.lp_vector."""
        gp = _gurobi()
        md, x = self._model(False)
        md.Params.TimeLimit = float(time_limit)
        md.optimize()
        if md.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"vehicle {self.i}: the LP is not solved to optimality (status {md.Status})")
        self.lp_vector = np.array(x.X)
        return float(md.ObjVal)

    def solve_mip(self, time_limit, mip_gap, pool=0):
        """Solve the MIP. Returns a dict: status (Gurobi code), optimal (bool), ObjVal (None without a solution),
        ObjBound (a valid lower bound), runtime, node_count, sol_count and solutions: the vectors of the best
        solution, then up to `pool` other solutions of the pool (the solutions found during the search)."""
        gp = _gurobi()
        md, x = self._model(True)
        md.Params.TimeLimit = float(time_limit)
        md.Params.MIPGap = float(mip_gap)
        md.Params.PoolSolutions = max(1, int(pool) + 1)
        md.optimize()
        out = {"status": int(md.Status), "optimal": md.Status == gp.GRB.OPTIMAL, "runtime": float(md.Runtime),
               "node_count": float(md.NodeCount), "sol_count": int(md.SolCount), "ObjVal": None,
               "ObjBound": float("inf") if md.Status == gp.GRB.INFEASIBLE else float(md.ObjBound),
               "solutions": []}
        if md.SolCount:
            out["ObjVal"] = float(md.ObjVal)
            out["solutions"].append(np.array(x.X))
            for number in range(1, min(md.SolCount, int(pool) + 1)):
                md.Params.SolutionNumber = number
                vec = np.array(x.Xn)
                if not any(np.array_equal(vec, other) for other in out["solutions"]):
                    out["solutions"].append(vec)
        return out

    def column(self, vector):
        """The column of a vehicle schedule: dict with cost (c_i . w, the original costs, no prices), coverage (the
        set of (j, k) with x[i,j,k] above 1/2), ones (sorted indices, in the full model, of the integer variables
        above 1/2), var_index (indices in the full model of all the variables of the vehicle) and values (the vector,
        aligned with var_index)."""
        vector = np.asarray(vector, dtype=float)
        coverage = {key for key, loc in self.link_local.items() if vector[loc] > 0.5}
        ones = self.var_idx[(self.vtype != "C") & (vector > 0.5)]
        return {"cost": float(self.c @ vector), "coverage": coverage, "ones": ones.tolist(),
                "var_index": self.var_idx, "values": vector}

    def dispose(self):
        """Free the Gurobi models."""
        for md, _ in self._models.values():
            md.dispose()
        self._models = {}


def _signature(split, i):
    """Bytes that are equal for two vehicles exactly when their blocks are equal (submatrix, costs, bounds, types,
    senses, right-hand sides, positions of the coverage variables), in creation order."""
    block = split.blocks[i]
    A = split.A[block.row_idx][:, block.var_idx].tocsr()
    A.sort_indices()
    parts = [A.shape, A.indptr.tobytes(), A.indices.tobytes(), A.data.tobytes(),
             split.c[block.var_idx].tobytes(), split.lb[block.var_idx].tobytes(), split.ub[block.var_idx].tobytes(),
             split.vtype[block.var_idx].tobytes(), split.sense[block.row_idx].tobytes(),
             split.rhs[block.row_idx].tobytes(),
             tuple(sorted((key, split.local(i, idx)) for key, idx in block.link.items()))]
    return tuple(parts)


def vehicle_classes(split, classes):
    """The classes of identical vehicles, verified: `classes` are lists of vehicle indices (cfg.symmetry_classes); a
    class whose blocks differ is split into groups of equal blocks, and every vehicle outside the classes is a class
    of its own. Returns the list of classes, each a sorted list, ordered by the first vehicle."""
    result, seen = [], set()
    for members in classes:
        groups = {}
        for i in sorted(members):
            groups.setdefault(_signature(split, i), []).append(i)
            seen.add(i)
        result.extend(groups.values())
    result.extend([i] for i in range(split.F) if i not in seen)
    return sorted((sorted(c) for c in result), key=lambda c: c[0])
