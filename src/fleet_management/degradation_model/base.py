"""
Shared Gurobi model layer for fleet management (model-agnostic skeleton).

This module owns what does **not** depend on the degradation model of a cell:

* the context ``FleetModel`` (sizes, shared variables, per-cell arrays, increment
  accessor, run options) and the cell-builder registry;
* the fleet rows (assignment, depot day, damage penalty) and the objective;
* the helpers that the cell builders call: variables in ``prepare``, and in
  ``add_cell`` the dynamics, replacement, anchor, loop, repair-cost and
  reliability rows;
* the result extraction, the cost report and the reports of ``solve_mixed``.

A degradation model plugs in through a ``CellBuilder`` registered under its name,
in the module ``fleet_management.degradation_model.<name>``, with the hooks
``prepare(ctx, cfg, cells, opts)``, ``add_cell(ctx, i, l)`` and the optional
``extract(ctx, cfg, out)``. ``build_fleet`` follows the building order of the
spec: model, options and shared variables; ``prepare`` of each model in
alphabetical order; objective and the rows that do not depend on the model;
``add_cell`` of every cell, ``i`` outer and ``l`` inner.

The dynamics have two encodings, chosen per cell: ``bigm`` (one-sided big-M rows)
and ``indicator`` (a selector ``n`` and Gurobi indicator constraints). At binary
points both have the same feasible set.

`base` must not import the model modules at import time (they import `base`);
``build_fleet`` imports them lazily so that their registration happens.

Cycles (spec, "Cycles of a Cell"). A cell with ``C = cycles > 1`` has a virtual day axis
``0 .. H1 + C H2 - 1`` (``ctx.Tv(i, l)``): the virtual day ``H1 + (c - 1) H2 + h`` is day
``H1 + h`` of cycle ``c``. The state, anchor, ``x^r``, ``n``, ``w`` and ``z`` variables of the
cell have one key per virtual day; the assignment ``x``, the repair ``x^m``, the depot
binary and the increments are those of the real day ``ctx.vday(k)``. The ordinary chain of
rows over the virtual axis gives the chaining of the cycles. A cell with ``C = 1`` has
``Tv = T`` and the model of the other sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import math
import time
from typing import Dict, Optional, Protocol

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from fleet_management.config import base_range, off_profile, symmetry_relabel


# ===========================================================================
# Shared context
# ===========================================================================
TRACKED_QUANTITIES = ("mu", "v", "R", "K")   # mean, variance, Hoeffding R, Chernoff K


def phase_day(k: int, H1: int, H2: int, has_transitory: bool) -> tuple[bool, int]:
    """Phase lookup of day index ``k`` (spec day ``k + 1``), Eq. c_phase.

    Returns ``(use_transitory, h)``: whether the transitory profile is read, and
    the index ``h`` on the day axis of the profile that is read.
    """
    if k < H1:
        return (True, k) if has_transitory else (False, k % H2)
    return (False, (k - H1) % H2)


@dataclass
class FleetModel:
    """Everything the per-cell builders need, built once and passed around.

    The shared variables, the per-cell arrays read from ``cfg``, the increment
    accessor and the run options are filled by ``build_context``. The state
    variables, anchors, selectors and segment binaries of the model-specific
    quantities are filled by the helpers that a builder's ``prepare`` calls.
    """
    # --- structure ---
    model: gp.Model
    F: int; H1: int; H2: int; M: int; L: int; T: int
    # --- shared decision variables ---
    x: gp.tupledict                        # assignment (F, M+1, T); j = 0 depot
    m_rep: gp.tupledict                    # repair x^m, keys (i, l, k) of the cells with allow_repair
    r_rep: Optional[gp.tupledict]          # replacement x^r, cells with allow_replacement; None if no cell
    mu_var: gp.tupledict                   # shared mean (F, L, T), [0, tau]
    z_var: gp.tupledict                    # removed damage z, cells with C_R > 0
    u_var: Optional[gp.Var]                # damage penalty u, None if C_D == 0
    # --- per-cell (F, L) selectors ---
    model_of: np.ndarray                   # cfg.model
    repair_of: np.ndarray                  # cfg.repair_model
    bound_of: np.ndarray                   # cfg.bound_method
    impl_of: np.ndarray                    # cfg.reliability_impl
    encoding_of: np.ndarray                # cfg.encoding
    # --- per-cell (F, L) parameters ---
    tau: np.ndarray                        # threshold
    eps: np.ndarray                        # cfg.epsilon
    rho: np.ndarray                        # repair efficiency
    tangent_ref: np.ndarray                # tangent point, as a fraction of tau
    initial: Dict[str, np.ndarray]         # q -> mu_0, v_0, R_0, cgf_0
    replacement: Dict[str, np.ndarray]     # q -> replacement_mu, replacement_v, R_new, cgf_new
    anchor_start: Dict[str, np.ndarray]    # q -> anchor_mu_0, anchor_v_0, anchor_R_0, anchor_K_0
    state_range: Dict[str, np.ndarray]     # q -> natural range M_s (range_mu, ...)
    # --- options and profiles ---
    allow_replacement: np.ndarray          # (F, L) bool, cfg.allow_replacement
    allow_repair: np.ndarray               # (F, L) bool, cfg.allow_repair
    eligible: np.ndarray                   # (F, M) bool, cfg.eligible
    off: Dict[str, np.ndarray]             # key -> (F, L, T), off-mission profile after the phase lookup
    pwl_points: int
    opts: dict                             # the run options
    profiles: dict                         # key -> (operating, transitory or None)
    d: np.ndarray                          # vehicles per mission and day (M, T), cfg.d
    cycles: Optional[np.ndarray] = None    # (F, L) int64, cycles C_il of each cell; None means 1
    symmetry_classes: list = field(default_factory=list)   # classes of identical vehicles (cfg)
    base_range: Dict[str, np.ndarray] = field(default_factory=dict)   # q -> S_s = M_s minus the off-mission increment
    # --- filled by the helpers of the builders' prepare hooks ---
    state_vars: dict = field(default_factory=dict)    # q -> {(i, l, k): Var}
    anchor_vars: dict = field(default_factory=dict)   # q -> {(i, l, k): Var}, ard1 cells
    start_vars: dict = field(default_factory=dict)    # q -> {(i, l): Var}, start of the repetition y^s
    start_anchor_vars: dict = field(default_factory=dict)   # q -> {(i, l): Var}, y^{g,s}, ard1 cells
    nb: dict = field(default_factory=dict)            # (i, l, k) -> selector n
    pwl_w: dict = field(default_factory=dict)         # (i, l, k, p) -> segment binary w
    # free-form per-model storage
    extras: dict = field(default_factory=dict)

    # --- helpers ---
    def C(self, i: int, l: int) -> int:
        """Number of cycles ``C_il`` of the cell (1 if the context has no ``cycles``)."""
        return 1 if self.cycles is None else int(self.cycles[i, l])

    def Tv(self, i: int, l: int) -> int:
        """Length ``H1 + C H2`` of the virtual day axis of the cell (``T`` if ``C = 1``)."""
        return self.T + (self.C(i, l) - 1) * self.H2

    def vday(self, k: int) -> int:
        """Real day of the virtual day ``k``: ``k`` below ``T``, else the operating day it repeats."""
        return k if k < self.T else self.H1 + (k - self.H1) % self.H2

    def cday(self, c: int, k: int) -> int:
        """Virtual day of cycle ``c`` (0-based) of the real day ``k``; the transitory days have one copy."""
        return k if (c == 0 or k < self.H1) else k + c * self.H2

    def cells_of(self, model_name: str):
        """All (i, l) cells whose degradation model is ``model_name``."""
        return [(i, l) for i in range(self.F) for l in range(self.L)
                if str(self.model_of[i, l]) == model_name]

    def all_cells(self):
        return [(i, l) for i in range(self.F) for l in range(self.L)]

    def increment(self, key: str, i: int, j: int, l: int, k: int) -> float:
        """Increment of profile ``key`` for vehicle ``i``, activity ``j``,
        component ``l`` and day index ``k``, after the phase lookup (Eq. c_phase).

        ``j = 0`` is the depot and adds no increment; mission ``j`` is read at
        position ``j - 1`` of the profile.
        """
        if j == 0:
            return 0.0
        try:
            operating, transitory = self.profiles[key]
        except KeyError:
            raise KeyError(f"profile {key!r} is not in the input") from None
        use_transitory, h = phase_day(k, self.H1, self.H2, transitory is not None)
        source = transitory if use_transitory else operating
        return float(source[i, l, j - 1, h])

    def off_increment(self, key: str, i: int, l: int, k: int) -> float:
        """Off-mission value of ``key`` (``mu``, ``v``, ``support`` or ``cgf``) of cell
        ``(i, l)`` on day index ``k``, after the phase lookup (spec, "Increment Profiles and
        the Phase Lookup"); 0 where the input gives none.
        """
        try:
            return float(self.off[key][i, l, self.vday(k)])
        except KeyError:
            raise KeyError(f"off-mission profile {key!r} is not one of {tuple(self.off)}") from None

    def xm(self, i: int, l: int, k: int):
        """The repair binary ``x^m`` of the cell on day index ``k``; 0.0 where it is not built."""
        k = self.vday(k)                            # x^m is shared by the cycles
        return self.m_rep[i, l, k] if (i, l, k) in self.m_rep else 0.0

    def xr(self, i: int, l: int, k: int):
        """The replacement binary ``x^r`` of the cell on day index ``k``; 0.0 where it is not built."""
        if self.r_rep is None or (i, l, k) not in self.r_rep:
            return 0.0
        return self.r_rep[i, l, k]


# ===========================================================================
# Cell-builder registry
# ===========================================================================
class CellBuilder(Protocol):
    """Interface a degradation model implements to plug into the shared model.

    ``prepare`` and ``add_cell`` are required. A builder may also define
    ``extract(ctx, cfg, out)``, which ``solve_mixed`` calls after the shared
    extraction to add model-specific entries to the result ``out``; it must
    accept ``out["x"] is None`` (no solution).
    """

    name: str

    def prepare(self, ctx: FleetModel, cfg, cells, opts: dict) -> None:
        """Create this model's auxiliary variables / per-cell arrays for ``cells``."""
        ...

    def add_cell(self, ctx: FleetModel, i: int, l: int) -> None:
        """Add the constraints of one (vehicle, component) cell."""
        ...


CELL_BUILDERS: Dict[str, CellBuilder] = {}


def register_cell_builder(name: str, builder) -> None:
    """Register a degradation model's cell builder under ``name``."""
    CELL_BUILDERS[name] = builder


def get_cell_builder(name: str):
    try:
        return CELL_BUILDERS[name]
    except KeyError:
        raise NotImplementedError(
            f"degradation model {name!r} has no cell builder registered; "
            f"available: {tuple(CELL_BUILDERS)}."
        )


def dispatch_cell(ctx: FleetModel, i: int, l: int) -> None:
    """Route one cell to its model's builder."""
    get_cell_builder(str(ctx.model_of[i, l])).add_cell(ctx, i, l)


# ===========================================================================
# Run options and solver settings
# ===========================================================================
def resolve_run_options(cfg) -> dict:
    """The run options of the spec ("Run Options"), defaults filled by ``load_config``."""
    return dict(cfg.options)


def cost_days(objective_mode: str, H1: int, T: int) -> range:
    """Day indices whose cost enters the objective and carry a ``z`` variable.

    The transitory days are left out in the mode ``operating_average``.
    """
    return range(H1, T) if objective_mode == "operating_average" else range(T)


def apply_performance_params(model, time_limit, mip_gap, fast, extra) -> None:
    """Presolve / heuristics tuning; everything is overridable via gurobi_params."""
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)
    if fast:
        model.Params.MIPFocus = 1
        model.Params.Heuristics = 0.5
        model.Params.ImproveStartGap = 0.5
        if time_limit is not None:
            model.Params.NoRelHeurTime = max(2.0, 0.15 * float(time_limit))
    if extra:
        for key, val in extra.items():
            model.setParam(key, val)


def _part_index(position: int, count: int, parts: int) -> int:
    """Part (1, ..., parts) of the 0-based ``position`` among ``count``: consecutive blocks of near-equal size."""
    return position * parts // count + 1


def apply_search_controls(ctx: FleetModel) -> dict:
    """Set ``BranchPriority`` and ``Partition`` of the variables and ``PartitionPlace`` (spec "Search Controls").

    Reads ``branch_priority``, ``partition``, ``partition_parts``, ``vehicle_groups`` and
    ``partition_place`` of ``ctx.opts``; with all of them absent nothing is set. The binaries come
    from the variable dictionaries of the context: replacement ``x^r`` and ``x^{r,c}`` (``r_rep``),
    repair ``x^m`` (``m_rep``), depot ``x_{i0k}``, mission ``x_{ijk}``, ``j >= 1``, and "other"
    (``nb``, ``pwl_w``). A binary of a virtual day belongs to the part of its real day
    (``ctx.vday``). Every continuous variable gets the partition 0. Returns the counts set.
    """
    opts, md = ctx.opts, ctx.model
    priority = opts.get("branch_priority")
    mode = opts.get("partition") or "none"
    place = opts.get("partition_place")
    report = {"branch_priority": 0, "partition": 0}

    binaries = []                       # (family, variable, vehicle, real day)
    for (i, j, k), var in ctx.x.items():
        binaries.append(("depot" if j == 0 else "mission", var, i, k))
    for family, table in (("repair", ctx.m_rep), ("replacement", ctx.r_rep),
                          ("other", ctx.nb), ("other", ctx.pwl_w)):
        for key, var in (table or {}).items():
            binaries.append((family, var, key[0], ctx.vday(key[2])))

    if priority is not None:
        for family, var, _, _ in binaries:
            var.BranchPriority = int(priority.get(family, 0))
            report["branch_priority"] += 1

    if mode != "none":
        parts = int(opts["partition_parts"])
        if mode == "vehicles":
            groups = opts.get("vehicle_groups")
            if groups is not None:
                group_of = {vehicle: p + 1 for p, group in enumerate(groups) for vehicle in group}
                part_of = lambda i, k: group_of.get(i, -1)
            else:
                part_of = lambda i, k: _part_index(i, ctx.F, parts)
        else:
            part_of = lambda i, k: _part_index(k, ctx.T, parts)
        for _, var, i, k in binaries:
            var.Partition = part_of(i, k)
            report["partition"] += 1
        for var in md.getVars():
            if var.VType == GRB.CONTINUOUS:
                var.Partition = 0
                report["partition"] += 1

    if place is not None:
        md.Params.PartitionPlace = int(place)
    return report


def _make_progress_callback(interval_seconds: float):
    """Return a lightweight Gurobi callback recording primal/dual progress."""
    interval = float(interval_seconds)

    def callback(model, where):
        if where != GRB.Callback.MIP:
            return
        try:
            runtime = float(model.cbGet(GRB.Callback.RUNTIME))
            incumbent_raw = float(model.cbGet(GRB.Callback.MIP_OBJBST))
            bound_raw = float(model.cbGet(GRB.Callback.MIP_OBJBND))
            nodes = float(model.cbGet(GRB.Callback.MIP_NODCNT))
            solutions = int(model.cbGet(GRB.Callback.MIP_SOLCNT))
        except gp.GurobiError:
            return

        incumbent = (
            None if abs(incumbent_raw) >= 0.5 * GRB.INFINITY else finite_or_none(incumbent_raw)
        )
        bound = None if abs(bound_raw) >= 0.5 * GRB.INFINITY else finite_or_none(bound_raw)
        gap = None
        if incumbent is not None and bound is not None:
            gap = finite_or_none(abs(incumbent - bound) / max(abs(incumbent), 1e-10))

        records = model._optimization_progress
        last_time = model._optimization_progress_last_time
        last_solutions = model._optimization_progress_last_solutions
        if (
            not records
            or runtime - last_time >= interval
            or solutions != last_solutions
        ):
            records.append({
                "runtime_seconds": runtime,
                "incumbent": incumbent,
                "best_bound": bound,
                "relative_gap": gap,
                "nodes": nodes,
                "solutions": solutions,
            })
            model._optimization_progress_last_time = runtime
            model._optimization_progress_last_solutions = solutions

    return callback


def _initialize_progress(model, interval_seconds: float):
    model._optimization_progress = []
    model._optimization_progress_last_time = -math.inf
    model._optimization_progress_last_solutions = -1
    return _make_progress_callback(interval_seconds)


def _append_final_progress(model) -> None:
    """Ensure the saved trajectory contains the final solver state."""
    incumbent = finite_or_none(model.ObjVal) if int(model.SolCount) > 0 else None
    try:
        bound = finite_or_none(model.ObjBound)
    except (AttributeError, gp.GurobiError):
        bound = None
    try:
        gap = finite_or_none(model.MIPGap) if int(model.SolCount) > 0 else None
    except (AttributeError, gp.GurobiError):
        gap = None
    record = {
        "runtime_seconds": float(model.Runtime),
        "incumbent": incumbent,
        "best_bound": bound,
        "relative_gap": gap,
        "nodes": float(model.NodeCount),
        "solutions": int(model.SolCount),
    }
    records = model._optimization_progress
    if not records or abs(records[-1]["runtime_seconds"] - record["runtime_seconds"]) > 1e-9:
        records.append(record)
    else:
        records[-1] = record


WARM_START_MODES = ("start", "hint", "both")


def _check_warm_start_mode(mode) -> None:
    """``ValueError`` unless ``mode`` is in ``WARM_START_MODES`` (spec, "Interface and Reports")."""
    if mode not in WARM_START_MODES:
        raise ValueError(f"warm_start_mode must be 'start', 'hint' or 'both'; got {mode!r}.")


def _source_horizon(source: dict) -> tuple[int, int]:
    """``H1`` and ``H2`` of a warm-start source: integers >= 1, else ``ValueError``.

    A number with zero fractional part, such as ``3.0``, is accepted; ``2.7`` and a flag
    are not (the rule of the integer input keys).
    """
    values = []
    for key in ("H1", "H2"):
        value = source.get(key)
        integral = (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value)
            and float(value).is_integer()
            and value >= 1
        )
        if not integral:
            raise ValueError(
                "a warm-start source must carry the integers 'H1' and 'H2' (both >= 1); "
                f"got {key}={value!r}."
            )
        values.append(int(value))
    return values[0], values[1]


def _check_completion_time_limit(source: dict) -> None:
    """``ValueError`` if ``completion_time_limit`` is present but not a finite number >= 0.

    Spec, "Interface and Reports" (invalid source). ``null`` and a flag are invalid.
    """
    if "completion_time_limit" not in source:
        return
    value = source["completion_time_limit"]
    valid = (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(value)
        and value >= 0
    )
    if not valid:
        raise ValueError(
            "'completion_time_limit' of a warm-start source must be a finite number >= 0; "
            f"got {value!r}."
        )


def finite_or_none(value) -> float | None:
    """``float(value)``, or ``None`` if it is ``inf``, ``-inf`` or ``NaN`` ("if available")."""
    value = float(value)
    return value if math.isfinite(value) else None


def warm_start_day(k: int, H1: int, source_H1: int, source_H2: int) -> int:
    """Source day (0-based) whose values day ``k`` takes (spec, "Day Mapping", Eq. d_daymap).

    The initialization days keep their index while both horizons have them. Every
    later day repeats the operating days of the source cyclically.
    """
    if k < min(H1, source_H1):
        return k
    return source_H1 + max(0, k - H1) % source_H2


def apply_binary_warm_start(ctx: FleetModel, source: dict | None, mode: str = "start") -> dict:
    """Map a source onto the horizon of the model as values of the binary variables.

    Spec, "Interface and Reports", "Day Mapping" and "Start, Hints and Completion".
    ``source`` carries ``x`` ``(F', M'+1, T')``, the integers ``H1`` and ``H2`` with
    ``T' = H1 + H2``, and may carry ``m`` and ``r`` ``(F', L', T')``. Day ``k`` takes
    the values of the source day ``warm_start_day`` (Eq. d_daymap), rounded to the
    nearest integer, for the indices that the source and the model both have. The
    mode ``"start"`` sets ``Start``, ``"hint"`` sets ``VarHintVal`` and ``"both"``
    sets both. ``x`` takes the value of ``x'``; ``x^m`` that of ``m'`` (``0`` if the
    source has no ``m``); ``x^r`` that of ``r'``. The selector ``n`` takes
    ``max(0, 1 - x^m - x^r)``, or ``0`` if one of them is ``1``. A source without ``x``
    has no effect. Gurobi reconstructs the continuous variables.

    At a cell with ``C > 1`` the copy ``x^{r,c}`` of an operating day (a virtual day) reads
    ``r_cycles`` ``(F', L', C', H2')`` of the source, at its cycle ``c`` and the source day
    of Eq. d_daymap, where the source has the cycle ``c`` and a value; otherwise it is not
    started. The binary ``x^r`` of the real days (cycle 1) reads ``r``. A source without
    ``r_cycles`` starts the cycles ``2, ..., C`` of no cell.

    Returns the report ``warm_start`` without ``completion``: ``applied``, ``values``
    (the variables that got a value), ``mode`` and ``source_horizon``. Raises
    ``ValueError`` for an unknown mode, for ``H1`` or ``H2`` that are not integers >= 1,
    and for ``x``, ``m`` or ``r`` whose shape is not three axes with ``T'`` days.
    """
    _check_warm_start_mode(mode)
    symmetric = bool((getattr(ctx, "opts", None) or {}).get("symmetry_breaking", False))
    if not source or source.get("x") is None:
        report = {"applied": False, "values": 0, "mode": None, "source_horizon": None}
        if symmetric:
            report["symmetry_relabelled"] = 0
        return report
    H1_src, H2_src = _source_horizon(source)
    _check_completion_time_limit(source)
    T_src = H1_src + H2_src
    x_src = np.asarray(source["x"], dtype=float)
    if x_src.ndim != 3 or x_src.shape[2] != T_src:
        raise ValueError(
            f"'x' of a warm-start source must have the shape (F', M'+1, {T_src}); "
            f"got {x_src.shape}."
        )
    relabelled = 0
    if symmetric:                       # spec, "Start, Hints and Completion"
        days = [warm_start_day(k, ctx.H1, H1_src, H2_src) for k in range(ctx.T)]
        source, relabelled = symmetry_relabel(source, ctx.symmetry_classes, days)
        x_src = np.asarray(source["x"], dtype=float)
    m_src = None if source.get("m") is None else np.asarray(source["m"], dtype=float)
    r_src = None if source.get("r") is None else np.asarray(source["r"], dtype=float)
    for key, array in (("m", m_src), ("r", r_src)):
        if array is not None and (array.ndim != 3 or array.shape[2] != T_src):
            raise ValueError(
                f"'{key}' of a warm-start source must have the shape (F', L', {T_src}); "
                f"got {array.shape}."
            )
    rc_src = (None if source.get("r_cycles") is None
              else np.asarray(source["r_cycles"], dtype=float))
    if rc_src is not None and (rc_src.ndim != 4 or rc_src.shape[3] != H2_src):
        raise ValueError(
            f"'r_cycles' of a warm-start source must have the shape (F', L', C', {H2_src}); "
            f"got {rc_src.shape}."
        )

    def set_value(var, value: float) -> None:
        if mode in ("start", "both"):
            var.Start = value
        if mode in ("hint", "both"):
            var.VarHintVal = value

    values = 0
    for k in range(ctx.T):
        day = warm_start_day(k, ctx.H1, H1_src, H2_src)
        for i in range(min(ctx.F, x_src.shape[0])):
            for j in range(min(ctx.M + 1, x_src.shape[1])):
                set_value(ctx.x[i, j, k], float(round(x_src[i, j, day])))
                values += 1
            for l in range(ctx.L):
                if m_src is None:
                    m_value = 0.0
                elif i < m_src.shape[0] and l < m_src.shape[1]:
                    m_value = float(round(m_src[i, l, day]))
                else:
                    m_value = None
                if ctx.r_rep is None or (i, l, k) not in ctx.r_rep:
                    r_value = 0.0
                elif r_src is not None and i < r_src.shape[0] and l < r_src.shape[1]:
                    r_value = float(round(r_src[i, l, day]))
                else:
                    r_value = None
                if (i, l, k) not in ctx.m_rep:
                    m_value = 0.0                       # x^m is not built: it reads 0
                elif m_value is not None:
                    set_value(ctx.m_rep[i, l, k], m_value)
                    values += 1
                if r_value is not None and ctx.r_rep is not None and (i, l, k) in ctx.r_rep:
                    set_value(ctx.r_rep[i, l, k], r_value)
                    values += 1
                if (i, l, k) in ctx.nb:
                    if m_value is not None and r_value is not None:
                        n_value = max(0.0, 1.0 - m_value - r_value)
                    elif m_value == 1.0 or r_value == 1.0:
                        n_value = 0.0
                    else:
                        continue
                    set_value(ctx.nb[i, l, k], n_value)
                    values += 1

    # the cycles 2, ..., C of the cells with C > 1: the binaries x^{r,c} and n^c of the virtual days
    for i in range(min(ctx.F, x_src.shape[0])):
        for l in range(ctx.L):
            for k in range(ctx.T, ctx.Tv(i, l)):
                real = ctx.vday(k)
                day = warm_start_day(real, ctx.H1, H1_src, H2_src)
                c = (k - ctx.H1) // ctx.H2                  # 0-based cycle
                if (i, l, real) not in ctx.m_rep or m_src is None:
                    m_value = 0.0
                elif i < m_src.shape[0] and l < m_src.shape[1]:
                    m_value = float(round(m_src[i, l, day]))
                else:
                    m_value = None
                r_value = None
                if (rc_src is not None and i < rc_src.shape[0] and l < rc_src.shape[1]
                        and c < rc_src.shape[2] and not np.isnan(rc_src[i, l, c, day - H1_src])):
                    r_value = float(round(rc_src[i, l, c, day - H1_src]))
                if r_value is not None and ctx.r_rep is not None and (i, l, k) in ctx.r_rep:
                    set_value(ctx.r_rep[i, l, k], r_value)
                    values += 1
                if (i, l, k) in ctx.nb:
                    if m_value is not None and r_value is not None:
                        n_value = max(0.0, 1.0 - m_value - r_value)
                    elif m_value == 1.0 or r_value == 1.0:
                        n_value = 0.0
                    else:
                        continue
                    set_value(ctx.nb[i, l, k], n_value)
                    values += 1

    report = {"applied": values > 0, "values": values, "mode": mode,
              "source_horizon": [H1_src, H2_src]}
    if symmetric:
        report["symmetry_relabelled"] = relabelled
    return report


def complete_binary_warm_start(
    model: gp.Model,
    source: dict | None,
    report: dict,
    mode: str = "start",
) -> dict:
    """Complete a discrete start by solving its fixed-binary model.

    Spec, "Start, Hints and Completion".

    Gurobi can attempt to complete a partial MIP start itself, but that effort
    is deliberately limited and may reject a feasible discrete schedule before
    reconstructing the many continuous degradation and product variables.  A
    source may therefore request this explicit phase (``complete_binary_start``,
    as the greedy heuristic does): copy the complete model, fix every binary
    variable that has a ``Start`` value, solve the remaining model within
    ``completion_time_limit`` of the source, and copy the resulting full solution
    back through ``Start`` attributes.

    The completion runs only in the modes ``"start"`` and ``"both"``, and only if
    the mapping set at least one value (``report["applied"]``). Otherwise the status
    stays ``"not_requested"``; ``requested`` is always the flag of the source. An
    unknown mode raises ``ValueError``.

    The original model is never relaxed.  A completed start is therefore a
    feasible point of exactly the model that will subsequently be optimized.
    """
    _check_warm_start_mode(mode)
    requested = bool(source and source.get("complete_binary_start", False))
    completion = {
        "requested": requested,
        "status": "not_requested",
        "fixed_integer_variables": 0,
        "values_copied": 0,
        "runtime_seconds": None,
        "iis_constraints": [],
    }
    report["completion"] = completion
    if not (requested and mode in ("start", "both") and report.get("applied", False)):
        return report

    # A Gurobi error of the completion never stops the solve (spec, "Start, Hints and
    # Completion"): the status becomes "error" and the solve goes on.
    fixed = []
    try:
        _run_binary_completion(model, source, completion, fixed)
    except gp.GurobiError:
        completion["status"] = "error"
        completion["values_copied"] = 0
        completion["iis_constraints"] = []
    finally:
        for copy in fixed:
            try:
                copy.dispose()
            except gp.GurobiError:
                pass
    return report


def _run_binary_completion(model: gp.Model, source: dict, completion: dict, copies: list) -> None:
    """Body of ``complete_binary_warm_start``; the model copy is appended to ``copies``
    so that the caller disposes of it also after a Gurobi error."""
    model.update()
    fixed = model.copy()
    copies.append(fixed)
    original_variables = model.getVars()
    fixed_variables = fixed.getVars()
    fixed_count = 0
    for original, candidate in zip(original_variables, fixed_variables):
        if original.VType not in {GRB.BINARY, GRB.INTEGER}:
            continue
        value = float(original.Start)
        # GRB.UNDEFINED is greater than GRB.INFINITY.  Only variables actually
        # initialized by apply_binary_warm_start are fixed here.
        if not np.isfinite(value) or abs(value) >= GRB.INFINITY:
            continue
        value = float(round(value))
        candidate.LB = value
        candidate.UB = value
        fixed_count += 1

    completion["fixed_integer_variables"] = fixed_count
    fixed.Params.OutputFlag = 0
    fixed.Params.LogToConsole = 0
    fixed.Params.LogFile = ""
    fixed.Params.TimeLimit = float(
        source.get("completion_time_limit", 60.0)
    )
    fixed.optimize()
    completion["runtime_seconds"] = float(fixed.Runtime)

    if int(fixed.SolCount) > 0:
        solution = [float(candidate.X) for candidate in fixed_variables]
        for original, value in zip(original_variables, solution):
            original.Start = value
        completion["status"] = "completed"
        completion["values_copied"] = len(original_variables)
    else:
        status_names = {
            GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "infeasible_or_unbounded",
            GRB.TIME_LIMIT: "time_limit",
        }
        completion["status"] = status_names.get(
            int(fixed.Status), f"status_{int(fixed.Status)}"
        )
        if int(fixed.Status) == GRB.INFEASIBLE:
            fixed.computeIIS()
            rows = [
                constraint.ConstrName
                for constraint in fixed.getConstrs()
                if constraint.IISConstr
            ]
            general = [
                constraint.GenConstrName
                for constraint in fixed.getGenConstrs()
                if constraint.IISGenConstr
            ]
            completion["iis_constraints"] = (rows + general)[:50]


def apply_relaxation_warm_start(
    model: gp.Model,
    *,
    time_limit: float,
) -> dict:
    """Solve an optional phase-I feasibility relaxation and copy a MIP start.

    Spec, "Relaxation Start".

    Gurobi relaxes linear rows with an L1 violation objective while retaining
    integrality and the model's general constraints. The relaxed solution is
    *not* reported as feasible for the original problem: its integer values become
    ``Start`` values, and the original model must still establish a valid
    incumbent. The relaxed copy is disposed of before the function returns.
    """
    diagnostics = {
        "enabled": True,
        "status": "not_run",
        "relaxation_objective": None,
        "values_copied": 0,
        "runtime_seconds": None,
    }
    relaxed = None
    try:
        model.update()
        relaxed = model.copy()
        relaxed.ModelName = f"{model.ModelName}_phase1_relaxation"
        relaxed.Params.TimeLimit = max(1.0, float(time_limit))
        relaxed.Params.MIPGap = 0.05
        # type=0: sum of absolute violations; minrelax=False; variable bounds stay
        # hard; linear constraints are relaxable.
        relaxed.feasRelaxS(0, False, False, True)
        relaxed.optimize()
        diagnostics["runtime_seconds"] = float(relaxed.Runtime)
        diagnostics["status"] = status_string(relaxed.Status)
        if int(relaxed.SolCount) <= 0:
            return diagnostics

        diagnostics["relaxation_objective"] = float(relaxed.ObjVal)
        relaxed_by_name = {var.VarName: var for var in relaxed.getVars()}
        starts = []
        for variable in model.getVars():
            if variable.VType not in {GRB.BINARY, GRB.INTEGER}:
                continue
            source = relaxed_by_name.get(variable.VarName)
            if source is None:
                continue
            starts.append((variable, float(round(source.X))))
        for variable, value in starts:
            variable.Start = value
        diagnostics["values_copied"] = len(starts)
        return diagnostics
    except gp.GurobiError:
        # A Gurobi error of the relaxation start never stops the solve: no start is copied.
        diagnostics["status"] = "error"
        diagnostics["relaxation_objective"] = None
        diagnostics["values_copied"] = 0
        return diagnostics
    finally:
        if relaxed is not None:
            try:
                relaxed.dispose()
            except gp.GurobiError:
                pass


# ===========================================================================
# Model + shared variables
# ===========================================================================
def cycles_of(cfg) -> np.ndarray:
    """``cfg.cycles`` as an ``(F, L)`` int64 array; 1 everywhere if the config has no such field."""
    values = getattr(cfg, "cycles", None)
    if values is None:
        return np.ones((cfg.F, cfg.L), dtype=np.int64)
    return np.asarray(values, dtype=np.int64)


def build_context(cfg, opts: dict, model_name: str = "fleet_management") -> FleetModel:
    """Create the Gurobi model, the shared variables, and the context object.

    Step 1 of the building order (spec, "Cell-Builder Interface"). ``z`` is built
    only at cells with ``C_R > 0``, on the days whose cost enters the objective;
    ``u`` only if ``C_D > 0``. At a cell with ``C > 1`` the replacement binary, the mean and
    ``z`` also exist on the virtual days ``T, ..., Tv - 1`` (the cycles ``2, ..., C``).
    ``x[i, j, k]`` for ``j >= 1`` gets the upper bound 0 where
    ``cfg.eligible[i, j - 1]`` is false; ``x^m`` and ``x^r`` exist only at the cells with
    ``allow_repair`` and ``allow_replacement``, and ``z`` only where ``x^m`` does.
    The per-cell arrays are read from ``cfg``.
    """
    F, L, M = cfg.F, cfg.L, cfg.M
    H1, H2, T = cfg.H1, cfg.H2, cfg.T
    cycles = cycles_of(cfg)
    extra_days = {(i, l): range(T, T + (int(cycles[i, l]) - 1) * H2)
                  for i in range(F) for l in range(L)}      # virtual days of the cycles >= 2
    allow_replacement = np.asarray(cfg.allow_replacement, dtype=bool)
    allow_repair = np.asarray(cfg.allow_repair, dtype=bool)
    eligible = np.asarray(cfg.eligible, dtype=bool)

    md = gp.Model(model_name)
    md.Params.OutputFlag = int(opts["verbose"])
    apply_performance_params(md, opts["time_limit"], opts["mip_gap"],
                             opts["fast"], opts["gurobi_params"])

    x = md.addVars(F, M + 1, T, vtype=GRB.BINARY, name="x")
    for i in range(F):                                   # Eq. a_eligible: upper bound 0
        for j in range(1, M + 1):
            if not eligible[i, j - 1]:
                for k in range(T):
                    x[i, j, k].UB = 0.0
    m_keys = [(i, l, k) for i in range(F) for l in range(L) if allow_repair[i, l]
              for k in range(T)]
    r_keys = [(i, l, k) for i in range(F) for l in range(L) if allow_replacement[i, l]
              for k in list(range(T)) + list(extra_days[i, l])]
    m_rep = md.addVars(m_keys, vtype=GRB.BINARY, name="m") if m_keys else gp.tupledict()
    r_rep = md.addVars(r_keys, vtype=GRB.BINARY, name="r") if r_keys else None
    mu_var = md.addVars(F, L, T, lb=0.0, name="mu")
    for i in range(F):
        for l in range(L):
            for k in range(T):
                mu_var[i, l, k].UB = float(cfg.range_mu[i, l])    # M_mu, Eq. a_mmu
            if len(extra_days[i, l]) > 0:                 # cycles 2, ..., C
                mu_var.update(md.addVars([(i, l, k) for k in extra_days[i, l]],
                                         lb=0.0, ub=float(cfg.range_mu[i, l]), name="mu"))

    C_R = np.asarray(cfg.C_R, dtype=float)
    z_keys = [(i, l, k) for i in range(F) for l in range(L)
              if C_R[i, l] > 0 and allow_repair[i, l]
              for k in list(cost_days(str(opts["objective_mode"]), H1, T)) + list(extra_days[i, l])]
    z_var = md.addVars(z_keys, lb=0.0, name="z") if z_keys else gp.tupledict()
    u_var = md.addVar(lb=0.0, name="u") if float(cfg.C_D) > 0 else None

    profiles = {}
    for key in ("mu", "v", "support", "cgf", "gamma_beta"):
        operating = getattr(cfg, key, None)
        if operating is not None:
            transitory = getattr(cfg, key + "_trans", None)
            profiles[key] = (
                np.asarray(operating, dtype=float),
                None if transitory is None else np.asarray(transitory, dtype=float),
            )

    off = {key: np.asarray(off_profile(cfg, f"{key}_off"), dtype=float)
           for key in ("mu", "v", "support", "cgf")}

    def floats(table):
        return {q: np.asarray(values, dtype=float) for q, values in table.items()}

    ctx = FleetModel(
        model=md, F=F, H1=H1, H2=H2, M=M, L=L, T=T,
        x=x, m_rep=m_rep, r_rep=r_rep, mu_var=mu_var, z_var=z_var, u_var=u_var,
        model_of=np.asarray(cfg.model, dtype=str),
        repair_of=np.asarray(cfg.repair_model, dtype=str),
        bound_of=np.asarray(cfg.bound_method, dtype=str),
        impl_of=np.asarray(cfg.reliability_impl, dtype=str),
        encoding_of=np.asarray(cfg.encoding, dtype=str),
        tau=np.asarray(cfg.tau, dtype=float), eps=np.asarray(cfg.epsilon, dtype=float),
        rho=np.asarray(cfg.rho, dtype=float),
        tangent_ref=np.asarray(cfg.tangent_ref, dtype=float),
        initial=floats({"mu": cfg.mu_0, "v": cfg.v_0, "R": cfg.R_0, "K": cfg.cgf_0}),
        replacement=floats({"mu": cfg.replacement_mu, "v": cfg.replacement_v,
                            "R": cfg.R_new, "K": cfg.cgf_new}),
        anchor_start=floats({"mu": cfg.anchor_mu_0, "v": cfg.anchor_v_0,
                             "R": cfg.anchor_R_0, "K": cfg.anchor_K_0}),
        state_range=floats({"mu": cfg.range_mu, "v": cfg.range_v,
                            "R": cfg.range_R, "K": cfg.range_K}),
        allow_replacement=allow_replacement, allow_repair=allow_repair, eligible=eligible,
        off=off, pwl_points=int(cfg.pwl_points),
        opts=dict(opts), profiles=profiles, d=np.asarray(cfg.d, dtype=np.int64),
        cycles=cycles,
    )
    ctx.base_range = floats({q: base_range(cfg, q) for q in TRACKED_QUANTITIES})   # config.py
    ctx.state_vars = {"mu": mu_var, "v": {}, "R": {}, "K": {}}
    ctx.anchor_vars = {q: {} for q in TRACKED_QUANTITIES}
    ctx.start_vars = {q: {} for q in TRACKED_QUANTITIES}
    ctx.start_anchor_vars = {q: {} for q in TRACKED_QUANTITIES}
    return ctx


# ===========================================================================
# Helpers for the cell builders: variables
# ===========================================================================
# A builder's ``prepare`` calls these for its own cells. ``q`` names a tracked
# quantity: "mu" (mean), "v" (variance), "R" (Hoeffding budget), "K" (Chernoff).
def _cell_value(values, i: int, l: int, label: str) -> float:
    """Float value of an (F, L) array at cell (i, l); a value that is not finite is an error."""
    value = float(values[i, l])
    if not math.isfinite(value):
        raise ValueError(f"{label} is not finite at cell (i={i}, l={l})")
    return value


def repair_factor(q: str, rho: float) -> float:
    """Repair factor ``a`` of the tracked quantity ``q`` (Eq. a_psi)."""
    if q in ("mu", "K"):
        return 1.0 - rho
    if q in ("v", "R"):
        return (1.0 - rho) ** 2
    raise ValueError(f"unknown tracked quantity {q!r}")


def add_state_vars(ctx: FleetModel, q: str, cells, *, anchored: bool = True) -> None:
    """State of ``q`` (not for the shared mean) and, at ard1 cells, its anchor.

    Both lie in the natural range of ``q`` (variable table; Eq. a_anchor).
    ``anchored=False`` builds no anchor (Wiener variance). Also the start of the
    repetition ``y^q`` of the cell and, with an anchor, ``y^{g,q}``: continuous, in
    the same range, one per cell and no day index (they are ``ctx.start_vars[q]``
    and ``ctx.start_anchor_vars[q]``, keyed ``(i, l)``).
    """
    md = ctx.model
    for i, l in cells:
        upper = _cell_value(ctx.state_range[q], i, l, f"range_{q}")
        keys = [(i, l, k) for k in range(ctx.Tv(i, l))]
        if q != "mu":
            ctx.state_vars[q].update(md.addVars(keys, lb=0.0, ub=upper, name=q))
        ctx.start_vars[q][i, l] = md.addVar(lb=0.0, ub=upper, name=f"y{q}_{i}_{l}")
        if anchored and str(ctx.repair_of[i, l]) == "ard1":
            ctx.anchor_vars[q].update(md.addVars(keys, lb=0.0, ub=upper, name=f"g{q}"))
            ctx.start_anchor_vars[q][i, l] = md.addVar(
                lb=0.0, ub=upper, name=f"yg{q}_{i}_{l}")


def add_selector_vars(ctx: FleetModel, cells) -> None:
    """Selector ``n`` at the cells with ``encoding = indicator`` (Eq. a_ind_sum)."""
    md = ctx.model
    for i, l in cells:
        if str(ctx.encoding_of[i, l]) == "indicator":
            keys = [(i, l, k) for k in range(ctx.Tv(i, l))]
            ctx.nb.update(md.addVars(keys, vtype=GRB.BINARY, name="n"))


def add_pwl_vars(ctx: FleetModel, cells) -> None:
    """Segment binaries ``w`` at the cells with ``reliability_impl = pwl`` (Eq. a_pwl_sum).

    ``cells`` must hold only cells with a quadratic reliability row. Nothing is
    built for ``pwl_points < 2``.
    """
    md = ctx.model
    P = int(ctx.pwl_points)
    if P < 2:
        return
    for i, l in cells:
        if str(ctx.impl_of[i, l]) == "pwl":
            keys = [(i, l, k, p) for k in range(ctx.Tv(i, l)) for p in range(P)]
            ctx.pwl_w.update(md.addVars(keys, vtype=GRB.BINARY, name="w"))


# ===========================================================================
# Helpers for the cell builders: rows
# ===========================================================================
# A builder's ``add_cell`` calls these for one cell, in this order:
# ``add_selector_rows``, ``add_quantity_rows`` once per tracked quantity ("mu"
# first), the reliability rows, ``add_repair_cost_rows``.
def mission_count(ctx: FleetModel, i: int, k: int):
    """Number of missions served by vehicle ``i`` on day index ``k`` (a virtual day reads its real day)."""
    k = ctx.vday(k)
    return gp.quicksum(ctx.x[i, j, k] for j in range(1, ctx.M + 1))


def day_increment(ctx: FleetModel, i: int, l: int, k: int, key: str,
                  *, squared: bool = False):
    """Day increment of profile ``key`` of cell ``(i, l)`` on day index ``k``.

    The sum over the missions ``j`` of ``x[i, j, k]`` times the profile value
    after the phase lookup (Eq. c_phase), or its square if ``squared``, plus
    ``o_ik`` times the off-mission value, ``o_ik = 1 - sum_j x[i, j, k]``. Terms
    with value zero are left out.
    """
    terms = []
    rk = ctx.vday(k)                                   # the assignment of the real day
    for j in range(1, ctx.M + 1):
        value = ctx.increment(key, i, j, l, k)
        if not math.isfinite(value):
            raise ValueError(
                f"increment {key!r} is not finite at cell (i={i}, l={l}), "
                f"mission {j}, day {k + 1}"
            )
        if squared:
            value = value * value
        if value != 0.0:
            terms.append(value * ctx.x[i, j, rk])
    off = off_increment(ctx, i, l, k, key, squared=squared)
    if off != 0.0:
        terms.append(off * (1.0 - mission_count(ctx, i, k)))
    return gp.quicksum(terms)


def off_increment(ctx: FleetModel, i: int, l: int, k: int, key: str,
                  *, squared: bool = False) -> float:
    """Off-mission value of profile ``key`` (``mu``, ``v``, ``support``, ``cgf``) on day index
    ``k``, or its square if ``squared``; it must be finite."""
    value = ctx.off_increment(key, i, l, k)
    if not math.isfinite(value):
        raise ValueError(
            f"off-mission increment {key!r} is not finite at cell (i={i}, l={l}), day {k + 1}"
        )
    return value * value if squared else value


def add_selector_rows(ctx: FleetModel, i: int, l: int) -> None:
    """``n + x^m + x^r = 1`` at an indicator cell (Eq. a_ind_sum); nothing at a big-M cell.

    A binary that is not built leaves the row."""
    if str(ctx.encoding_of[i, l]) != "indicator":
        return
    md = ctx.model
    for k in range(ctx.Tv(i, l)):
        md.addConstr(ctx.nb[i, l, k] + ctx.xm(i, l, k) + ctx.xr(i, l, k) == 1,
                     name=f"sel_{i}_{l}_{k}")


def removed_var(ctx: FleetModel, i: int, l: int, k: int, mu_prev):
    """Degradation removed ``r_k`` of the mean at cell ``(i, l)``, day ``k`` (Eq. a_rdef).

    A free variable with the row ``rdef_i_l_k: r = mu_{k-1} + delta_mu_k - mu_k``; ``mu_prev`` is
    the previous mean (the initial value, ``y`` on day ``H1 + 1``, or the previous day). Built on
    the first call for the day and read by V1 and V3 (Eq. a_v13r), so both rows share it.
    """
    cache = ctx.extras.setdefault("removed", {})
    if (i, l, k) not in cache:
        md = ctx.model
        r = md.addVar(lb=-GRB.INFINITY, name=f"rdeg[{i},{l},{k}]")
        delta_mu = day_increment(ctx, i, l, k, "mu")
        md.addConstr(r == mu_prev + delta_mu - ctx.mu_var[i, l, k], name=f"rdef_{i}_{l}_{k}")
        cache[i, l, k] = r
    return cache[i, l, k]


def add_quantity_rows(ctx: FleetModel, i: int, l: int, q: str, increments,
                      *, repair_keeps_state: bool = False) -> None:
    """All generic rows of the tracked quantity ``q`` of cell ``(i, l)``, every day.

    The dynamics in the cell's encoding, the repair rows (if the cell allows repair), the
    replacement rows (if it allows replacement; a binary that is not built reads 0), the anchor rows (at an ard1 cell), the start rows ``y >= state on day H1``
    and the loop rows ``state_T <= y`` of the state and of its anchor. The rows of
    day ``H1 + 1`` read the start of the repetition ``y`` instead of day ``H1``.
    ``increments[k]`` is the day increment of day index ``k``; it has ``ctx.Tv(i, l)`` entries,
    and at a cell with ``C > 1`` the rows run over the virtual days of the cycles: the rows of
    the first day of cycle ``c >= 2`` read the last day of cycle ``c - 1``, and the loop rows
    read the last cycle.
    ``repair_keeps_state`` is for the Wiener variance: repair factor 1, no anchor,
    and in the big-M form one row replaces the carry and repair rows (Eq. w_vrow).
    """
    md, T = ctx.model, ctx.Tv(i, l)
    S, G = ctx.state_vars[q], ctx.anchor_vars[q]
    big_m = _cell_value(ctx.state_range[q], i, l, f"range_{q}")
    start = _cell_value(ctx.initial[q], i, l, f"initial {q}")
    rho = float(ctx.rho[i, l])
    a = 1.0 if repair_keeps_state else repair_factor(q, rho)
    anchored = (not repair_keeps_state) and str(ctx.repair_of[i, l]) == "ard1"
    if anchored and (i, l, 0) not in G:
        raise ValueError(
            f"anchor of {q!r} missing at cell (i={i}, l={l}); call add_state_vars in prepare"
        )
    g_start = s_new = None
    if anchored:
        g_start = _cell_value(ctx.anchor_start[q], i, l, f"starting anchor {q}")
    can_repair = bool(ctx.allow_repair[i, l])
    can_replace = bool(ctx.allow_replacement[i, l])
    if can_replace:
        s_new = _cell_value(ctx.replacement[q], i, l, f"replacement {q}")
    indicator = str(ctx.encoding_of[i, l]) == "indicator"
    if indicator and (i, l, 0) not in ctx.nb:
        raise ValueError(
            f"selector missing at cell (i={i}, l={l}); call add_selector_vars in prepare"
        )
    if len(increments) != T:
        raise ValueError(f"increments of {q!r} must hold {T} entries, got {len(increments)}")

    y = ctx.start_vars[q].get((i, l))
    y_g = ctx.start_anchor_vars[q].get((i, l)) if anchored else None
    if y is None or (anchored and y_g is None):
        raise ValueError(
            f"start of the repetition of {q!r} missing at cell (i={i}, l={l}); "
            "call add_state_vars in prepare"
        )
    H1 = ctx.H1
    # Relaxation rows V1 and V2 (spec, "Relaxation rows"): at a cell with repair, not for the
    # Wiener variance (no x^m in its single row, and V2 follows from that row)
    relax_set = ctx.opts.get("relaxation_row_set", ("v1", "v2", "v3"))
    relax_all = bool(ctx.opts.get("relaxation_rows", False)) and can_repair and not repair_keeps_state
    relax = relax_all and "v1" in relax_set           # V1 rows
    relax_v2 = relax_all and "v2" in relax_set        # V2 rows
    if relax:
        s_base = _cell_value(ctx.base_range[q], i, l, f"base range {q}")   # S_s
        m_repair = (1.0 - a) * s_base + (big_m - s_base)                   # M^m_s, Eq. a_v1

    v3_drop = ctx.opts.get("v3_form", "plus") == "drop"       # Eq. a_v3drop: no r_k

    # Removal form of the mean (spec, "Removal form of the mean"): at a cell with repair and z
    mean_removal = (q == "mu" and ctx.opts.get("mean_dynamics", "rows") == "removal"
                    and can_repair and not repair_keeps_state)
    if mean_removal:
        if any((i, l, k) in ctx.z_var for k in range(T)):
            if indicator:
                raise ValueError(
                    f"mean_dynamics = 'removal' is not supported with the indicator encoding "
                    f"(cell i={i}, l={l})")
            s_base_rm = _cell_value(ctx.base_range[q], i, l, f"base range {q}")
            m_repair_rm = (1.0 - a) * s_base_rm + (big_m - s_base_rm)      # M^m_mu, Eq. a_v1
            removal_cache = ctx.extras.setdefault("removal", {})
        else:
            mean_removal = False

    # Start rows: y >= the state (and the anchor) on day H1 (1-based; index H1 - 1)
    md.addConstr(y >= S[i, l, H1 - 1], name=f"start_{q}_{i}_{l}")
    if anchored:
        md.addConstr(y_g >= G[i, l, H1 - 1], name=f"start_g{q}_{i}_{l}")

    for k in range(T):
        s = S[i, l, k]
        # day H1 + 1 (index H1) reads the start of the repetition y, not day H1
        s_prev = start if k == 0 else (y if k == H1 else S[i, l, k - 1])
        xm = ctx.xm(i, l, k)                       # 0.0 where not built
        xr = ctx.xr(i, l, k)
        if anchored:
            g = G[i, l, k]
            g_prev = g_start if k == 0 else (y_g if k == H1 else G[i, l, k - 1])
            psi = a * s_prev + (1.0 - a) * g_prev      # Eq. a_psi, ard1
        else:
            psi = a * s_prev                           # Eq. a_psi, ardinf

        removal_day = mean_removal and (i, l, k) in ctx.z_var
        if not indicator:
            if repair_keeps_state:
                # Eq. w_vrow
                md.addConstr(s >= s_prev + increments[k] - big_m * xr,
                             name=f"{q}_carry_{i}_{l}_{k}")
            elif removal_day:
                # Eqs. a_rm_state, a_rm_bounds (the cost row is built with z)
                w = md.addVar(lb=0.0, name=f"rmw[{i},{l},{k}]")
                v_k = md.addVar(lb=0.0, name=f"rmv[{i},{l},{k}]") if can_replace else 0.0
                g_rm = (g_prev if anchored else 0.0)
                mu_off_k = off_increment(ctx, i, l, k, "mu")
                removal_cache[i, l, k] = w
                md.addConstr(s >= s_prev + increments[k] - w - v_k,
                             name=f"rm_state_{i}_{l}_{k}")
                md.addConstr(w <= m_repair_rm * xm, name=f"rm_wm_{i}_{l}_{k}")
                md.addConstr(w <= rho * (s_prev - g_rm) + mu_off_k, name=f"rm_wr_{i}_{l}_{k}")
                if can_replace:
                    md.addConstr(v_k <= big_m * xr, name=f"rm_v_{i}_{l}_{k}")
            else:
                # Eq. a_bigm_carry, a_bigm_repair
                if relax and q == "mu" and (i, l, k) in ctx.z_var and v3_drop:
                    # v3_form = "drop": V1 of the mean keeps the form of Eq. a_v1
                    md.addConstr(s >= s_prev + increments[k] - m_repair * xm - big_m * xr,
                                 name=f"v1_{q}_{i}_{l}_{k}")
                elif relax and q == "mu" and (i, l, k) in ctx.z_var:
                    # Eq. a_v13r: V1 of the mean written in the removed degradation r_k
                    r_k = removed_var(ctx, i, l, k, s_prev)
                    md.addConstr(r_k <= m_repair * xm + big_m * xr, name=f"v1_{q}_{i}_{l}_{k}")
                elif relax:
                    # Eq. a_v1: the carry row with the constant M^m_s on x^m
                    md.addConstr(s >= s_prev + increments[k] - m_repair * xm - big_m * xr,
                                 name=f"v1_{q}_{i}_{l}_{k}")
                else:
                    md.addConstr(s >= s_prev + increments[k] - big_m * (xm + xr),
                                 name=f"{q}_carry_{i}_{l}_{k}")
                if can_repair:
                    md.addConstr(s >= psi - big_m * (1 - xm),
                                 name=f"{q}_repair_{i}_{l}_{k}")
            if can_replace:
                # Eq. a_bigm_repl
                md.addConstr(s >= s_new - big_m * (1 - xr),
                             name=f"{q}_repl_lb_{i}_{l}_{k}")
                md.addConstr(s <= s_new + big_m * (1 - xr),
                             name=f"{q}_repl_ub_{i}_{l}_{k}")
            if anchored:
                # Eq. a_bigm_anchor
                e = xm + xr
                if can_repair or can_replace:
                    md.addConstr(g - s <= big_m * (1 - e), name=f"g{q}_set_lb_{i}_{l}_{k}")
                    md.addConstr(s - g <= big_m * (1 - e), name=f"g{q}_set_ub_{i}_{l}_{k}")
                md.addConstr(g - g_prev <= big_m * e, name=f"g{q}_keep_lb_{i}_{l}_{k}")
                md.addConstr(g_prev - g <= big_m * e, name=f"g{q}_keep_ub_{i}_{l}_{k}")
            if relax_v2 and not removal_day:
                # Eq. a_v2: no drop below a * s_{k-1} without a replacement
                md.addConstr(s >= a * s_prev - big_m * xr, name=f"v2_{q}_{i}_{l}_{k}")
        else:
            n = ctx.nb[i, l, k]
            # Eq. a_ind_state
            md.addGenConstrIndicator(n, True, s >= s_prev + increments[k],
                                     name=f"{q}_carry_{i}_{l}_{k}")
            if can_repair:
                md.addGenConstrIndicator(xm, True, s >= psi,
                                         name=f"{q}_repair_{i}_{l}_{k}")
            if can_replace:
                md.addGenConstrIndicator(xr, True, s == s_new,
                                         name=f"{q}_repl_{i}_{l}_{k}")
            if anchored:
                # Eq. a_ind_anchor
                md.addGenConstrIndicator(n, True, g == g_prev, name=f"g{q}_keep_{i}_{l}_{k}")
                if can_repair:
                    md.addGenConstrIndicator(xm, True, g == s, name=f"g{q}_setm_{i}_{l}_{k}")
                if can_replace:
                    md.addGenConstrIndicator(xr, True, g == s, name=f"g{q}_setr_{i}_{l}_{k}")
            if relax_v2:
                # Eq. a_v2 (both forms)
                md.addConstr(s >= a * s_prev - big_m * xr, name=f"v2_{q}_{i}_{l}_{k}")

    # Eq. a_loop: the last day returns to the start of the repetition
    md.addConstr(S[i, l, T - 1] <= y, name=f"loop_{q}_{i}_{l}")
    if anchored:
        md.addConstr(G[i, l, T - 1] <= y_g, name=f"loop_g{q}_{i}_{l}")


def add_repair_cost_rows(ctx: FleetModel, i: int, l: int) -> None:
    """Lower rows of the repair cost ``z`` at cell ``(i, l)`` (Eq. a_z).

    ``z_k >= rho (mu_{k-1} - g_{k-1}) - rho tau (1 - x^m_k)`` with ``g = 0`` at an
    ardinf cell, on every day that has a ``z``; on day ``H1 + 1`` the row reads
    ``y^mu`` and ``y^{g,mu}`` for ``mu_{k-1}`` and ``g_{k-1}``. Nothing is built at a
    cell without ``z``; there is no row on a replacement day.
    """
    md = ctx.model
    days = [k for k in range(ctx.Tv(i, l)) if (i, l, k) in ctx.z_var]
    if not days:
        return
    ard1 = str(ctx.repair_of[i, l]) == "ard1"
    rho, tau = float(ctx.rho[i, l]), float(ctx.tau[i, l])
    G = ctx.anchor_vars["mu"]
    relax = (bool(ctx.opts.get("relaxation_rows", False))
             and "v3" in ctx.opts.get("relaxation_row_set", ("v1", "v2", "v3")))   # V3 rows
    m_mu = _cell_value(ctx.state_range["mu"], i, l, "range_mu")       # M_mu, Eq. a_v3
    mu_start = _cell_value(ctx.initial["mu"], i, l, "initial mu")
    if ard1:
        if (i, l, 0) not in G:
            raise ValueError(
                f"anchor of 'mu' missing at cell (i={i}, l={l}); call add_state_vars in prepare"
            )
        g_start = _cell_value(ctx.anchor_start["mu"], i, l, "starting anchor mu")
    y_mu = ctx.start_vars["mu"].get((i, l))
    y_g = ctx.start_anchor_vars["mu"].get((i, l)) if ard1 else None
    if y_mu is None or (ard1 and y_g is None):
        raise ValueError(
            f"start of the repetition of 'mu' missing at cell (i={i}, l={l}); "
            "call add_state_vars in prepare"
        )
    mu_off_max = None
    for k in days:
        # day H1 + 1 (index H1) reads the start of the repetition y, not day H1
        if k == 0:
            mu_prev = mu_start
        else:
            mu_prev = y_mu if k == ctx.H1 else ctx.mu_var[i, l, k - 1]
        if not ard1:
            g_prev = 0.0
        elif k == 0:
            g_prev = g_start
        else:
            g_prev = y_g if k == ctx.H1 else G[i, l, k - 1]
        md.addConstr(
            ctx.z_var[i, l, k] >= rho * (mu_prev - g_prev)
            - rho * tau * (1 - ctx.m_rep[i, l, ctx.vday(k)]),
            name=f"z_{i}_{l}_{k}",
        )
        if (i, l, k) in ctx.extras.get("removal", {}):
            # Eq. a_rm_cost: z_k >= w_k - mu^off_k x^m_k (or - the largest off-mission increment)
            w = ctx.extras["removal"][i, l, k]
            if ctx.opts.get("v3_offmission", "daily") == "max":
                if mu_off_max is None:
                    mu_off_max = max(off_increment(ctx, i, l, kk, "mu") for kk in range(ctx.Tv(i, l)))
                md.addConstr(ctx.z_var[i, l, k] >= w - mu_off_max, name=f"rm_z_{i}_{l}_{k}")
            else:
                md.addConstr(ctx.z_var[i, l, k] >= w
                             - off_increment(ctx, i, l, k, "mu") * ctx.xm(i, l, k),
                             name=f"rm_z_{i}_{l}_{k}")
        elif relax and ctx.opts.get("v3_form", "plus") == "drop":
            # Eq. a_v3drop: the repair cost covers the net drop of the mean, no r_k
            md.addConstr(ctx.z_var[i, l, k] >= mu_prev - ctx.mu_var[i, l, k]
                         - m_mu * ctx.xr(i, l, k), name=f"v3_{i}_{l}_{k}")
        elif relax:
            # Eq. a_v3: the repair cost covers the degradation removed with respect to the day
            # increment, except what a replacement explains
            # written in r_k = mu_{k-1} + delta_mu_k - mu_k (Eq. a_rdef, a_v13r)
            r_k = removed_var(ctx, i, l, k, mu_prev)
            if ctx.opts.get("v3_offmission", "daily") == "max":
                # Eq. a_v3max: the largest off-mission increment of the cell, a constant
                if mu_off_max is None:
                    mu_off_max = max(off_increment(ctx, i, l, kk, "mu") for kk in range(ctx.Tv(i, l)))
                mu_off = mu_off_max
                md.addConstr(ctx.z_var[i, l, k] >= r_k - mu_off - m_mu * ctx.xr(i, l, k),
                             name=f"v3_{i}_{l}_{k}")
                continue
            mu_off = off_increment(ctx, i, l, k, "mu")          # off-mission increment of the day
            md.addConstr(ctx.z_var[i, l, k] >= r_k
                         - mu_off * ctx.xm(i, l, k) - m_mu * ctx.xr(i, l, k),
                         name=f"v3_{i}_{l}_{k}")


def add_upper_cap_rows(ctx: FleetModel, i: int, l: int, q: str, cap, *, name: str) -> None:
    """``state_vars[q] <= cap`` on every day (the linear reliability rows)."""
    cap = float(cap)
    for k in range(ctx.Tv(i, l)):
        ctx.model.addConstr(ctx.state_vars[q][i, l, k] <= cap, name=f"{name}_{i}_{l}_{k}")


def add_quadratic_reliability_rows(ctx: FleetModel, i: int, l: int, q: str,
                                   *, c2: float, c1: float, mu_side: float) -> None:
    """Reliability row ``chi <= f(mu)`` and side row ``mu <= mu_side``, every day.

    ``chi = state_vars[q]`` and ``f(mu) = c2 (tau - mu)^2 + c1 (tau - mu)``
    (Eq. a_quad), in the form ``impl_of[i, l]``: ``exact``, ``tangent`` (at
    ``tangent_ref * tau``, Eq. a_tangent) or ``pwl`` (``pwl_points`` segments,
    Eqs. a_pwl_sum, a_pwl_seg, a_pwl_cap; one tangent at ``tau / 2`` for a single
    point). The caller sets ``NonConvex`` for the exact form.
    """
    md, T = ctx.model, ctx.Tv(i, l)
    chi, mu_var = ctx.state_vars[q], ctx.mu_var
    tau = float(ctx.tau[i, l])
    c2, c1, mu_side = float(c2), float(c1), float(mu_side)
    form = str(ctx.impl_of[i, l])
    P = int(ctx.pwl_points)
    if form not in ("exact", "tangent", "pwl"):
        raise ValueError(f"unknown reliability_impl {form!r} at cell (i={i}, l={l})")

    def f(m):
        return c2 * (tau - m) ** 2 + c1 * (tau - m)

    def df(m):
        return -2.0 * c2 * (tau - m) - c1

    for k in range(T):
        md.addConstr(mu_var[i, l, k] <= mu_side, name=f"rel_side_{i}_{l}_{k}")

    if form == "pwl" and P >= 2:
        if (i, l, 0, 0) not in ctx.pwl_w:
            raise ValueError(
                f"segment binaries missing at cell (i={i}, l={l}); call add_pwl_vars in prepare"
            )
        for k in range(T):
            mu = mu_var[i, l, k]
            md.addConstr(gp.quicksum(ctx.pwl_w[i, l, k, p] for p in range(P)) == 1,
                         name=f"rel_seg_{i}_{l}_{k}")                       # Eq. a_pwl_sum
            for p in range(P):
                lo, hi, mid = p * tau / P, (p + 1) * tau / P, (p + 0.5) * tau / P
                w = ctx.pwl_w[i, l, k, p]
                # Eq. a_pwl_seg
                md.addGenConstrIndicator(w, True, mu >= lo, name=f"rel_lo_{i}_{l}_{k}_{p}")
                md.addGenConstrIndicator(w, True, mu <= hi, name=f"rel_hi_{i}_{l}_{k}_{p}")
                # Eq. a_pwl_cap
                md.addGenConstrIndicator(w, True, chi[i, l, k] <= f(mid) + df(mid) * (mu - mid),
                                         name=f"rel_cap_{i}_{l}_{k}_{p}")
    elif form == "exact":
        for k in range(T):
            mu = mu_var[i, l, k]
            md.addQConstr(chi[i, l, k] <= c2 * (tau - mu) * (tau - mu) + c1 * (tau - mu),
                          name=f"rel_{i}_{l}_{k}")                          # Eq. a_quad
    else:
        if form == "pwl":
            mu_r = tau / 2.0                                # pwl_points == 1: one tangent
        else:
            mu_r = _cell_value(ctx.tangent_ref, i, l, "tangent_ref") * tau
        for k in range(T):
            md.addConstr(chi[i, l, k] <= f(mu_r) + df(mu_r) * (mu_var[i, l, k] - mu_r),
                         name=f"rel_{i}_{l}_{k}")                           # Eq. a_tangent


def zeta_var(ctx: FleetModel, i: int, j: int):
    """The mission binary ``zeta_ij`` of vehicle ``i`` and mission ``j`` (1-based), built on first use.

    The rows ``zeta_ij >= x_ijk`` on every real day ``k`` (only this direction). ``None`` if the vehicle
    is not eligible for the mission (``x_ij`` is 0, so no row depends on ``zeta_ij``).
    """
    cache = ctx.extras.setdefault("zeta", {})
    if (i, j) not in cache:
        if not ctx.eligible[i, j - 1]:
            cache[i, j] = None
        else:
            md = ctx.model
            z = md.addVar(vtype=GRB.BINARY, name=f"zeta[{i},{j}]")
            for k in range(ctx.T):
                md.addConstr(z >= ctx.x[i, j, k], name=f"zeta_link_{i}_{j}_{k}")
            cache[i, j] = z
    return cache[i, j]


def add_bernstein_mission_rows(ctx: FleetModel, i: int, l: int, sched: dict) -> None:
    """Rows of the schedule-dependent Bernstein support at a Bernstein cell (run option
    ``bernstein_support = "schedule"``); the unconditional row (support ``b_0``) is built before.

    ``sched`` is ``rainflow.schedule_constants`` of the cell. A mission with ``2 c_j >= tau`` fixes
    ``zeta_ij = 0`` and gets no row. A mission with ``c_j > c_0`` gets, on every day, the Bernstein row of
    the constant ``c_j`` and the side row ``mu <= tau - c_j``, both relaxed by ``1 - zeta_ij``: the side
    row by ``c_j - c_0``, the reliability row, in the form of the cell, by the uniform constant
    ``2 tau (tau - c_0)`` of a row written as ``2 kappa v <= ...`` (here divided by ``2 kappa``).
    Rows of the form ``pwl`` read both ``zeta_ij`` and the segment binary: ``M (2 - zeta - w)``.
    """
    md, T = ctx.model, ctx.Tv(i, l)
    tau, c0 = float(ctx.tau[i, l]), sched["c0"]
    kappa = math.log(1.0 / float(ctx.eps[i, l]))
    c2 = 1.0 / (2.0 * kappa)
    big_m = sched["big_m_v"]
    form = str(ctx.impl_of[i, l])
    P = int(ctx.pwl_points)
    chi, mu_var = ctx.state_vars["v"], ctx.mu_var
    for j in sched["zero"]:
        z = zeta_var(ctx, i, j + 1)
        if z is not None:
            z.UB = 0.0
    for j in sched["rows"]:
        z = zeta_var(ctx, i, j + 1)
        if z is None:
            continue
        cj = sched["c"][j]
        c1 = -cj / kappa                       # -b_j / 3 with c_j = kappa b_j / 3

        def f(m):
            return c2 * (tau - m) ** 2 + c1 * (tau - m)

        def df(m):
            return -2.0 * c2 * (tau - m) - c1

        for k in range(T):
            mu, v = mu_var[i, l, k], chi[i, l, k]
            md.addConstr(mu <= tau - cj + (cj - c0) * (1 - z), name=f"zeta_side_{i}_{l}_{j}_{k}")
            if form == "exact":
                md.addQConstr(v <= c2 * (tau - mu) * (tau - mu) + c1 * (tau - mu)
                              + big_m * (1 - z), name=f"zeta_rel_{i}_{l}_{j}_{k}")
            elif form == "pwl" and P >= 2:
                for p in range(P):
                    mid = (p + 0.5) * tau / P
                    md.addConstr(v <= f(mid) + df(mid) * (mu - mid)
                                 + big_m * (2 - z - ctx.pwl_w[i, l, k, p]),
                                 name=f"zeta_rel_{i}_{l}_{j}_{k}_{p}")
            else:
                mu_r = tau / 2.0 if form == "pwl" else float(ctx.tangent_ref[i, l]) * tau
                md.addConstr(v <= f(mu_r) + df(mu_r) * (mu - mu_r) + big_m * (1 - z),
                             name=f"zeta_rel_{i}_{l}_{j}_{k}")


# ===========================================================================
# General constraints and problem equations (model-agnostic)
# ===========================================================================
def add_assignment_rows(ctx: FleetModel) -> None:
    """One activity per vehicle and day, and every mission served by its vehicles every day.

    Eqs. a_one_activity and a_coverage; the depot counts as activity 0. Mission ``j`` is
    served by exactly ``d[j, k]`` vehicles on day ``k`` (spec, Assignment Constraints).
    """
    md, F, M, T = ctx.model, ctx.F, ctx.M, ctx.T
    x, d = ctx.x, ctx.d

    for i in range(F):
        for k in range(T):
            md.addConstr(gp.quicksum(x[i, j, k] for j in range(M + 1)) <= 1,
                         name=f"assign_{i}_{k}")
    for j in range(1, M + 1):
        for k in range(T):
            md.addConstr(gp.quicksum(x[i, j, k] for i in range(F)) == int(d[j - 1, k]),
                         name=f"demand_{j}_{k}")


def add_depot_rows(ctx: FleetModel) -> None:
    """A component is repaired or replaced only on a depot day, and not both.

    Eq. a_depot: ``x^m + x^r <= x[i, 0, k]``; a binary that is not built leaves the row, and
    a cell with neither gets none. Several components of one vehicle may be served on the
    same day.
    """
    md = ctx.model
    for i in range(ctx.F):
        for l in range(ctx.L):
            if not (ctx.allow_repair[i, l] or ctx.allow_replacement[i, l]):
                continue
            for k in range(ctx.Tv(i, l)):      # every cycle: x^m + x^{r,c} <= x_{i0k}
                md.addConstr(ctx.xm(i, l, k) + ctx.xr(i, l, k) <= ctx.x[i, 0, ctx.vday(k)],
                             name=f"depot_{i}_{l}_{k}")


def add_symmetry_rows(ctx: FleetModel) -> None:
    """Order the vehicles of each class of identical vehicles by their depot days.

    Eq. a_symmetry, spec "Symmetry-Breaking Rows": ``f_{i_a} >= f_{i_{a+1}}`` for the
    consecutive members of each class, with ``f_i = sum_k (T + 1 - k) x[i, 0, k]`` over the
    real days ``k = 1, ..., T`` (index ``k - 1`` in the code). Built only with the run option
    ``symmetry_breaking``.
    """
    md, T = ctx.model, ctx.T
    for members in ctx.symmetry_classes:
        for a in range(len(members) - 1):
            i, j = members[a], members[a + 1]
            md.addConstr(gp.quicksum((T - k) * (ctx.x[i, 0, k] - ctx.x[j, 0, k])
                                     for k in range(T)) >= 0,
                         name=f"sym_{i}_{j}")


def add_damage_penalty_rows(ctx: FleetModel, penalty_type: str) -> None:
    """Rows of the damage penalty ``u``, one per vehicle and day; none if ``u`` is not built.

    Eqs. a_u_inf and a_u_quad. The quadratic row is a rotated second-order cone
    and needs no ``NonConvex``. On an operating day, vehicle ``i`` has one row per
    ``c = 1, ..., C_i``, ``C_i = max_l C_il``, that reads the copy ``((c - 1) mod C_il) + 1`` of
    each cell (spec, "Cycles of a Cell"); the row ``c = 1`` is the row of the other sections.
    """
    if ctx.u_var is None:
        return
    md, F, L, T = ctx.model, ctx.F, ctx.L, ctx.T
    u, mu = ctx.u_var, ctx.mu_var
    if penalty_type not in ("inf_norm", "quadratic"):
        raise ValueError(f"penalty_type must be 'inf_norm' or 'quadratic'; got {penalty_type!r}.")
    for i in range(F):
        C_i = max(ctx.C(i, l) for l in range(L))
        for k in range(T):
            for c in range(C_i if k >= ctx.H1 else 1):
                days = [ctx.cday(c % ctx.C(i, l), k) for l in range(L)]
                name = f"u_{i}_{k}" if c == 0 else f"u_{i}_{k}_c{c}"
                if penalty_type == "inf_norm":
                    md.addConstr(u >= gp.quicksum(mu[i, l, days[l]] for l in range(L)),
                                 name=name)
                else:
                    md.addQConstr(
                        u >= gp.quicksum(mu[i, l, days[l]] * mu[i, l, days[l]] for l in range(L)),
                        name=name)


def build_objective(ctx: FleetModel, cfg, opts: dict) -> None:
    """Set the objective of the mode ``objective_mode`` (Eqs. a_daycost, a_phases, a_objective).

    The cost of day index ``k`` is ``C_M`` per depot day, ``C_R z`` where ``z`` is
    built and ``C_rep x^r`` where replacement is allowed. The term ``C_D u`` is
    added once, and only if ``u`` is built. At a cell with ``C > 1`` the repair and
    replacement terms of an operating day are the mean over its ``C`` cycles (Eq. cy_cost).
    """
    md, F, L, T = ctx.model, ctx.F, ctx.L, ctx.T
    C_M, C_D = float(cfg.C_M), float(cfg.C_D)
    C_R = np.asarray(cfg.C_R, dtype=float)
    C_rep = np.asarray(cfg.C_rep, dtype=float)

    J_init = gp.LinExpr()
    J_op = gp.LinExpr()
    for k in range(T):
        step_cost = C_M * gp.quicksum(ctx.x[i, 0, k] for i in range(F))
        for i in range(F):
            for l in range(L):
                C = ctx.C(i, l) if k >= ctx.H1 else 1
                for c in range(C):
                    kc = ctx.cday(c, k)                     # day k of cycle c + 1
                    if (i, l, kc) in ctx.z_var:
                        coef = float(C_R[i, l])
                        step_cost += (coef if C == 1 else coef / C) * ctx.z_var[i, l, kc]
                    if ctx.r_rep is not None and (i, l, kc) in ctx.r_rep:
                        coef = float(C_rep[i, l])
                        step_cost += (coef if C == 1 else coef / C) * ctx.r_rep[i, l, kc]
        if k < ctx.H1:
            J_init += step_cost
        else:
            J_op += step_cost

    mode = str(opts["objective_mode"])
    if mode == "total":
        objective = J_init + J_op
    elif mode == "operating_average":
        objective = (1.0 / ctx.H2) * J_op
    elif mode == "evaluation_total":
        E = int(opts["evaluation_horizon"])
        objective = J_init + ((E - ctx.H1) / ctx.H2) * J_op
    else:
        raise ValueError(
            "objective_mode must be 'total', 'operating_average' or "
            f"'evaluation_total'; got {mode!r}."
        )
    if ctx.u_var is not None:
        objective = objective + C_D * ctx.u_var
    md.setObjective(objective, GRB.MINIMIZE)


# ===========================================================================
# Results
# ===========================================================================
def status_string(code: int) -> str:
    return {
        GRB.OPTIMAL: "optimal",
        GRB.TIME_LIMIT: "time_limit",
        GRB.SUBOPTIMAL: "suboptimal",
        GRB.INTERRUPTED: "interrupted",
        GRB.SOLUTION_LIMIT: "solution_limit",
        GRB.NODE_LIMIT: "node_limit",
        GRB.ITERATION_LIMIT: "iteration_limit",
        GRB.INFEASIBLE: "infeasible",
        GRB.INF_OR_UNBD: "inf_or_unbounded",
        GRB.UNBOUNDED: "unbounded",
    }.get(code, f"gurobi_status_{code}")


def collapse_selector(arr, *, empty_as_none: bool = False):
    """A per-cell (F, L) selector array: one string if every cell agrees, else a nested list.

    The result holds Python strings only, no NumPy objects. With ``empty_as_none``
    an empty string becomes ``None`` (spec, "Result Dictionary").
    """
    values = [[str(v) for v in row] for row in np.asarray(arr)]
    if empty_as_none:
        values = [[None if v == "" else v for v in row] for row in values]
    flat = {v for row in values for v in row}
    if len(flat) == 1:
        return next(iter(flat))
    return values


def transitory_repair_cost(mu, g_mu, m, mu_0, anchor_mu_0, rho, ard1, H1: int) -> np.ndarray:
    """Repair cost ``z`` on the transitory days, computed after the solve (Eq. c_zpost).

    Returns an array ``(F, L, H1)``: ``rho (mu_{k-1} - g_{k-1})`` on a repair day,
    ``0`` otherwise, with ``g = 0`` at an ardinf cell and the initial values at
    the first day.
    """
    mu, g_mu, m = (np.asarray(a, dtype=float) for a in (mu, g_mu, m))
    mu_0, anchor_mu_0 = np.asarray(mu_0, dtype=float), np.asarray(anchor_mu_0, dtype=float)
    out = np.zeros(mu.shape[:2] + (H1,))
    for k in range(H1):
        mu_prev = mu_0 if k == 0 else mu[:, :, k - 1]
        g_prev = anchor_mu_0 if k == 0 else g_mu[:, :, k - 1]
        g_prev = np.where(ard1, g_prev, 0.0)
        out[:, :, k] = np.where(m[:, :, k] > 0.5, rho * (mu_prev - g_prev), 0.0)
    return out


def peak_damage(mu, penalty_type: str, mu_cycles=None, cycles=None, H1: int = 0) -> float:
    """The value of ``u`` recomputed from ``mu`` (Eq. c_u).

    With ``mu_cycles`` ``(F, L, C_max, H2)`` and ``cycles`` ``(F, L)``, a vehicle has one value per
    ``c = 1, ..., C_i`` on an operating day, reading the copy ``((c - 1) mod C_il) + 1`` of each
    cell (spec, "Cycles of a Cell"); ``mu`` holds the transitory days and cycle 1.
    """
    mu = np.asarray(mu, dtype=float)
    if penalty_type not in ("inf_norm", "quadratic"):
        raise ValueError(f"penalty_type must be 'inf_norm' or 'quadratic'; got {penalty_type!r}.")

    def peak(array):
        return float(np.max(np.sum(array if penalty_type == "inf_norm" else array * array,
                                   axis=1)))

    if mu_cycles is None or cycles is None or int(np.max(cycles)) <= 1:
        return peak(mu)
    mu_cycles = np.asarray(mu_cycles, dtype=float)
    cycles = np.asarray(cycles, dtype=np.int64)
    best = peak(mu)
    for i in range(mu.shape[0]):
        for c in range(int(cycles[i].max())):
            array = mu[i].copy()                                  # (L, T)
            for l in range(mu.shape[1]):
                if cycles[i, l] > 1:
                    array[l, H1:] = mu_cycles[i, l, c % cycles[i, l], :]
            best = max(best, peak(array[None]))
    return best


def cost_report(x, r, z, C_M, C_R, C_rep, C_D, u, H1: int, H2: int, evaluation_horizon) -> dict:
    """The cost report of the result, from the arrays of the solution.

    Eqs. a_daycost and a_phases on ``x``, ``r`` and ``z`` (zero where ``NaN``),
    and ``P_E`` of Eq. d_projected for ``evaluation_horizon``, if given.
    """
    C_R, C_rep = np.asarray(C_R, dtype=float), np.asarray(C_rep, dtype=float)
    z0 = np.where(np.isnan(z), 0.0, z)
    T = x.shape[2]
    step_costs = np.zeros(T)
    for k in range(T):
        step_costs[k] = (C_M * x[:, 0, k].sum()
                         + (C_R * z0[:, :, k]).sum()
                         + (C_rep * r[:, :, k]).sum())
    J_init = float(step_costs[:H1].sum())
    J_op = float(step_costs[H1:].sum())
    J_op_average = J_op / H2
    u, C_D = float(u), float(C_D)
    penalty = C_D * u
    if evaluation_horizon is None:
        projected = evaluation = None
    else:
        projected = J_init + (int(evaluation_horizon) - H1) * J_op_average
        evaluation = projected + penalty
    return {
        "step_costs": step_costs,
        "J_initialization": J_init,
        "J_op": J_op,
        "J_op_average": J_op_average,
        "peak_damage": u,
        "damage_penalty": penalty,
        "operating_objective": J_op_average + penalty,
        "J_total": J_init + J_op + penalty,
        "projected_evaluation_cost": projected,
        "evaluation_objective": evaluation,
        "component_costs": {"C_M": float(C_M), "C_D": C_D, "C_R": C_R, "C_rep": C_rep},
    }


_CYCLE_KEYS = ("mu_cycles", "v_cycles", "R_cycles", "K_cycles",
               "g_mu_cycles", "g_v_cycles", "g_R_cycles", "g_K_cycles",
               "r_cycles", "z_cycles", "idle_cycles")
_SOLUTION_KEYS = ("x", "m", "r", "idle", "mu", "v", "z", "R", "K",
                  "g_mu", "g_v", "g_R", "g_K",
                  "y_mu", "y_v", "y_R", "y_K", "y_g_mu", "y_g_v", "y_g_R", "y_g_K", "u")
_COST_KEYS = ("step_costs", "J_initialization", "J_op", "J_op_average", "peak_damage",
              "damage_penalty", "operating_objective", "J_total",
              "projected_evaluation_cost", "evaluation_objective", "component_costs")


def _read_values(variables, shape) -> np.ndarray:
    """Values of a dict of variables keyed by index tuples; ``NaN`` where a key is absent."""
    values = np.full(shape, np.nan)
    for key, var in variables.items():
        if len(key) == 3 and len(shape) == 3 and key[2] >= shape[2]:
            continue                                  # a virtual day of a cycle >= 2
        values[key] = var.X
    return values


def _read_cycle_values(variables, shape) -> np.ndarray:
    """Values of the variables of the operating days as ``(F, L, C_max, H2)``; ``NaN`` elsewhere.

    The key ``(i, l, k)`` with ``k >= H1`` is day ``H1 + h`` of cycle ``c``, with
    ``k = H1 + c H2 + h`` (0-based); ``shape = (F, L, C_max, H1, H2)`` as a tuple.
    """
    F, L, C_max, H1, H2 = shape
    values = np.full((F, L, C_max, H2), np.nan)
    for (i, l, k), var in variables.items():
        if k >= H1:
            c, h = divmod(k - H1, H2)
            values[i, l, c, h] = var.X
    return values


def cycle_arrays(ctx: FleetModel, cycles, x, m) -> dict:
    """The keys ``*_cycles`` of the result (spec, "Result Dictionary"), for ``C_max > 1``.

    Entry ``(i, l, c, h)`` is the value of cycle ``c + 1`` on day ``H1 + h + 1``; ``NaN`` for
    ``c >= C_il`` and where the key without the suffix is ``NaN``. ``x`` and ``m`` are the
    arrays of the result; the binaries ``r_cycles`` are 0 where ``x^r`` is not built.
    """
    F, L, H1, H2 = ctx.F, ctx.L, ctx.H1, ctx.H2
    C_max = int(np.max(cycles))
    shape = (F, L, C_max, H1, H2)
    out = {
        "mu_cycles": _read_cycle_values(ctx.mu_var, shape),
        "v_cycles": _read_cycle_values(ctx.state_vars["v"], shape),
        "R_cycles": _read_cycle_values(ctx.state_vars["R"], shape),
        "K_cycles": _read_cycle_values(ctx.state_vars["K"], shape),
        "g_mu_cycles": _read_cycle_values(ctx.anchor_vars["mu"], shape),
        "g_v_cycles": _read_cycle_values(ctx.anchor_vars["v"], shape),
        "g_R_cycles": _read_cycle_values(ctx.anchor_vars["R"], shape),
        "g_K_cycles": _read_cycle_values(ctx.anchor_vars["K"], shape),
        "z_cycles": _read_cycle_values(ctx.z_var, shape),
    }
    r = np.full((F, L, C_max, H2), np.nan)
    for i in range(F):
        for l in range(L):
            r[i, l, :int(cycles[i, l]), :] = 0.0
    if ctx.r_rep is not None:
        built = _read_cycle_values(ctx.r_rep, shape)
        r = np.where(np.isnan(built), r, np.clip(np.rint(built), 0.0, 1.0))
    out["r_cycles"] = r
    out["idle_cycles"] = x[:, 0, H1:][:, None, None, :] - m[:, :, None, H1:] - r
    return out


def mean_over_cycles(values, cycle_values, cycles, H1: int) -> np.ndarray:
    """``values`` with the operating days of each cell replaced by the mean over its cycles.

    The cost of an operating day is the mean cost of one repetition (Eq. cy_cost). ``NaN`` of
    ``values`` stays; a cycle value ``NaN`` counts as 0.
    """
    out = np.array(values, dtype=float)
    for i in range(out.shape[0]):
        for l in range(out.shape[1]):
            C = int(cycles[i, l])
            if C > 1:
                mean = np.nan_to_num(cycle_values[i, l, :C, :]).mean(axis=0)
                out[i, l, H1:] = np.where(np.isnan(out[i, l, H1:]), np.nan, mean)
    return out


def _read_binary_values(variables, shape) -> np.ndarray:
    """Values of binary variables rounded to exactly 0 or 1 (Gurobi's integrality tolerance).

    ``NaN`` stays where a key is absent.
    """
    return np.clip(np.rint(_read_values(variables, shape)), 0.0, 1.0)


def extract_solution(ctx: FleetModel, cfg) -> dict:
    """The result dictionary of the spec ("Result Dictionary") without the reports.

    ``solve_mixed`` adds ``performance``, ``optimization_progress``, ``warm_start``
    and ``relaxation_warm_start``, and calls each builder's ``extract`` hook. The
    solution arrays and the cost report are ``None`` if Gurobi found no solution.
    """
    md = ctx.model
    F, M, L, T, H1, H2 = ctx.F, ctx.M, ctx.L, ctx.T, ctx.H1, ctx.H2
    cycles = cycles_of(cfg)
    model = np.asarray(cfg.model).astype(str)
    try:
        bound = finite_or_none(md.ObjBound)
    except (AttributeError, gp.GurobiError):
        bound = None

    out = {
        "status": status_string(md.Status),
        "objective": None, "mip_gap": None, "bound": bound,
        "F": F, "M": M, "L": L, "H1": H1, "H2": H2, "T": T, "H": cfg.H,
        "model": model.tolist(),
        "component_names": list(cfg.component_names),
        "tau": np.asarray(cfg.tau, dtype=float),
        "mu_0": np.asarray(cfg.mu_0, dtype=float),
        "v_0": np.asarray(cfg.v_0, dtype=float),
        "bound_method": collapse_selector(
            np.where(model == "rainflow", cfg.bound_method, ""), empty_as_none=True),
        "repair_model": collapse_selector(cfg.repair_model),
        "reliability_impl": collapse_selector(cfg.reliability_impl),
        "encoding": collapse_selector(cfg.encoding),
        "objective_mode": ctx.opts["objective_mode"],
        "evaluation_horizon": ctx.opts["evaluation_horizon"],
        "cycles": cycles,
    }
    multi = int(np.max(cycles)) > 1               # some cell has C > 1: the keys *_cycles exist
    if int(md.SolCount) == 0:
        out.update({key: None for key in _SOLUTION_KEYS + _COST_KEYS})
        if multi:
            out.update({key: None for key in _CYCLE_KEYS})
        return out

    out["objective"] = float(md.ObjVal)
    try:
        out["mip_gap"] = finite_or_none(md.MIPGap)
    except (AttributeError, gp.GurobiError):
        out["mip_gap"] = None

    shape = (F, L, T)
    x = _read_binary_values(ctx.x, (F, M + 1, T))
    m = np.nan_to_num(_read_binary_values(ctx.m_rep, shape))      # 0 where x^m is not built
    r = (np.nan_to_num(_read_binary_values(ctx.r_rep, shape)) if ctx.r_rep is not None
         else np.zeros(shape))
    mu = _read_values(ctx.mu_var, shape)
    z = _read_values(ctx.z_var, shape)
    g_mu = _read_values(ctx.anchor_vars["mu"], shape)
    out.update({
        "x": x, "m": m, "r": r,
        "idle": x[:, 0, :][:, None, :] - m - r,
        "mu": mu,
        "v": _read_values(ctx.state_vars["v"], shape),
        "z": z,
        "R": _read_values(ctx.state_vars["R"], shape),
        "K": _read_values(ctx.state_vars["K"], shape),
        "g_mu": g_mu,
        "g_v": _read_values(ctx.anchor_vars["v"], shape),
        "g_R": _read_values(ctx.anchor_vars["R"], shape),
        "g_K": _read_values(ctx.anchor_vars["K"], shape),
    })
    for q in TRACKED_QUANTITIES:        # start of the repetition, (F, L); NaN where not tracked
        out[f"y_{q}"] = _read_values(ctx.start_vars[q], (F, L))
        out[f"y_g_{q}"] = _read_values(ctx.start_anchor_vars[q], (F, L))

    if str(ctx.opts["objective_mode"]) == "operating_average":
        # z is not built on the transitory days; Eq. c_zpost, only where z is built at all
        # (C_R > 0 and allow_repair); elsewhere z stays NaN on every day
        C_R = np.asarray(cfg.C_R, dtype=float)
        ard1 = np.asarray(cfg.repair_model).astype(str) == "ard1"
        has_z = (C_R > 0) & np.asarray(ctx.allow_repair, dtype=bool)
        z[:, :, :H1] = np.where(
            has_z[:, :, None],
            transitory_repair_cost(mu, g_mu, m, ctx.initial["mu"], ctx.anchor_start["mu"],
                                   ctx.rho, ard1, H1),
            np.nan,
        )

    if multi:
        out.update(cycle_arrays(ctx, cycles, x, m))
        # Eq. cy_cost: the cost of an operating day is the mean over the cycles of a cell
        r_cost = mean_over_cycles(r, out["r_cycles"], cycles, H1)
        z_cost = mean_over_cycles(z, out["z_cycles"], cycles, H1)
        out["u"] = peak_damage(mu, str(cfg.penalty_type), out["mu_cycles"], cycles, H1)
    else:
        r_cost, z_cost = r, z
        out["u"] = peak_damage(mu, str(cfg.penalty_type))
    out.update(cost_report(x, r_cost, z_cost, float(cfg.C_M), cfg.C_R, cfg.C_rep,
                           float(cfg.C_D), out["u"], H1, H2, ctx.opts["evaluation_horizon"]))
    return out


# ===========================================================================
# Assembly: build a whole fleet from the registered cell builders
# ===========================================================================
def _load_builders(names) -> None:
    """Import the module of each model in ``names`` so that it registers its cell builder.

    The module is ``fleet_management.degradation_model.<name>``. Done lazily to
    avoid a circular import (the modules import this one). A model without a
    module is reported by ``get_cell_builder``.
    """
    for name in names:
        if name in CELL_BUILDERS:
            continue
        module = f"fleet_management.degradation_model.{name}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as error:
            if error.name != module:
                raise


def build_fleet(cfg, opts: dict, model_name: str = "fleet_management") -> FleetModel:
    """Shared skeleton + one block of rows per cell, in the building order of the spec."""
    present = sorted({str(m) for m in np.asarray(cfg.model).ravel()})
    _load_builders(present)
    for name in present:
        get_cell_builder(name)           # fails before any Gurobi object exists

    ctx = build_context(cfg, opts, model_name)
    ctx.symmetry_classes = [list(members) for members in (getattr(cfg, "symmetry_classes", None) or [])]

    # per-model preparation (variables of the model's own quantities, solver flags)
    for name in present:
        get_cell_builder(name).prepare(ctx, cfg, ctx.cells_of(name), opts)

    # gurobi_params is set after every other option (spec, run options): a prepare hook
    # may have set a flag such as NonConvex, so the user's entries are applied again.
    for key, val in (opts["gurobi_params"] or {}).items():
        ctx.model.setParam(key, val)

    # objective and the rows that do not depend on the model
    build_objective(ctx, cfg, opts)
    add_assignment_rows(ctx)
    add_depot_rows(ctx)
    if opts.get("symmetry_breaking", False):
        add_symmetry_rows(ctx)
    add_damage_penalty_rows(ctx, str(cfg.penalty_type))

    # per-cell blocks
    for i in range(cfg.F):
        for l in range(cfg.L):
            dispatch_cell(ctx, i, l)
    return ctx


def _model_statistics(model) -> dict:
    """Size and work entries of ``performance`` (spec, "Reports").

    An entry that Gurobi does not give is ``None``.
    """
    model.update()

    def read(getter):
        try:
            return getter()
        except (AttributeError, TypeError, gp.GurobiError):
            return None

    def indicator_count():
        return sum(int(item.GenConstrType == GRB.GENCONSTR_INDICATOR)
                   for item in model.getGenConstrs())

    return {
        "gurobi_version": read(lambda: ".".join(str(v) for v in gp.gurobi.version())),
        "variables": read(lambda: int(model.NumVars)),
        "continuous_variables": read(lambda: int(model.NumVars - model.NumIntVars)),
        "integer_variables": read(lambda: int(model.NumIntVars)),
        "binary_variables": read(lambda: int(model.NumBinVars)),
        "linear_constraints": read(lambda: int(model.NumConstrs)),
        "general_constraints": read(lambda: int(model.NumGenConstrs)),
        "indicator_constraints": read(indicator_count),
        "quadratic_constraints": read(lambda: int(model.NumQConstrs)),
        "nonzeros": read(lambda: int(model.NumNZs)),
        "solutions_found": read(lambda: int(model.SolCount)),
        "gurobi_runtime_seconds": read(lambda: float(model.Runtime)),
        "branch_and_bound_nodes": read(lambda: float(model.NodeCount)),
        "simplex_iterations": read(lambda: float(model.IterCount)),
        "barrier_iterations": read(lambda: float(model.BarIterCount)),
        "work_units": read(lambda: float(model.Work)),
    }


def solve_mixed(cfg, *, warm_start=None, warm_start_mode: str = "start") -> dict:
    """Build, warm start, optimise and extract one fleet; return the whole result.

    The cells may use different degradation models; each cell is built by the
    builder registered for its model. The run options are ``cfg.options``. The
    result is the dictionary of the spec ("Result Dictionary"), reports included.
    """
    _check_warm_start_mode(warm_start_mode)

    backend_start = time.perf_counter()
    opts = resolve_run_options(cfg)
    construction_start = time.perf_counter()
    ctx = build_fleet(cfg, opts)
    ctx.model.update()
    apply_search_controls(ctx)
    ctx.model.update()
    warm_start_diagnostics = apply_binary_warm_start(ctx, warm_start, warm_start_mode)
    warm_start_diagnostics = complete_binary_warm_start(
        ctx.model, warm_start, warm_start_diagnostics, warm_start_mode
    )
    relaxation_diagnostics = {
        "enabled": False,
        "status": "disabled",
        "relaxation_objective": None,
        "values_copied": 0,
        "runtime_seconds": None,
    }
    if opts["relaxation_warm_start"]:
        if warm_start_diagnostics["applied"]:
            relaxation_diagnostics.update({"enabled": True, "status": "skipped"})
        else:
            relaxation_diagnostics = apply_relaxation_warm_start(
                ctx.model,
                time_limit=opts["relaxation_time_limit"],
            )
    construction_seconds = time.perf_counter() - construction_start

    optimizer_start = time.perf_counter()
    callback = _initialize_progress(
        ctx.model, opts["progress_interval_seconds"]
    )
    ctx.model.optimize(callback)
    _append_final_progress(ctx.model)
    optimizer_seconds = time.perf_counter() - optimizer_start

    extraction_start = time.perf_counter()
    out = extract_solution(ctx, cfg)
    out["optimization_progress"] = list(ctx.model._optimization_progress)
    out["warm_start"] = warm_start_diagnostics
    out["relaxation_warm_start"] = relaxation_diagnostics
    for name in sorted({str(m) for m in np.asarray(cfg.model).ravel()}):
        hook = getattr(get_cell_builder(name), "extract", None)
        if hook is not None:
            hook(ctx, cfg, out)
    extraction_seconds = time.perf_counter() - extraction_start

    performance = _model_statistics(ctx.model)
    performance.update({
        "model_construction_seconds": construction_seconds,
        "optimizer_call_seconds": optimizer_seconds,
        "solution_extraction_seconds": extraction_seconds,
        "backend_wall_seconds": time.perf_counter() - backend_start,
        "requested_time_limit_seconds": float(ctx.model.Params.TimeLimit),
        "requested_mip_gap": float(ctx.model.Params.MIPGap),
        "threads": int(ctx.model.Params.Threads),
        "seed": int(ctx.model.Params.Seed),
    })
    out["performance"] = performance
    # Release native resources, including an active LogFile handle on Windows,
    # after all solution and diagnostic information has been extracted.
    ctx.model.dispose()
    return out
