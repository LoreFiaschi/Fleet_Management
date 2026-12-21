"""Polish of a solution before it is checked (spec, section "Polish of a Solution").

Gurobi accepts a binary within ``IntFeasTol`` of 0 or 1, and a binary inside a big-M row can move
a tracked state by ``IntFeasTol * M_s``. The polish removes this slack:

1. every binary is rounded to exactly 0 or 1 (``x``, ``m``, ``r``, ``r_cycles``), and ``idle`` is
   recomputed from them;
2. every tracked state is recomputed from the rounded binaries: the reference trajectory of the
   rows of the dynamics with every inequality replaced by an equality, from the initial values,
   the starting anchors and the replacement values (``greedy_warm_start._reference_trajectory``
   is the same trajectory with ``y = s_H1``). The state is then the smallest value that the rows
   allow;
3. the start of the repetitions ``y`` of a cell is the smallest solution of the start rows and
   the loop rows, ``y = max(s_H1, Phi(y))``, with ``Phi`` the map of the operating phase (all
   its cycles). ``Phi`` is affine, so the least fixed point is found by iteration, and by the
   solution of the linear system on the components that the map binds if the iteration is slow.
   If no fixed point exists (the cell grows over a repetition) the largest iterate is kept, and
   the loop check reports the growth;
4. ``z`` is the smallest value that its row allows (Eq. a_z): ``x^m rho max(0, mu_{k-1} - g_{k-1})``,
   kept ``NaN`` where the result has ``NaN``;
5. ``u`` is recomputed from the polished means (Eq. c_u).

The reliability rows, the side rows and the bound ``v_max_user`` are then checked on the
polished states with ``FeasibilityTol`` (``polish_row_violations``).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from fleet_management.greedy_warm_start import _cell_quantities, _cell_rows, _profiles, _row_cap

_ITERATIONS = 300
_Y_KEYS = {"mu": "y_mu", "v": "y_v", "R": "y_R", "K": "y_K"}
_STATE_KEYS = ("mu", "v", "R", "K", "g_mu", "g_v", "g_R", "g_K")
_TRACKED_KEYS = (set(_STATE_KEYS) | {"z"} | {"y_" + key for key in _STATE_KEYS}
                 | {key + "_cycles" for key in _STATE_KEYS + ("z",)})


def _advance(item: dict, s: float, g: float, k: int, replaced: bool, repaired: bool,
             mission: int):
    """One day of the reference trajectory of a quantity: ``(s, g)`` after day ``k``."""
    if replaced:
        s = item["new"]
        g = s
    elif repaired:
        if item["anchored"]:
            s = item["factor"] * s + (1.0 - item["factor"]) * g
            g = s
        else:
            s = item["factor"] * s
    elif mission >= 0:
        s += float(item["increment"][mission, k])
    else:
        s += float(item["off"][k])
    return s, g


def _least_fixed_point(A: np.ndarray, b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Least ``y >= h`` with ``y >= A y + b`` for a monotone affine map (``A >= 0``).

    Iterates ``y <- max(h, A y + b)`` from ``h``. If it has not settled, tries each set ``S`` of
    components bound by the map (the others stay at ``h``), solves the linear system on ``S`` and
    keeps the smallest verified fixed point. Without one (the map grows over a repetition), returns
    ``h``, so that the loop rows report the growth ``Phi(h) - h`` of one repetition.
    """
    y = h.copy()
    for _ in range(_ITERATIONS):
        new = np.maximum(h, A @ y + b)
        settled = bool(np.all(new - y <= 1e-15 * (1.0 + np.abs(y))))
        y = new
        if settled:
            return y
    n = len(h)
    best = None
    for mask in itertools.product((False, True), repeat=n):
        S = [i for i in range(n) if mask[i]]
        N = [i for i in range(n) if not mask[i]]
        z = h.copy()
        if S:
            lhs = np.eye(len(S)) - A[np.ix_(S, S)]
            rhs = b[S] + (A[np.ix_(S, N)] @ h[N] if N else 0.0)
            try:
                z[S] = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                continue
        residual = np.max(np.abs(z - np.maximum(h, A @ z + b)) / (1.0 + np.abs(z)))
        if residual <= 1e-12 and np.all(np.isfinite(z)) and (best is None or z.sum() < best.sum()):
            best = z
    return h.copy() if best is None else best


def _cell_series(cfg, x, m, r, rc, i: int, l: int, item: dict):
    """Polished trajectory of one quantity of cell ``(i, l)``.

    Returns ``(pre, cycles, y)``: ``pre`` the list of ``(s, g)`` of the days ``0 .. H1 - 1``,
    ``cycles`` one list of ``(s, g)`` per cycle over the operating days, and ``y`` the start
    ``(y, y_g)`` of the repetitions.
    """
    H1, H2, T = cfg.H1, cfg.H2, cfg.T
    served = x[i, 1:, :]
    mission = np.where(served.sum(axis=0) > 0.5, served.argmax(axis=0), -1)
    anchored = item["anchored"]
    s = item["start"]
    g = item["anchor"] if anchored else 0.0
    pre = []
    for k in range(H1):
        s, g = _advance(item, s, g, k, r[i, l, k] > 0.5, m[i, l, k] > 0.5, int(mission[k]))
        pre.append((s, g))
    C = 1 if rc is None else int(cfg.cycles[i, l])
    if C == 1 or rc is None:
        days = [[(k, r[i, l, k] > 0.5) for k in range(H1, T)]]
    else:
        days = [[(H1 + h, rc[i, l, c, h] > 0.5) for h in range(H2)] for c in range(C)]

    def operate(y, yg, store=None):
        s, g = y, yg
        for cycle in days:
            out = []
            for k, replaced in cycle:
                s, g = _advance(item, s, g, k, replaced, m[i, l, k] > 0.5, int(mission[k]))
                out.append((s, g))
            if store is not None:
                store.append(out)
        return s, g

    h = np.array([s, g]) if anchored else np.array([s])
    if anchored:
        base = np.array(operate(0.0, 0.0))
        A = np.stack([np.array(operate(1.0, 0.0)) - base, np.array(operate(0.0, 1.0)) - base], axis=1)
    else:
        base = np.array([operate(0.0, 0.0)[0]])
        A = np.array([[operate(1.0, 0.0)[0] - base[0]]])
    y = _least_fixed_point(A, base, h)
    cycles: list = []
    operate(float(y[0]), float(y[1]) if anchored else 0.0, cycles)
    return pre, cycles, (float(y[0]), float(y[1]) if anchored else math.nan)


def polish_result(cfg, result: dict) -> tuple[dict, dict]:
    """The polished copy of ``result`` and a report of the polish (module docstring).

    The report has ``binary_rounding`` (the largest distance of a binary from the integer it is
    rounded to), ``max_state_change`` (per key, the largest ``|polished - saved|`` over the finite
    entries) and ``violations`` (the rows that the polished states break, with ``FeasibilityTol``;
    ``polish_row_violations``). Keys that the result does not hold stay absent.
    """
    F, M, L, T, H1, H2 = cfg.F, cfg.M, cfg.L, cfg.T, cfg.H1, cfg.H2
    out = dict(result)
    rounding = 0.0

    def rounded(key):
        nonlocal rounding
        value = result.get(key)
        if value is None:
            return None
        raw = np.asarray(value, dtype=float)
        valid = np.isfinite(raw)
        near = np.rint(np.where(valid, raw, 0.0))
        rounding = max(rounding, float(np.max(np.abs(np.where(valid, raw, 0.0) - near),
                                               initial=0.0)))
        return np.where(valid, near, np.nan)

    x, m, r = rounded("x"), rounded("m"), rounded("r")
    rc = rounded("r_cycles")
    for key, array in (("x", x), ("m", m), ("r", r), ("r_cycles", rc)):
        if array is not None:
            out[key] = array
    r_use = np.zeros((F, L, T)) if r is None else r
    rc_use = None
    if int(np.max(cfg.cycles)) > 1:
        rc_use = np.nan_to_num(rc, nan=0.0) if rc is not None else np.repeat(
            r_use[:, :, None, H1:], int(np.max(cfg.cycles)), axis=2)
    if result.get("idle") is not None:
        x0 = x[:, 0, :][:, None, :]
        out["idle"] = x0 - m - r_use
        if result.get("idle_cycles") is not None and rc_use is not None:
            idle_cycles = x0[..., H1:][:, :, None, :] - m[:, :, None, H1:] - rc_use
            out["idle_cycles"] = np.where(np.isnan(np.asarray(result["idle_cycles"], dtype=float)),
                                          np.nan, idle_cycles)

    profiles = _profiles(cfg)
    c_max = int(np.max(cfg.cycles))
    arrays = {}                                   # key -> array to overwrite (copied on first use)

    def target(key, shape):
        if key not in arrays:
            value = result.get(key)
            arrays[key] = None if value is None else np.array(value, dtype=float)
            if arrays[key] is not None and arrays[key].shape != shape:
                arrays[key] = None
        return arrays[key]

    series = {}                                   # (i, l, q) -> (pre, cycles, y, item)
    for i in range(F):
        for l in range(L):
            for item in _cell_quantities(cfg, i, l, profiles):
                q = item["q"]
                pre, cycles, y = _cell_series(cfg, x, m, r_use, rc_use, i, l, item)
                series[i, l, q] = (pre, cycles, y, item)
                first = cycles[0] if cycles else []
                values = [p[0] for p in pre] + [p[0] for p in first]
                anchors = [p[1] for p in pre] + [p[1] for p in first]
                for key, vals, start in ((q, values, y[0]), ("g_" + q, anchors, y[1])):
                    if key.startswith("g_") and not item["anchored"]:
                        continue
                    array = target(key, (F, L, T))
                    if array is not None:
                        array[i, l, :] = vals
                    ykey = ("y_" + key) if key.startswith("g_") else _Y_KEYS[key]
                    yarr = target(ykey, (F, L))
                    if yarr is not None:
                        yarr[i, l] = start
                    if cfg.cycles[i, l] > 1:
                        carr = target(key + "_cycles", (F, L, c_max, H2))
                        if carr is not None:
                            for c, cycle in enumerate(cycles):
                                carr[i, l, c, :] = [p[0] if not key.startswith("g_") else p[1]
                                                    for p in cycle]

    mu = target("mu", (F, L, T))
    g_mu = target("g_mu", (F, L, T))
    # the repair cost: the smallest value that Eq. a_z allows (Eq. c_zpost); NaN stays NaN
    for key, in_cycles in (("z", False), ("z_cycles", True)):
        raw = result.get(key)
        if raw is None:
            continue
        z = np.array(raw, dtype=float)
        for i in range(F):
            for l in range(L):
                if in_cycles and cfg.cycles[i, l] <= 1:
                    continue
                pre, cycles, y, item = series[i, l, "mu"]
                rho = float(cfg.rho[i, l])
                anchored = item["anchored"]
                chain_mu = [item["start"]] + [p[0] for p in pre]
                chain_g = [item["anchor"] if anchored else 0.0] + [p[1] if anchored else 0.0
                                                                   for p in pre]
                day_cycles = cycles if cycles else []
                lasts = [(y[0], y[1] if anchored else 0.0)]
                for cycle in day_cycles:
                    lasts.append((cycle[-1][0], cycle[-1][1] if anchored else 0.0))
                if not in_cycles:
                    for k in range(T):
                        if math.isnan(z[i, l, k]):
                            continue
                        if k < H1:
                            prev_mu, prev_g = chain_mu[k], chain_g[k]
                        elif k == H1:
                            prev_mu, prev_g = y[0], y[1] if anchored else 0.0
                        else:
                            cell = day_cycles[0][k - H1 - 1]
                            prev_mu, prev_g = cell[0], cell[1] if anchored else 0.0
                        z[i, l, k] = (float(m[i, l, k]) * max(0.0, rho * (prev_mu - prev_g))
                                      if m is not None else z[i, l, k])
                else:
                    for c, cycle in enumerate(day_cycles):
                        for h in range(H2):
                            if math.isnan(z[i, l, c, h]):
                                continue
                            if h == 0:
                                prev_mu, prev_g = lasts[c]
                            else:
                                prev_mu = cycle[h - 1][0]
                                prev_g = cycle[h - 1][1] if anchored else 0.0
                            z[i, l, c, h] = float(m[i, l, H1 + h]) * max(
                                0.0, rho * (prev_mu - prev_g))
        out[key] = z

    for key, value in arrays.items():
        if value is not None:
            out[key] = value
    if mu is not None and result.get("u") is not None:
        out["u"] = _peak_damage(cfg, out["mu"], out.get("mu_cycles"))

    change = {}
    for key, value in out.items():
        before = result.get(key)
        if (key not in _TRACKED_KEYS or before is None or not isinstance(value, np.ndarray)):
            continue
        a, b = np.asarray(value, dtype=float), np.asarray(before, dtype=float)
        if a.shape != b.shape:
            continue
        both = np.isfinite(a) & np.isfinite(b)
        change[key] = float(np.max(np.abs(a - b), where=both, initial=0.0))
    if "u" in out and result.get("u") is not None:
        change["u"] = abs(float(out["u"]) - float(result["u"]))
    info = {"applied": True, "binary_rounding": rounding, "max_state_change": change}
    info["violations"] = polish_row_violations(cfg, series, profiles, x)
    return out, info


def _peak_damage(cfg, mu, mu_cycles) -> float:
    """``u`` of Eq. c_u from the means (the cycles as in ``base.peak_damage``)."""
    mu = np.asarray(mu, dtype=float)
    quadratic = str(cfg.penalty_type) == "quadratic"

    def peak(array):
        return float(np.max(np.sum(array * array if quadratic else array, axis=1)))

    cycles = np.asarray(cfg.cycles, dtype=np.int64)
    best = peak(mu)
    if mu_cycles is None or int(cycles.max()) <= 1:
        return best
    mu_cycles = np.asarray(mu_cycles, dtype=float)
    for i in range(mu.shape[0]):
        for c in range(int(cycles[i].max())):
            array = mu[i].copy()
            for l in range(mu.shape[1]):
                if cycles[i, l] > 1:
                    array[l, cfg.H1:] = mu_cycles[i, l, c % cycles[i, l], :]
            best = max(best, peak(array[None]))
    return best


def polish_row_violations(cfg, series: dict, profiles: dict, x=None,
                          tolerance: float | None = None) -> list:
    """The reliability row, the side row and ``v_max_user`` that the polished states break.

    One record per cell, row and day with a violation above ``tolerance`` (default
    ``FeasibilityTol`` of the input): ``row``, ``i``, ``l``, ``k`` (0-based day), ``cycle``
    (1-based, ``None`` in the transitory phase and at a cell with one cycle), ``quantity`` and
    ``violation``.

    At a Bernstein cell the row uses ``config.row_support`` (the constant ``b`` with the run option
    ``bernstein_support = "constant"``, the unconditional ``b_0`` with ``"schedule"``). With
    ``"schedule"`` and the rounded schedule ``x``, each mission ``j`` that the vehicle serves on some
    day adds, on every day, the row of the support ``b_{lj}`` (``config.mission_support``) and the side
    row ``mu <= tau - c_j`` (rows ``reliability_schedule`` and ``side_schedule``, with the key
    ``mission``); a served mission with ``2 c_j >= tau`` breaks the row ``zero_support_mission``.
    """
    from fleet_management.config import mission_support, row_support
    from fleet_management.degradation_model.rainflow import row_constants, schedule_constants
    from fleet_management.validation.tolerance import gurobi_tolerances

    tol = gurobi_tolerances(cfg)[0] if tolerance is None else float(tolerance)
    records = []
    H1 = cfg.H1
    for i in range(cfg.F):
        for l in range(cfg.L):
            if (i, l, "mu") not in series:
                continue
            rows = _cell_rows(cfg, i, l, profiles)
            tau = float(cfg.tau[i, l])
            bernstein = (str(cfg.model[i, l]) == "rainflow"
                         and str(cfg.bound_method[i, l]) == "bernstein")
            if bernstein:                         # greedy_warm_start reads support_const only
                c = row_constants("bernstein", tau, float(cfg.epsilon[i, l]),
                                  float(row_support(cfg)[i, l]))
                rows.update(c2=c["c2"], c1=c["c1"], side=c["mu_side"])
            sched = None
            if (bernstein and x is not None
                    and (getattr(cfg, "options", None) or {}).get("bernstein_support",
                                                                  "constant") == "schedule"):
                sched = schedule_constants(tau, float(cfg.epsilon[i, l]),
                                           float(row_support(cfg)[i, l]),
                                           mission_support(cfg)[i, l, :])
                served = np.asarray(x)[i, 1:, :].max(axis=1) > 0.5
            days = []                                           # (k, cycle, {q: s})
            pre, cycles = series[i, l, "mu"][0], series[i, l, "mu"][1]
            quantities = {q: series[i, l, q] for q in ("mu", "v", "R", "K") if (i, l, q) in series}
            for k in range(H1):
                days.append((k, None, {q: v[0][k][0] for q, v in quantities.items()}))
            multi = cfg.cycles[i, l] > 1
            for c in range(len(cycles)):
                for h in range(len(cycles[c])):
                    days.append((H1 + h, c + 1 if multi else None,
                                 {q: v[1][c][h][0] for q, v in quantities.items()}))

            def add(row, k, c, q, value, **extra):
                if value > tol:
                    records.append({"row": row, "i": i, "l": l, "k": None if k is None else int(k),
                                    "cycle": c, "quantity": q, "violation": float(value), **extra})

            q_row = rows["q"]
            for k, c, state in days:
                if rows["kind"] == "cap":
                    add("reliability", k, c, q_row, state[q_row] - rows["cap"])
                else:
                    cap = float(_row_cap(state["mu"], tau, rows["c2"], rows["c1"], rows["form"],
                                         rows["tangent_ref"], cfg.pwl_points))
                    add("reliability", k, c, q_row, state[q_row] - cap)
                    add("side", k, c, "mu", state["mu"] - rows["side"])
                if math.isfinite(rows["v_max_user"]):
                    add("v_max_user", k, c, "v", state["v"] - rows["v_max_user"])
                if sched is not None:
                    kappa = math.log(1.0 / float(cfg.epsilon[i, l]))
                    for j in sched["rows"]:
                        if not served[j]:
                            continue
                        cj = sched["c"][j]
                        cap = float(_row_cap(state["mu"], tau, 1.0 / (2.0 * kappa), -cj / kappa,
                                             rows["form"], rows["tangent_ref"], cfg.pwl_points))
                        add("reliability_schedule", k, c, "v", state["v"] - cap, mission=j + 1)
                        add("side_schedule", k, c, "mu", state["mu"] - (tau - cj), mission=j + 1)
            if sched is not None:
                for j in sched["zero"]:
                    if served[j]:
                        add("zero_support_mission", None, None, "v",
                            max(sched["c"][j] * 2.0 - tau, 0.0) + 2.0 * tol, mission=j + 1)
    return records
