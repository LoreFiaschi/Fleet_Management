"""Structural validator of a saved result (spec, section "Structural Validator").

``validate`` reads the two files, checks, writes the report and returns it.
``check_result`` runs the checks on a ``FleetConfig`` and a result dictionary without
files; the dashboards call it. ``read_result``, imported from ``solver``, reads a result
file of ``solve()``.
"""

import json
import os
from pathlib import Path

import numpy as np
import yaml

from fleet_management.config import INPUT_EXTENSIONS, FleetConfig, load_config, read_input
from fleet_management.solver import RESULT_EXTENSIONS, read_result
from fleet_management.validation.polish import polish_result
from fleet_management.validation.tolerance import (
    binary_tolerance,
    cost_tolerance,
    gurobi_tolerances,
    report_tolerance,
    resolve_tolerance,
    state_tolerance,
)

REPORT_EXTENSIONS = (".yaml", ".yml", ".json")
LOOP_KEYS = ("mu", "v", "R", "K", "g_mu", "g_v", "g_R", "g_K")
SIZE_KEYS = ("F", "M", "L", "H1", "H2")
CYCLE_STATE_KEYS = ("mu", "v", "R", "K", "g_mu", "g_v", "g_R", "g_K", "z", "idle")


def has_cycles(cfg: FleetConfig) -> bool:
    """Whether some cell has ``C > 1`` cycles (spec, section "Cycles of a Cell")."""
    return bool(np.any(cfg.cycles > 1))


def cycle_mask(cfg: FleetConfig) -> np.ndarray:
    """Boolean ``F x L x C_max`` array: entry ``(i, l, c)`` is true for ``c < C_il`` (0-based)."""
    c_max = int(np.max(cfg.cycles))
    return np.arange(c_max)[None, None, :] < cfg.cycles[:, :, None]


def check_cycle_keys(cfg: FleetConfig, result: dict) -> None:
    """Raise a ValueError if a result of an input with ``C > 1`` lacks a key of the cycles.

    Spec, section "Structural Validator" (bullet "Cycles"). The keys ``r_cycles`` and
    ``z_cycles`` are required, ``idle_cycles`` if the result has ``idle``, and ``q_cycles``
    for every tracked quantity ``q`` whose key holds a number at a cell with ``C > 1``.
    The shape of a key is ``F x L x C_max x H2``.
    """
    if not has_cycles(cfg):
        return
    c_max = int(np.max(cfg.cycles))
    shape = (cfg.F, cfg.L, c_max, cfg.H2)
    multi = cfg.cycles > 1
    needed = ["r", "z"]
    if result.get("idle") is not None:
        needed.append("idle")
    for key in LOOP_KEYS:
        value = result.get(key)
        if value is not None and np.isfinite(np.asarray(value, dtype=float)[multi]).any():
            needed.append(key)
    for key in needed:
        value = result.get(f"{key}_cycles")
        if value is None:
            raise ValueError(
                f"the input has cells with cycles > 1 but the result has no '{key}_cycles' "
                f"(shape {shape}); the checks of those cells need the values of every cycle."
            )
        if np.shape(value) != shape:
            raise ValueError(
                f"result array '{key}_cycles' has shape {np.shape(value)}; the input gives {shape}."
            )


def last_cycle_values(cfg: FleetConfig, result: dict, key: str):
    """Value of ``key`` on day ``T`` of the last cycle of each cell, an ``F x L`` array, or None.

    At a cell with ``C = 1`` it is the entry of day ``T`` of ``key``; at a cell with
    ``C > 1`` the entry ``(C - 1, H2 - 1)`` of ``key_cycles``. None if the result has no
    such key.
    """
    value = result.get(key)
    if value is None:
        return None
    last = np.array(np.asarray(value, dtype=float)[:, :, cfg.T - 1])
    if has_cycles(cfg):
        cycles = np.asarray(result[f"{key}_cycles"], dtype=float)
        for i, l in zip(*np.nonzero(cfg.cycles > 1)):
            last[i, l] = cycles[i, l, cfg.cycles[i, l] - 1, cfg.H2 - 1]
    return last


def check_sizes(cfg: FleetConfig, result: dict) -> None:
    """Raise a ValueError if the result does not fit the input.

    Spec, section "Structural Validator", table "Errors".
    """
    if result.get("x") is None:
        raise ValueError("the result has no solution: 'x' is missing or null.")

    for key in SIZE_KEYS:
        saved = result.get(key)
        if saved is None or int(saved) != getattr(cfg, key):
            raise ValueError(
                f"'{key}' differs between the result ({saved}) and the input "
                f"({getattr(cfg, key)})."
            )

    F, M, L, T = cfg.F, cfg.M, cfg.L, cfg.T
    shapes = {"x": (F, M + 1, T), "step_costs": (T,)}
    for key in ("m", "r", "idle", "mu", "v", "z", "R", "K", "g_mu", "g_v", "g_R", "g_K"):
        shapes[key] = (F, L, T)
    for key in ("tau", "mu_0", "v_0"):
        shapes[key] = (F, L)
    for key, shape in shapes.items():
        value = result.get(key)
        if value is not None and np.shape(value) != shape:
            raise ValueError(
                f"result array '{key}' has shape {np.shape(value)}; the input gives {shape}."
            )

    for key in ("m", "r", "mu", "z", "u", "objective"):
        if result.get(key) is None:
            raise ValueError(f"the result has 'x' but no '{key}'.")
    check_cycle_keys(cfg, result)

    for key in ("x", "m", "r", "idle"):
        value = result.get(key)
        if value is not None and not np.all(np.isfinite(value)):
            raise ValueError(f"result array '{key}' has a non-finite entry.")


def recomputed_objective(cfg: FleetConfig, result: dict) -> float:
    """Recompute the objective of the saved schedule (spec, Eqs. a_daycost to a_objective)."""
    x, r = (np.asarray(result[key], dtype=float) for key in ("x", "r"))
    z = np.nan_to_num(np.asarray(result["z"], dtype=float), nan=0.0)
    if has_cycles(cfg):
        # Eq. cy_cost: at a cell with C > 1 the repair and replacement terms of an operating
        # day are the mean over the cycles of the cost of one repetition.
        mask = cycle_mask(cfg)[..., None]
        z, r = np.array(z), np.array(r)
        for key, base in (("z_cycles", z), ("r_cycles", r)):
            cycles = np.nan_to_num(np.asarray(result[key], dtype=float), nan=0.0)
            mean = np.where(mask, cycles, 0.0).sum(axis=2) / cfg.cycles[:, :, None]
            multi = cfg.cycles > 1
            base[..., cfg.H1:][multi] = mean[multi]

    day = cfg.C_M * x[:, 0, :].sum(axis=0) + np.einsum("il,ilk->k", cfg.C_R, z)
    day = day + np.einsum("il,ilk->k", np.where(cfg.allow_replacement, cfg.C_rep, 0.0), r)
    J_init, J_op = float(day[:cfg.H1].sum()), float(day[cfg.H1:].sum())

    penalty = cfg.C_D * float(result["u"]) if cfg.C_D > 0 else 0.0
    mode = cfg.options["objective_mode"]
    if mode == "total":
        return J_init + J_op + penalty
    if mode == "operating_average":
        return J_op / cfg.H2 + penalty
    E = cfg.options["evaluation_horizon"]
    return J_init + (E - cfg.H1) / cfg.H2 * J_op + penalty


def start_values(result: dict, key: str):
    """Saved start of the repetitions ``y_<key>`` as an ``F x L`` float array, or None.

    None if the result has no such key or the key holds no number (a result written
    before the start variables existed).
    """
    value = result.get(f"y_{key}")
    if value is None:
        return None
    y = np.asarray(value, dtype=float)
    return y if np.isfinite(y).any() else None


def _loop_cell_violations(value, H1: int, T: int, y=None, last=None) -> np.ndarray | None:
    """Violation of the loop row of one quantity at every cell, an ``F x L`` array.

    NaN and null are skipped (spec, check loop_q): such a cell has violation 0, and a null
    quantity gives ``None``. With the start ``y``: ``max{0, q_T - y, q_H1 - y}``. Without it:
    ``max{0, q_T - q_H1}``. ``last`` is the ``F x L`` value on day ``T`` of the last cycle
    (``last_cycle_values``); without it, the entry of day ``T`` is read.
    """
    if value is None:
        return None
    q = np.asarray(value, dtype=float)
    q_T = q[:, :, T - 1] if last is None else last
    if y is None:
        excess = q_T - q[:, :, H1 - 1]
    else:
        excess = np.fmax(q_T - y, q[:, :, H1 - 1] - y)
    return np.fmax(excess, 0.0)             # fmax skips NaN


def _loop_violation(value, H1: int, T: int, y=None) -> float:
    """Largest violation of the loop row of one quantity over the cells (spec, check loop_q)."""
    cells = _loop_cell_violations(value, H1, T, y)
    return 0.0 if cells is None else float(cells.max())


def check_result(cfg: FleetConfig, result: dict, tol: float | None = None,
                 polish: bool = True) -> dict:
    """Check a result against its input without files and return the report.

    Spec, section "Structural Validator": the checks, their order and the report keys.
    The tolerance of a check is ``tol`` if it is a number, else the key ``tolerance`` of the
    input block ``validation``, else a default per check from the Gurobi tolerances
    (``validation/tolerance.py``). A check over several cells passes if no cell exceeds
    its own tolerance; it reports the largest violation and the tolerance at that cell.

    With ``polish`` (the default) the result is polished first (``validation/polish.py``): the
    binaries become exactly 0 or 1 and the continuous part is recomputed from them. The check
    ``binary`` reads the saved binaries against ``IntFeasTol`` (the tolerance of Gurobi for a
    binary), and every other check reads the polished result with ``FeasibilityTol`` alone
    (``tol`` and the key ``tolerance`` of the input still replace it). The report holds the key
    ``polish`` (the polish report, with the rows that the polished states break and, for
    information, the largest violation of the unpolished result under the old tolerances);
    ``passed`` is false if the polished states break a row. With ``polish=False`` the saved
    values are checked as they are, with the tolerances of ``tolerance.py``.
    """
    check_sizes(cfg, result)
    single = resolve_tolerance(cfg, tol)
    reported = single                                    # the tolerance that the report names
    info = None
    raw_binary = None
    if polish:
        raw = [np.asarray(result[key], dtype=float) for key in ("x", "m", "r")]
        if has_cycles(cfg):
            raw.append(np.where(cycle_mask(cfg)[..., None],
                                np.asarray(result["r_cycles"], dtype=float), 0.0))
        raw_binary = max(float(np.max(np.minimum(np.abs(a), np.abs(a - 1.0)))) for a in raw)
        tol_raw_binary = binary_tolerance(cfg, single)
        unpolished = check_result(cfg, result, tol, polish=False)
        result, info = polish_result(cfg, result)
        info["unpolished"] = {"passed": unpolished["passed"],
                              "max_violation": unpolished["max_violation"],
                              "tolerance": unpolished["tolerance"]}
        if single is None:
            single = gurobi_tolerances(cfg)[0]            # FeasibilityTol alone
    x, m, r = (np.asarray(result[key], dtype=float) for key in ("x", "m", "r"))
    x0 = x[:, 0, :][:, None, :]
    cycles = has_cycles(cfg)
    if cycles:
        # the entries of cycles c > C_il are NaN: only the cycles of the cell count
        valid = cycle_mask(cfg)[..., None]
        r_cycles = np.where(valid, np.asarray(result["r_cycles"], dtype=float), 0.0)
        x0_cycles = x[:, 0, cfg.H1:][:, None, None, :]
        m_cycles = m[..., cfg.H1:][:, :, None, :]

    checks = []

    def add(name, violation, tolerance=None):
        """One check; ``violation`` and ``tolerance`` are numbers or arrays of the same shape."""
        violation = np.asarray(violation, dtype=float)
        tolerance = np.broadcast_to(np.asarray(tolerance, dtype=float), violation.shape)
        worst = int(np.argmax(violation))
        checks.append(
            {
                "name": name,
                "passed": bool(np.all(violation <= tolerance)),
                "violation": float(violation.ravel()[worst]),
                "tolerance": float(tolerance.ravel()[worst]),
            }
        )

    tol_binary = binary_tolerance(cfg, single)
    binary_arrays = [x, m, r] + ([r_cycles] if cycles else [])
    if polish:                                        # the saved binaries, against IntFeasTol
        add("binary", raw_binary, tol_raw_binary)
    else:
        add("binary", max(float(np.max(np.minimum(np.abs(a), np.abs(a - 1.0))))
                          for a in binary_arrays), tol_binary)
    add("one_activity", max(0.0, float(np.max(x.sum(axis=1) - 1.0))), tol_binary)
    add("mission_coverage", float(np.max(np.abs(x[:, 1:, :].sum(axis=0) - cfg.d))), tol_binary)

    add("eligibility", max(0.0, float(np.max(x[:, 1:, :], initial=0.0,
                                             where=~cfg.eligible[:, :, None]))), tol_binary)

    depot_gating = max(0.0, float(np.max(m + r - x0)))
    depot_gating = max(depot_gating, float(np.max(r, initial=0.0, where=~cfg.allow_replacement[:, :, None])),
                       float(np.max(m, initial=0.0, where=~cfg.allow_repair[:, :, None])))
    if cycles:
        depot_gating = max(depot_gating, float(np.max(m_cycles + r_cycles - x0_cycles)),
                           float(np.max(r_cycles, initial=0.0,
                                        where=~cfg.allow_replacement[:, :, None, None]
                                        & np.ones_like(r_cycles, dtype=bool))))
    add("depot_gating", depot_gating, tol_binary)

    if result.get("idle") is not None:
        idle = np.asarray(result["idle"], dtype=float)
        violation = float(np.max(np.abs(idle - (x0 - m - r))))
        if cycles:
            idle_cycles = np.asarray(result["idle_cycles"], dtype=float)
            violation = max(violation, float(np.max(
                np.abs(idle_cycles - (x0_cycles - m_cycles - r_cycles)), initial=0.0,
                where=valid & np.ones_like(idle_cycles, dtype=bool))))
        add("idle", violation, tol_binary)

    for key in LOOP_KEYS:
        cells = _loop_cell_violations(result.get(key), cfg.H1, cfg.T, start_values(result, key),
                                      last_cycle_values(cfg, result, key))
        if cells is None:                             # a null quantity: no violation
            cells = np.zeros((cfg.F, cfg.L))
        add(f"loop_{key}", cells, state_tolerance(cfg, key, single))

    saved = float(result["objective"])
    recomputed = recomputed_objective(cfg, result)
    add("objective", max(0.0, recomputed - saved) / max(1.0, abs(saved)),
        cost_tolerance(cfg, single))

    report = {
        "status": result.get("status"),
        "solver_objective": saved,
        "recomputed_objective": recomputed,
        "tolerance": report_tolerance(cfg, reported),
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
        "max_violation": max(check["violation"] for check in checks),
    }
    if polish:
        report["polish"] = info
        row_violation = max((v["violation"] for v in info["violations"]), default=0.0)
        report["passed"] = report["passed"] and not info["violations"]
        report["max_violation"] = max(report["max_violation"], row_violation)
    return report


def validate(
    input_path: str,
    results_path: str,
    validation_path: str = "validation.yaml",
    tol: float | None = None,
    polish: bool = True,
) -> dict:
    """
    Check a saved result against its input and write the report (spec, "Structural Validator").

    The optimiser is not called. The status of the result is echoed, not checked.

    Parameters
    ----------
    input_path : str
        Path to the input file of the solve.

    results_path : str
        Path to the result file written by ``solve()``.

    validation_path : str
        Path to save the validation report (.yaml, .yml or .json). A path without
        extension gets ".yaml"; the folder is created.

    tol : float, optional
        One tolerance for every check: a check passes if its violation is at most ``tol``.
        If ``None``, the key ``tolerance`` of the input block ``validation`` is used, else
        a default per check from the Gurobi tolerances of the input (``tolerance.py``).

    polish : bool
        If ``True`` (default), polish the result before the checks (``check_result``); if
        ``False``, check the saved values with the tolerances of ``tolerance.py``.

    Returns
    -------
    dict
        Validation report.
    """

    # --- File checks ---
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    results_file = Path(results_path)
    if not results_file.exists():
        raise FileNotFoundError(f"Result file not found: {results_path}")

    if input_file.suffix.lower() not in INPUT_EXTENSIONS:
        raise ValueError(
            f"Unsupported input file type '{input_file.suffix}'. "
            f"Supported types: {list(INPUT_EXTENSIONS)}"
        )
    if results_file.suffix.lower() not in RESULT_EXTENSIONS:
        raise ValueError(
            f"Unsupported result file type '{results_file.suffix}'. "
            f"Supported types: {list(RESULT_EXTENSIONS)}"
        )

    validation_file = _resolve_validation_path(validation_path)
    if validation_file.suffix.lower() not in REPORT_EXTENSIONS:
        raise ValueError(
            f"Unsupported validation file type '{validation_file.suffix}'. "
            f"Supported types: {list(REPORT_EXTENSIONS)}"
        )

    validation_dir = validation_file.parent
    validation_dir.mkdir(parents=True, exist_ok=True)

    if not os.access(validation_dir, os.W_OK):
        raise PermissionError(f"Validation directory is not writable: {validation_dir}")

    # --- Read, check and write ---
    cfg = load_config(read_input(input_file))
    report = check_result(cfg, read_result(results_file), tol, polish)
    _save_validation_report(report, validation_file)

    return report


def _resolve_validation_path(validation_path) -> Path:
    """Resolve validation path and add .yaml if no extension is given."""

    if validation_path is None:
        return Path("validation.yaml")

    path = Path(validation_path)

    if path.suffix == "":
        path = path.with_suffix(".yaml")

    return path


def _save_validation_report(report: dict, path: Path) -> None:
    """Save validation report as YAML or JSON."""

    if path.suffix.lower() in (".yaml", ".yml"):
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(report, f, sort_keys=False)

    elif path.suffix.lower() == ".json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)

    else:
        raise ValueError(f"Unsupported validation file type: {path.suffix}")
