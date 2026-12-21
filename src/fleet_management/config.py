"""
Fleet-management input: reader, key checks, broadcasting and consistency checks.

``read_input`` reads one input file (YAML, JSON or HDF5; spec section "Input File
Schema") into a mapping.  ``load_config`` turns a mapping into a ``FleetConfig``:

* The keys are checked first: rejected, unknown, required (spec sections "Rejected
  Keys" and "Input Specification").
* Each selector, cell value and profile is broadcast to its canonical shape, (F, L)
  or (F, L, M, H), and read only at the cells where its key applies (spec sections
  "Input Specification" and "Increment Profiles and the Phase Lookup").
* The checks of the spec section "Consistency Checks" run, then the derived fields
  are set: the Bernstein support constant and the natural ranges of the states.

Every error is a ``ValueError`` that names the key and, for a cell value, the cell.
An input that is not a mapping raises ``TypeError``; a value that is ignored raises
a ``UserWarning``.  The module imports only the standard library, numpy and scipy
(``yaml`` and ``h5py`` are imported inside the reader, and the caps of
``degradation_model.inverse_gaussian`` and ``degradation_model.gamma`` inside their
checks; both modules load without Gurobi), so it runs without Gurobi.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.special import ndtri


# ---------------------------------------------------------------------------
# Keys and options
# ---------------------------------------------------------------------------
SUPPORTED_MODELS = ("gaussian", "inverse_gaussian", "wiener", "gamma", "rainflow")
RAINFLOW_BOUNDS = ("markov", "cantelli", "hoeffding", "bernstein", "chernoff")
REPAIR_MODELS = ("ardinf", "ard1")
RELIABILITY_IMPLS = ("exact", "tangent", "pwl")
ENCODINGS = ("bigm", "indicator")
PENALTY_TYPES = ("inf_norm", "quadratic")
OBJECTIVE_MODES = ("total", "operating_average", "evaluation_total")
BRANCH_FAMILIES = ("replacement", "repair", "depot", "mission", "other")
PARTITION_MODES = ("none", "vehicles", "days")
BERNSTEIN_SUPPORTS = ("constant", "schedule")

# Off-mission profile keys (spec "Increment Profiles and the Phase Lookup"); ``gamma_beta_off``
# is a cell value.
OFF_KEYS = ("mu_off", "v_off", "support_off", "cgf_off")

REQUIRED_KEYS = ("F", "M", "H", "model", "tau", "epsilon", "rho", "mu_0", "mu",
                 "C_M", "C_R", "C_rep", "C_D")

_ABSENT = object()      # marks a key that is not in the input (null is a value, not absence)

RELAXATION_ROW_NAMES = ("v1", "v2", "v3")

RUN_OPTION_DEFAULTS = {
    "verbose": 1,
    "mip_gap": 0.1,
    "time_limit": 3600.0,
    "fast": False,
    "gurobi_params": None,
    "objective_mode": "total",
    "evaluation_horizon": None,
    "progress_interval_seconds": 5.0,
    "relaxation_warm_start": False,
    "relaxation_time_limit": 60.0,
    "symmetry_breaking": False,
    "relaxation_rows": False,
    "relaxation_row_set": ("v1", "v2", "v3"),
    "v3_offmission": "daily",
    "v3_form": "plus",
    "mean_dynamics": "rows",
    "validation": None,
    "branch_priority": None,
    "partition": "none",
    "partition_parts": 4,
    "vehicle_groups": None,
    "partition_place": None,
    "bernstein_support": "constant",
}

# The keys of the specification tables, in table order.
CANONICAL_KEYS = (
    "F", "M", "L", "H", "vehicles_per_mission", "vehicles_per_mission_trans", "eligible",
    "model", "repair_model", "bound_method", "reliability_impl", "encoding",
    "component_names",
    "tau", "epsilon", "tangent_ref", "pwl_points",
    "rho", "anchor_mu_0", "anchor_v_0", "anchor_R_0", "anchor_K_0",
    "mu_0", "v_0", "support_0", "R_0", "cgf_0",
    "replacement_mu", "replacement_v", "support_new", "R_new", "cgf_new",
    "replacement_as_new", "allow_replacement", "allow_repair", "cycles",
    "mu", "v", "support", "cgf", "s_chernoff", "gamma_beta",
    "mu_trans", "v_trans", "support_trans", "cgf_trans", "gamma_beta_trans",
    "mu_off", "v_off", "support_off", "cgf_off", "gamma_beta_off",
    "mu_off_trans", "v_off_trans", "support_off_trans", "cgf_off_trans",
    "sigma", "eta", "v_max_user", "gamma_beta_0", "gamma_beta_new",
    "C_M", "C_R", "C_rep", "C_D", "penalty_type",
) + tuple(RUN_OPTION_DEFAULTS)

# Rejected keys with the message of the specification, section "Rejected Keys".
_REJECTED_ROWS = (
    (("maintenance_type",),
     "Use 'repair_model'. Its values are 'ardinf' (the repair reduces the whole level) and "
     "'ard1' (it reduces the level accumulated since the last intervention). In a file written "
     "with 'maintenance_type', the value 'ARD1' corresponds to 'ardinf', and the value 'ARA1' "
     "to 'ard1'."),
    (("tail_bound", "method"),
     "Use 'bound_method'; its values are 'markov', 'cantelli', 'hoeffding', 'bernstein' and "
     "'chernoff'."),
    (("formulation",),
     "Use 'reliability_impl'. The value 'exact' keeps its meaning. The value 'lp' corresponds "
     "to 'tangent' with 'tangent_ref' equal to 0."),
    (("beta",),
     "Use 'gamma_beta'. It is a rate, and 'beta' is a scale: 'gamma_beta' equals 1/'beta'."),
    (("alpha_inc",),
     "The Gamma increments are given by the mean 'mu' and the rate 'gamma_beta'. The shape of "
     "an increment is 'mu' times 'gamma_beta'."),
    (("gamma_beta_bound",),
     "Remove it. The formulation computes the smallest rate of each cell from the rates of "
     "the cell."),
    (("gamma_calibration_method",),
     "Remove it. The formulation has no calibration step."),
    (("b_inc",), "Use 'support': the width of the range of the increment."),
    (("b_0",), "Use 'support_0': the width of the range of the initial damage."),
    (("b_new",),
     "Use 'support_new': the width of the range of the damage after a replacement."),
    (("n_workers", "warm_start"),
     "Remove them. Parallel runs and warm starts between horizons are options of the sweep "
     "functions."),
    (("depot_capacity",),
     "Remove it. The availability of the depot is not limited at fleet level."),
    (("C_P",), "Remove it. The loop constraint is a hard constraint and has no penalty."),
    (("C_S",), "Use 'C_D', with the same meaning."),
    (("alpha",), "Use 'tau', with the same meaning."),
    (("xi", "repair_rho"), "Use 'rho', with the same meaning."),
    (("mu_new",), "Use 'replacement_mu', with the same meaning."),
    (("v_new",), "Use 'replacement_v', with the same meaning."),
)
REJECTED_KEYS = {key: message for keys, message in _REJECTED_ROWS for key in keys}


def _check_keys(data) -> None:
    """Check the keys of an input: rejected, unknown, required (before any array is read)."""
    if not isinstance(data, dict):
        raise TypeError("input data must be a mapping (dict).")
    for key in data:
        if key in REJECTED_KEYS:
            raise ValueError(f"key '{key}' is not accepted. {REJECTED_KEYS[key]}")
    unknown = sorted(str(key) for key in data if key not in CANONICAL_KEYS)
    if unknown:
        raise ValueError(f"unknown key(s) {unknown}; "
                         f"the canonical keys are: {', '.join(CANONICAL_KEYS)}.")
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"missing required key(s): {', '.join(repr(k) for k in missing)}.")


# ---------------------------------------------------------------------------
# Normalized representation
# ---------------------------------------------------------------------------
@dataclass
class FleetConfig:
    """A checked input in the canonical shapes of the specification.

    Selectors are (F, L) object arrays of str, '' where the key does not apply.
    Cell values are (F, L) float64 arrays, NaN where the key does not apply.
    Operating profiles are (F, L, M, H2) arrays and transitory profiles
    (F, L, M, H1), expanded eagerly; a profile is None if its key is absent.
    Off-mission profiles (``mu_off``, ``v_off``, ``support_off``, ``cgf_off``) are
    (F, L, H2) arrays, zeros where the key is absent or does not apply; their transitory
    profiles (F, L, H1) are None if absent.  ``off_profile`` gives them after the phase lookup.
    ``eligible`` is (F, M) bool; ``allow_repair`` and ``allow_replacement`` are (F, L) bool.
    The numbers of vehicles per mission are int64 arrays: ``vehicles_per_mission`` (M, H2),
    ``vehicles_per_mission_trans`` (M, H1), None if absent, and ``d`` (M, T), the values
    after the phase lookup (column k - 1 is day k).
    """
    F: int
    M: int
    L: int
    H: object                       # int or [H1, H2] as written
    H1: int
    H2: int
    T: int
    component_names: list = field(default_factory=list)
    # vehicles per mission (M, H2), (M, H1) and, after the phase lookup, (M, T)
    vehicles_per_mission: np.ndarray = None
    vehicles_per_mission_trans: Optional[np.ndarray] = None
    d: np.ndarray = None
    # selectors (F, L)
    model: np.ndarray = None
    repair_model: np.ndarray = None
    bound_method: np.ndarray = None
    reliability_impl: np.ndarray = None  # form that is built: 'exact' at a linear row
    encoding: np.ndarray = None
    # cell values (F, L)
    tau: np.ndarray = None
    epsilon: np.ndarray = None
    tangent_ref: np.ndarray = None
    rho: np.ndarray = None
    anchor_mu_0: np.ndarray = None
    anchor_v_0: np.ndarray = None
    anchor_R_0: np.ndarray = None
    anchor_K_0: np.ndarray = None
    mu_0: np.ndarray = None
    v_0: np.ndarray = None
    support_0: np.ndarray = None
    R_0: np.ndarray = None
    cgf_0: np.ndarray = None
    replacement_mu: np.ndarray = None
    replacement_v: np.ndarray = None
    support_new: np.ndarray = None
    R_new: np.ndarray = None
    cgf_new: np.ndarray = None
    s_chernoff: np.ndarray = None
    sigma: np.ndarray = None
    eta: np.ndarray = None
    v_max_user: np.ndarray = None   # NaN where not given
    gamma_beta_0: np.ndarray = None   # NaN where not given
    gamma_beta_new: np.ndarray = None  # NaN where not given
    gamma_beta_off: np.ndarray = None  # NaN where not given
    # flags: (F, M) eligibility and (F, L) repair and replacement
    eligible: np.ndarray = None
    allow_repair: np.ndarray = None
    allow_replacement: np.ndarray = None
    cycles: np.ndarray = None       # (F, L) int64, number of cycles of each cell
    C_R: np.ndarray = None
    C_rep: np.ndarray = None
    # scalars
    pwl_points: int = None
    replacement_as_new: bool = None
    C_M: float = None
    C_D: float = None
    penalty_type: str = None
    # operating profiles (F, L, M, H2)
    mu: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None
    support: Optional[np.ndarray] = None
    cgf: Optional[np.ndarray] = None
    gamma_beta: Optional[np.ndarray] = None
    # transitory profiles (F, L, M, H1)
    mu_trans: Optional[np.ndarray] = None
    v_trans: Optional[np.ndarray] = None
    support_trans: Optional[np.ndarray] = None
    cgf_trans: Optional[np.ndarray] = None
    gamma_beta_trans: Optional[np.ndarray] = None
    # off-mission profiles (F, L, H2) and transitory ones (F, L, H1)
    mu_off: Optional[np.ndarray] = None
    v_off: Optional[np.ndarray] = None
    support_off: Optional[np.ndarray] = None
    cgf_off: Optional[np.ndarray] = None
    mu_off_trans: Optional[np.ndarray] = None
    v_off_trans: Optional[np.ndarray] = None
    support_off_trans: Optional[np.ndarray] = None
    cgf_off_trans: Optional[np.ndarray] = None
    options: dict = field(default_factory=dict)   # the run options, defaults filled
    # derived (F, L), set by _derive
    support_const: Optional[np.ndarray] = None    # Bernstein support constant b
    support_base: Optional[np.ndarray] = None     # Bernstein support b_0 of the unconditional row (option schedule)
    range_mu: Optional[np.ndarray] = None         # natural ranges of the states
    range_v: Optional[np.ndarray] = None
    range_R: Optional[np.ndarray] = None
    range_K: Optional[np.ndarray] = None
    # classes of identical vehicles (spec "Symmetry-Breaking Rows"), set by load_config:
    # lists of vehicle indices in increasing order, only classes with at least two vehicles
    symmetry_classes: list = field(default_factory=list)

    @property
    def models(self) -> list:
        return sorted(set(self.model.ravel().tolist())) if self.model is not None else []


# ---------------------------------------------------------------------------
# Scalars
# ---------------------------------------------------------------------------
def _integer(value, name: str) -> int:
    """An integer; a float with an integer value is accepted, a bool is not."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"'{name}' must be an integer (got {value!r}).")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    raise ValueError(f"'{name}' must be an integer (got {value!r}).")


def _number(value, name: str) -> float:
    """A real number (not a bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"'{name}' must be a number (got {value!r}).")
    return float(value)


def _flag(value, name: str) -> bool:
    """``true`` or ``false``."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"'{name}' must be true or false (got {value!r}).")
    return bool(value)


def _flags(data: dict, key: str, rows: int, cols: int, per_column: bool) -> np.ndarray:
    """A flag, or an array of flags, as (rows, cols) bool; absent means true everywhere.

    Shapes: a flag, (rows, cols) and, with ``per_column``, (cols,) tiled over the rows.
    """
    if key not in data:
        return np.ones((rows, cols), dtype=bool)
    accepted = f"a flag, ({cols},) or ({rows},{cols})" if per_column else \
        f"a flag or ({rows},{cols})"
    try:
        arr = np.asarray(data[key], dtype=object)
    except ValueError:
        raise ValueError(f"'{key}' must be {accepted}.") from None
    for value in arr.ravel():
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"'{key}' must hold true or false (got {value!r}).")
    flags = arr.astype(bool)
    if flags.shape == ():
        return np.full((rows, cols), bool(flags))
    if per_column and flags.shape == (cols,):
        return np.broadcast_to(flags[np.newaxis, :], (rows, cols)).copy()
    if flags.shape == (rows, cols):
        return flags
    raise ValueError(f"'{key}' shape {flags.shape} must be {accepted}.")


def _cycles(data: dict, rows: int, cols: int) -> np.ndarray:
    """The key ``cycles`` as (rows, cols) int64; absent means 1 everywhere.

    Shapes: an integer, (cols,) tiled over the rows and (rows, cols). Each entry is an
    integer >= 1.
    """
    if "cycles" not in data:
        return np.ones((rows, cols), dtype=np.int64)
    accepted = f"an integer, ({cols},) or ({rows},{cols})"
    try:
        arr = np.asarray(data["cycles"], dtype=object)
    except ValueError:
        raise ValueError(f"'cycles' must be {accepted}.") from None
    if arr.ndim == 0:
        values = np.full((rows, cols), _integer(arr.item(), "cycles"), dtype=np.int64)
    elif arr.shape in ((cols,), (rows, cols)):
        values = np.zeros(arr.shape, dtype=np.int64)
        for index in np.ndindex(arr.shape):
            cell = f"l={index[0]}" if arr.ndim == 1 else f"i={index[0]}, l={index[1]}"
            values[index] = _integer(arr[index], f"cycles at cell ({cell})")
        if arr.ndim == 1:
            values = np.broadcast_to(values[np.newaxis, :], (rows, cols)).copy()
    else:
        raise ValueError(f"'cycles' shape {arr.shape} must be {accepted}.")
    if (values < 1).any():
        i, l = _first_cell(values < 1)
        raise ValueError(f"'cycles' must be an integer >= 1 at cell (i={i}, l={l}) "
                         f"(got {values[i, l]}).")
    return values


# ---------------------------------------------------------------------------
# Sizes and names
# ---------------------------------------------------------------------------
def _parse_horizon(H_raw):
    if isinstance(H_raw, (list, tuple)):
        if len(H_raw) != 2:
            raise ValueError("'H' must be an integer or a pair [H1, H2].")
        H1, H2 = _integer(H_raw[0], "H1"), _integer(H_raw[1], "H2")
        if H1 < 1 or H2 < 1:
            raise ValueError(f"'H' entries must be >= 1 (got {H1}, {H2}).")
        return [H1, H2], H1, H2, H1 + H2
    H = _integer(H_raw, "H")
    if H < 1:
        raise ValueError(f"'H' must be >= 1 (got {H}).")
    return H, H, H, 2 * H


def _infer_L(data: dict, F: int) -> int:
    L_given = _integer(data["L"], "L") if "L" in data else None
    m = data["model"]
    if isinstance(m, str):
        L = 1 if L_given is None else L_given
    else:
        arr = np.array(m, dtype=object)
        if arr.ndim == 1:
            L = arr.shape[0]                     # length-L list
        elif arr.ndim == 2:
            L = arr.shape[1]                     # (F, L)
        else:
            raise ValueError("'model' must be a string, a list of L strings or an F x L array.")
        if L_given is not None and L_given != L:
            raise ValueError(f"'L'={L_given} differs from the component axis of 'model' ({L}).")
    if L < 1:
        raise ValueError("'L' must be >= 1.")
    return L


def _component_names(value, L: int) -> list[str]:
    """Return one stable, human-readable name for each component index."""
    if value is _ABSENT:
        return [f"Component {index + 1}" for index in range(L)]
    if not isinstance(value, (list, tuple)):
        raise ValueError("'component_names' must be a list of L strings.")
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"'component_names' entries must be strings (got {item!r}).")
    names = list(value)
    if len(names) != L:
        raise ValueError(
            f"'component_names' has length {len(names)}; expected L={L}"
        )
    names = [name.strip() for name in names]
    if any(not name for name in names):
        raise ValueError("'component_names' entries must be nonempty")
    return names


# ---------------------------------------------------------------------------
# Run options
# ---------------------------------------------------------------------------
def _check_search_controls(options: dict, fail, F) -> None:
    """Check and normalise the search controls (spec "Search Controls")."""
    priority = options["branch_priority"]
    if priority is not None:
        if not isinstance(priority, dict):
            fail("branch_priority", "a mapping")
        unknown = [key for key in priority if key not in BRANCH_FAMILIES]
        if unknown:
            raise ValueError(f"'branch_priority' has the keys {unknown!r}; the keys are "
                             f"{BRANCH_FAMILIES}.")
        options["branch_priority"] = {key: _integer(value, f"branch_priority.{key}")
                                      for key, value in priority.items()}
    if options["partition"] not in PARTITION_MODES:
        fail("partition", f"one of {PARTITION_MODES}")
    options["partition_parts"] = _integer(options["partition_parts"], "partition_parts")
    if options["partition_parts"] < 1:
        fail("partition_parts", "an integer >= 1")
    groups = options["vehicle_groups"]
    if groups is not None:
        if not isinstance(groups, (list, tuple)) or any(
                not isinstance(group, (list, tuple, np.ndarray)) for group in groups):
            fail("vehicle_groups", "a list of lists of vehicle indices")
        checked, seen = [], set()
        for group in groups:
            members = [_integer(vehicle, "vehicle_groups") for vehicle in group]
            for vehicle in members:
                if F is not None and not 0 <= vehicle < F:
                    raise ValueError(f"'vehicle_groups' holds the vehicle {vehicle}; the vehicle indices "
                                     f"are 0, ..., {F - 1}.")
                if vehicle in seen:
                    raise ValueError(f"'vehicle_groups' holds the vehicle {vehicle} more than once; "
                                     "each vehicle is in at most one list.")
                seen.add(vehicle)
            checked.append(members)
        options["vehicle_groups"] = checked
    place = options["partition_place"]
    if place is not None:
        options["partition_place"] = _integer(place, "partition_place")
        if options["partition_place"] < 0:
            fail("partition_place", "an integer >= 0 or none")


def _run_options(data: dict, H1: int, F=None) -> dict:
    """Run options with their defaults filled and checked (spec "Run Options")."""
    options = dict(RUN_OPTION_DEFAULTS)
    options.update({key: data[key] for key in RUN_OPTION_DEFAULTS if key in data})

    def fail(key, rule):
        raise ValueError(f"'{key}' must be {rule} (got {options[key]!r}).")

    options["verbose"] = _integer(options["verbose"], "verbose")
    if options["verbose"] not in (0, 1):
        fail("verbose", "0 or 1")
    options["mip_gap"] = _number(options["mip_gap"], "mip_gap")
    if not _le(0.0, options["mip_gap"]):
        fail("mip_gap", "a number >= 0")
    options["mip_gap"] = max(options["mip_gap"], 0.0)   # Gurobi refuses a MIPGap below 0
    for key in ("time_limit", "progress_interval_seconds", "relaxation_time_limit"):
        options[key] = _number(options[key], key)
        if not options[key] > 0:
            fail(key, "a number > 0")
    for key in ("fast", "relaxation_warm_start", "symmetry_breaking", "relaxation_rows"):
        options[key] = _flag(options[key], key)
    chosen = options["relaxation_row_set"]
    if isinstance(chosen, str):
        chosen = [name.strip() for name in chosen.split(",")]
    if not isinstance(chosen, (list, tuple, set, frozenset)):
        fail("relaxation_row_set", "a list or a comma-separated string of 'v1', 'v2', 'v3'")
    if len(chosen) == 0 or any(not isinstance(name, str) for name in chosen):
        fail("relaxation_row_set", "a non-empty subset of 'v1', 'v2', 'v3'")
    chosen = [name.lower() for name in chosen]
    for name in chosen:
        if name not in RELAXATION_ROW_NAMES:
            raise ValueError(f"'relaxation_row_set' holds the unknown name {name!r}; "
                             f"the names are {RELAXATION_ROW_NAMES}.")
    options["relaxation_row_set"] = tuple(name for name in RELAXATION_ROW_NAMES if name in chosen)
    if "relaxation_row_set" in data and not options["relaxation_rows"]:
        raise ValueError("'relaxation_row_set' needs 'relaxation_rows' = true.")
    if options["v3_offmission"] not in ("daily", "max"):
        fail("v3_offmission", "'daily' or 'max'")
    if options["mean_dynamics"] not in ("rows", "removal"):
        fail("mean_dynamics", "'rows' or 'removal'")
    if options["v3_form"] not in ("plus", "drop"):
        fail("v3_form", "'plus' or 'drop'")
    if options["bernstein_support"] not in BERNSTEIN_SUPPORTS:
        fail("bernstein_support", "'constant' or 'schedule'")
    if options["v3_form"] == "drop" and options["mean_dynamics"] == "removal":
        raise ValueError("v3_form = 'drop' is not allowed with mean_dynamics = 'removal'.")
    for key in ("gurobi_params", "validation"):
        if options[key] is not None and not isinstance(options[key], dict):
            fail(key, "a mapping")
    block = options["validation"]
    if block is not None and block.get("tolerance") is not None:      # null counts as absent
        tolerance = _number(block["tolerance"], "validation.tolerance")
        if not (math.isfinite(tolerance) and tolerance > 0.0):
            raise ValueError(
                f"'validation.tolerance' must be a finite number > 0 (got {block['tolerance']!r}).")
    if options["objective_mode"] not in OBJECTIVE_MODES:
        fail("objective_mode", f"one of {OBJECTIVE_MODES}")
    E = options["evaluation_horizon"]
    if E is not None:
        options["evaluation_horizon"] = _integer(E, "evaluation_horizon")
        if options["evaluation_horizon"] <= H1:
            fail("evaluation_horizon", f"an integer > H1 = {H1}")
    elif options["objective_mode"] == "evaluation_total":
        fail("evaluation_horizon", "given when objective_mode is 'evaluation_total'")
    _check_search_controls(options, fail, F)
    return options


# ---------------------------------------------------------------------------
# Cells, selectors and profiles
# ---------------------------------------------------------------------------
def _first_cell(mask: np.ndarray) -> tuple[int, int]:
    """Indices (i, l) of the first true entry of an (F, L) mask."""
    i, l = np.argwhere(mask)[0]
    return int(i), int(l)


def _holds_text_or_flag(value) -> bool:
    """True if ``value`` is, or contains, a string or a flag (``true`` or ``false``)."""
    if isinstance(value, (str, bytes, bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "USb" or (
            value.dtype.kind == "O" and any(_holds_text_or_flag(x) for x in value.ravel()))
    if isinstance(value, (list, tuple)):
        return any(_holds_text_or_flag(x) for x in value)
    return False


def _float_array(raw, name: str) -> np.ndarray:
    """A number or a regular array of numbers as float64 (``None`` becomes NaN).

    A string or a flag is refused, also "0.5" or ``true``: numpy would convert both.
    """
    if _holds_text_or_flag(raw):
        raise ValueError(f"'{name}' must be a number or a regular array of numbers.")
    try:
        return np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number or a regular array of numbers.") from None


def _warn_not_applicable(name: str, values: np.ndarray, applies: np.ndarray) -> None:
    """Warn if ``values`` (axes F, L, ...) has entries at the cells where the key does not apply."""
    if values.dtype == object:                      # selector: null is None or ''
        given = np.vectorize(lambda x: x is not None and x != "", otypes=[bool])(values)
    else:
        given = ~np.isnan(values)
    given = given.reshape(given.shape[0], given.shape[1], -1).any(axis=2)
    cells = given & ~applies
    if cells.any():
        i, l = _first_cell(cells)
        warnings.warn(
            f"'{name}' has values at {int(cells.sum())} cell(s) where it does not apply, "
            f"for example cell (i={i}, l={l}); they are ignored.",
            UserWarning, stacklevel=3)


def _selector(data: dict, key: str, F: int, L: int, applies: np.ndarray, default,
              allowed: tuple, fill: str = "") -> np.ndarray:
    """A selector as an (F, L) object array: its entry where it applies, ``fill`` elsewhere."""
    per_cell = False                                # entries given cell by cell (axes F, L)
    if key in data:
        arr = np.array(data[key], dtype=object)
        if arr.shape == ():
            entries = np.full((F, L), arr.item(), dtype=object)
        elif arr.shape == (L,):                     # per component, tiled over F
            entries = np.broadcast_to(arr[np.newaxis, :], (F, L)).copy()
        elif arr.shape == (F, L):
            entries, per_cell = arr, True
        else:
            raise ValueError(f"'{key}' shape {arr.shape} must be a string, ({L},), or ({F},{L}).")
    elif default is not None:
        entries = np.full((F, L), default, dtype=object)
    elif applies.any():
        i, l = _first_cell(applies)
        raise ValueError(f"missing required key '{key}', needed at cell (i={i}, l={l}).")
    else:
        entries = np.full((F, L), None, dtype=object)
    null = np.vectorize(lambda x: x is None or x == "", otypes=[bool])(entries)
    listed = np.vectorize(lambda x: x in allowed, otypes=[bool])(entries)
    if (~null & ~listed).any():
        i, l = _first_cell(~null & ~listed)
        raise ValueError(f"'{key}' has the value {entries[i, l]!r} at cell (i={i}, l={l}); "
                         f"allowed: {allowed}.")
    if (null & applies).any():
        i, l = _first_cell(null & applies)
        raise ValueError(f"'{key}' is null at cell (i={i}, l={l}), where it applies.")
    if per_cell:
        _warn_not_applicable(key, entries, applies)
    out = np.full((F, L), fill, dtype=object)
    out[applies] = entries[applies]
    return out


def _masks(model: np.ndarray, bound_method: np.ndarray, repair_model: np.ndarray,
           reliability_impl: Optional[np.ndarray] = None) -> dict:
    """(F, L) boolean masks of the cell types; the keys are the names of the specification."""
    m = {"all": np.ones(model.shape, dtype=bool)}
    for name in SUPPORTED_MODELS:
        m[name] = model == name
    for bound in RAINFLOW_BOUNDS:
        m[bound] = m["rainflow"] & (bound_method == bound)
    m["ard1"] = repair_model == "ard1"
    m["v_profile"] = m["gaussian"] | m["cantelli"] | m["bernstein"]
    m["variance"] = m["v_profile"] | m["wiener"]
    m["variance_anchor"] = m["ard1"] & m["v_profile"]
    m["support"] = m["hoeffding"] | m["bernstein"]
    m["quadratic"] = m["gaussian"] | m["wiener"] | m["cantelli"] | m["support"]
    if reliability_impl is not None:
        m["tangent"] = reliability_impl == "tangent"
        m["pwl"] = reliability_impl == "pwl"
    return m


def _cell_value(data: dict, key: str, F: int, L: int, applies: np.ndarray, default=None,
                optional: bool = False) -> np.ndarray:
    """A cell value as (F, L) float64: its entry where it applies, NaN elsewhere.

    ``default`` is a number or an (F, L) array. With ``optional``, an absent key and a
    ``null`` entry both mean "not given" and give NaN.
    """
    out = np.full((F, L), np.nan)
    if key not in data:
        if optional or not applies.any():
            return out
        if default is None:
            i, l = _first_cell(applies)
            raise ValueError(f"missing required key '{key}', needed at cell (i={i}, l={l}).")
        out[applies] = np.broadcast_to(default, (F, L))[applies]
        return out
    arr = _float_array(data[key], key)
    if arr.ndim == 0:
        values = np.full((F, L), float(arr))
    elif arr.shape == (L,):                         # per component, tiled over F
        values = np.broadcast_to(arr[np.newaxis, :], (F, L))
    elif arr.shape == (F, L):
        values = arr
        _warn_not_applicable(key, arr, applies)
    else:
        raise ValueError(f"'{key}' shape {arr.shape} must be scalar, ({L},), or ({F},{L}).")
    if not optional and (applies & np.isnan(values)).any():
        i, l = _first_cell(applies & np.isnan(values))
        raise ValueError(f"'{key}' is null at cell (i={i}, l={l}), where it applies.")
    if (applies & np.isinf(values)).any():
        i, l = _first_cell(applies & np.isinf(values))
        raise ValueError(f"'{key}' must be a finite number at cell (i={i}, l={l}).")
    out[applies] = values[applies]
    return out


def _profile(data: dict, key: str, F: int, L: int, M: int, Hs: int, applies: np.ndarray,
             rates: bool = False, required: bool = False) -> Optional[np.ndarray]:
    """A profile as (F, L, M, Hs) float64, expanded eagerly: its entries where it applies,
    NaN elsewhere; ``None`` if the key is absent (an error if ``required`` and a cell applies).

    ``rates`` selects the shapes of ``gamma_beta`` (one rate per component or per cell).
    """
    if key not in data:
        if required and applies.any():
            i, l = _first_cell(applies)
            raise ValueError(f"missing required key '{key}', needed at cell (i={i}, l={l}).")
        return None
    arr = _float_array(data[key], key)
    shape = arr.shape
    per_cell = False                                # entries given cell by cell (axes F, L)
    if shape == ():
        view = arr.reshape(1, 1, 1, 1)
    elif rates and shape == (L,):
        view = arr[None, :, None, None]
    elif rates and shape == (F, L):
        view, per_cell = arr[:, :, None, None], True
    elif not rates and shape == (M,):
        view = arr[None, None, :, None]
    elif not rates and shape == (L, M):
        view = arr[None, :, :, None]
    elif not rates and shape == (L, M, Hs):
        view = arr[None, :, :, :]
    elif shape == (F, L, M):
        view, per_cell = arr[:, :, :, None], True
    elif shape == (F, L, M, Hs):
        view, per_cell = arr, True
    else:
        accepted = (f"({L},), ({F},{L}), ({F},{L},{M}), or ({F},{L},{M},{Hs})" if rates else
                    f"({M},), ({L},{M}), ({L},{M},{Hs}), ({F},{L},{M}), or ({F},{L},{M},{Hs})")
        raise ValueError(f"'{key}' shape {shape} must be scalar, {accepted}.")
    values = np.broadcast_to(view, (F, L, M, Hs)).copy()
    if per_cell:
        _warn_not_applicable(key, arr, applies)
    if (applies & np.isnan(values).any(axis=(2, 3))).any():
        i, l = _first_cell(applies & np.isnan(values).any(axis=(2, 3)))
        raise ValueError(f"'{key}' is null at cell (i={i}, l={l}), where it applies.")
    if (applies & np.isinf(values).any(axis=(2, 3))).any():
        i, l = _first_cell(applies & np.isinf(values).any(axis=(2, 3)))
        raise ValueError(f"'{key}' must be a finite number at cell (i={i}, l={l}).")
    return np.where(applies[:, :, None, None], values, np.nan)


def _off_profile(data: dict, key: str, F: int, L: int, Hs: int,
                 applies: np.ndarray) -> Optional[np.ndarray]:
    """An off-mission profile as (F, L, Hs) float64, expanded eagerly: its entries where it
    applies, 0 elsewhere; ``None`` if the key is absent.

    Shapes: scalar, (L,), (F, L), (L, Hs) or (F, L, Hs).
    """
    if key not in data:
        return None
    arr = _float_array(data[key], key)
    shape = arr.shape
    per_cell = False                                # entries given cell by cell (axes F, L)
    if shape == ():
        view = arr.reshape(1, 1, 1)
    elif shape == (L,):
        view = arr[None, :, None]
    elif shape == (F, L):
        view, per_cell = arr[:, :, None], True
    elif shape == (L, Hs):
        view = arr[None, :, :]
    elif shape == (F, L, Hs):
        view, per_cell = arr, True
    else:
        raise ValueError(f"'{key}' shape {shape} must be scalar, ({L},), ({F},{L}), ({L},{Hs}), "
                         f"or ({F},{L},{Hs}).")
    values = np.broadcast_to(view, (F, L, Hs)).copy()
    if per_cell:
        _warn_not_applicable(key, arr, applies)
    if (applies & np.isnan(values).any(axis=2)).any():
        i, l = _first_cell(applies & np.isnan(values).any(axis=2))
        raise ValueError(f"'{key}' is null at cell (i={i}, l={l}), where it applies.")
    if (applies & np.isinf(values).any(axis=2)).any():
        i, l = _first_cell(applies & np.isinf(values).any(axis=2))
        raise ValueError(f"'{key}' must be a finite number at cell (i={i}, l={l}).")
    return np.where(applies[:, :, None], values, 0.0)


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------
_TOL = 1e-12
_JENSEN_TOL = 1e-9          # relative tolerance of the Chernoff checks cgf >= s*mu (Jensen)


def _le(a, b, tol: float = _TOL) -> np.ndarray:
    """``a <= b`` up to ``tol * max(1, |a|, |b|)`` (spec "Consistency Checks"), ``tol = 1e-12``.

    Every non-strict inequality uses it, also against a constant such as 0 or 1;
    strict inequalities and equalities are exact. Only the Jensen checks of the Chernoff
    cells pass ``tol = 1e-9``.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a <= b + tol * np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))


def _require(cfg: FleetConfig, ok: np.ndarray, key: str, rule: str) -> None:
    """Raise at the first cell where ``ok`` is false (``ok`` is true where the check is void)."""
    if not ok.all():
        i, l = _first_cell(~ok)
        raise ValueError(f"cell (i={i}, l={l}) model={cfg.model[i, l]}: '{key}' {rule}.")


def _check_state(cfg: FleetConfig) -> None:
    """Reliability level, repair, initial and replacement states, starting anchors, costs."""
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)

    def check(applies, ok, key, rule):
        _require(cfg, ~applies | ok, key, rule)

    with np.errstate(invalid="ignore"):
        check(m["all"], cfg.tau > 0, "tau", "must be > 0")
        check(m["all"], (cfg.epsilon > 0) & (cfg.epsilon < 1), "epsilon", "must be in (0, 1)")
        check(m["gaussian"] | m["wiener"], cfg.epsilon < 0.5, "epsilon",
              "must be < 0.5 at a gaussian or wiener cell")
        check(m["all"], (cfg.rho > 0) & _le(cfg.rho, 1.0), "rho", "must be in (0, 1]")
        check(m["all"], _le(0.0, cfg.mu_0) & (cfg.mu_0 < cfg.tau), "mu_0",
              "must satisfy 0 <= mu_0 < tau")
        for key, applies in (("v_0", m["variance"]), ("support_0", m["bernstein"]),
                             ("R_0", m["hoeffding"])):
            check(applies, _le(0.0, getattr(cfg, key)), key, "must be >= 0")
        for key, applies in (("replacement_mu", m["all"]), ("replacement_v", m["variance"]),
                             ("support_new", m["bernstein"]), ("R_new", m["hoeffding"])):
            check(applies & cfg.allow_replacement, _le(0.0, getattr(cfg, key)), key,
                  "must be >= 0 when allow_replacement is true")
        check(m["tangent"], _le(0.0, cfg.tangent_ref) & (cfg.tangent_ref < 1), "tangent_ref",
              "must be in [0, 1) at a cell with the form tangent")
        for key, initial, applies in (
                ("anchor_mu_0", "mu_0", m["ard1"]),
                ("anchor_v_0", "v_0", m["variance_anchor"]),
                ("anchor_R_0", "R_0", m["ard1"] & m["hoeffding"]),
                ("anchor_K_0", "cgf_0", m["ard1"] & m["chernoff"])):
            anchor = getattr(cfg, key)
            check(applies, _le(0.0, anchor) & _le(anchor, getattr(cfg, initial)), key,
                  f"must satisfy 0 <= {key} <= {initial}")
        if cfg.replacement_as_new:
            for key, applies in (("replacement_mu", m["all"]), ("replacement_v", m["variance"]),
                                 ("support_new", m["bernstein"]), ("R_new", m["hoeffding"]),
                                 ("cgf_new", m["chernoff"])):
                check(applies, getattr(cfg, key) == 0, key,
                      "must be 0 when replacement_as_new is true")
        check(m["all"], _le(0.0, cfg.C_R), "C_R", "must be >= 0")
        check(m["all"], _le(0.0, cfg.C_rep), "C_rep", "must be >= 0")
        if cfg.C_D > 0 and cfg.penalty_type == "quadratic":
            check(m["quadratic"], cfg.reliability_impl == "exact", "reliability_impl",
                  "must be 'exact' when penalty_type is 'quadratic' and C_D > 0")


EPSILON_MARGIN = 1e-3       # a warning if epsilon is this close to the limit of its bound


def _warn_epsilon_limits(cfg: FleetConfig) -> None:
    """Warn at a cell whose ``epsilon`` lies within ``EPSILON_MARGIN`` of the limit of its bound.

    The natural range of the variance (and of ``R``) grows without bound towards the limit: 0.5 at a
    gaussian or wiener cell, 1 at a rainflow cantelli, hoeffding or bernstein cell. A big-M row with
    such a constant is weak, and a binary within the integrality tolerance can switch it off
    (spec "Consistency Checks"). One warning per kind of cell, naming the first cell.
    """
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    kinds = ((m["gaussian"] | m["wiener"], 0.5, "gaussian or wiener"),
             (m["cantelli"] | m["hoeffding"] | m["bernstein"], 1.0,
              "rainflow cantelli, hoeffding or bernstein"))
    for applies, limit, name in kinds:
        near = applies & (limit - cfg.epsilon <= EPSILON_MARGIN * (1.0 + 1e-9))
        if near.any():
            i, l = _first_cell(near)
            warnings.warn(
                f"'epsilon' lies within {EPSILON_MARGIN:g} of its limit {limit:g} at {int(near.sum())} "
                f"{name} cell(s), for example cell (i={i}, l={l}), epsilon={cfg.epsilon[i, l]:g}: "
                f"the natural range of its variance (or of R) is very large, and a big-M row with "
                f"it is numerically weak.", UserWarning, stacklevel=3)


def _vehicles(data: dict, key: str, M: int, Hs: int, default: Optional[int]) -> Optional[np.ndarray]:
    """Vehicles per mission as (M, Hs) int64 (spec "Sizes and Horizon"); ``None`` if the key is
    absent and has no ``default``.  Shapes: scalar, (M,) or (M, Hs); a shape without a day
    axis is repeated along the days.  An entry is an integer >= 0 (3.0 is accepted).
    """
    if key not in data:
        return None if default is None else np.full((M, Hs), default, dtype=np.int64)
    raw = data[key]
    try:
        arr = np.asarray(raw, dtype=object)
    except ValueError:
        arr = None
    accepted = f"scalar, ({M},), or ({M},{Hs})"
    if arr is None or arr.shape not in ((), (M,), (M, Hs)):
        shape = () if arr is None else arr.shape
        raise ValueError(f"'{key}' shape {shape} must be {accepted}.")
    if arr.shape == ():
        view = arr.reshape(1, 1)
    elif arr.shape == (M,):
        view = arr[:, None]
    else:
        view = arr
    values = np.empty(view.shape, dtype=np.int64)
    for index in np.ndindex(*view.shape):
        value = view[index]
        if isinstance(value, np.generic):
            value = value.item()
        ok = (not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float))
              and (isinstance(value, int) or (math.isfinite(value) and value.is_integer()))
              and value >= 0)
        if not ok:
            j = index[0] + 1 if arr.shape != () else 1
            raise ValueError(f"'{key}' must hold integers >= 0 (got {value!r} at mission j={j}).")
        values[index] = int(value)
    return np.ascontiguousarray(np.broadcast_to(values, (M, Hs)), dtype=np.int64)


def _lookup(op: np.ndarray, trans: Optional[np.ndarray], H1: int, H2: int) -> np.ndarray:
    """Profile on the days 1..T = H1 + H2 (spec, Eq. ``c_phase``): (F, L, M, T)."""
    out = op[..., np.concatenate([np.arange(H1) % H2, np.arange(H2)])]
    if trans is not None:
        out[..., :H1] = trans
    return out


def off_profile(cfg: FleetConfig, key: str) -> np.ndarray:
    """Off-mission profile ``key`` on the days 1..T after the phase lookup: (F, L, T).

    Eq. ``c_phase`` without the mission axis; ``key`` is one of ``OFF_KEYS``.
    """
    if key not in OFF_KEYS:
        raise ValueError(f"'{key}' is not an off-mission profile; the keys are {OFF_KEYS}.")
    return _lookup(getattr(cfg, key), getattr(cfg, f"{key}_trans"), cfg.H1, cfg.H2)


def _check_eligibility(eligible: np.ndarray, d: np.ndarray) -> None:
    """On every day the eligible vehicles can cover the missions (spec "Consistency Checks").

    Maximum flow in the network source -> mission (capacity d_jk) -> eligible vehicle
    (capacity 1) -> sink (capacity 1); one check per distinct column of ``d``.
    """
    if eligible.all():
        return                                      # the count F > sum_j d_jk is enough
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    F, M = eligible.shape
    sink = M + F + 1                                # nodes: 0 source, 1..M missions, M+1..M+F vehicles
    vehicles, missions = np.nonzero(eligible)
    for k in sorted(np.unique(d, axis=1, return_index=True)[1]):
        column = d[:, k]
        need = np.nonzero(column)[0]
        rows = np.concatenate([np.zeros(need.size, dtype=int), 1 + missions,
                               M + 1 + np.arange(F)])
        cols = np.concatenate([1 + need, M + 1 + vehicles, np.full(F, sink)])
        caps = np.concatenate([column[need], np.ones(missions.size + F, dtype=int)])
        graph = csr_matrix((caps.astype(np.int32), (rows, cols)), shape=(sink + 1, sink + 1))
        result = maximum_flow(graph, 0, sink)
        required = int(column.sum())
        if result.flow_value < required:
            sent = result.flow.toarray()[0, 1:M + 1]
            uncovered = [int(j) + 1 for j in need if sent[j] < column[j]]
            raise ValueError(
                f"'eligible': on day k={int(k) + 1} the eligible vehicles cannot cover the "
                f"missions (maximum flow {int(result.flow_value)} < {required} vehicles needed); "
                f"the demand of mission(s) j={uncovered} is not covered.")


def _check_increments(cfg: FleetConfig) -> None:
    """Checks of the increment profiles: entry by entry, then after the phase lookup."""
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    tau = cfg.tau[:, :, None, None]
    spread = {"v": m["v_profile"], "support": m["support"], "cgf": m["chernoff"]}

    def check(applies, ok, key, rule):
        _require(cfg, ~applies | ok.all(axis=(2, 3)), key, rule)

    def lookup(key):
        return _lookup(getattr(cfg, key), getattr(cfg, f"{key}_trans"), cfg.H1, cfg.H2)

    with np.errstate(invalid="ignore"):
        for key in ("mu", "mu_trans"):
            profile = getattr(cfg, key)
            if profile is not None:
                check(m["all"], _le(0.0, profile) & (profile < tau), key,
                      "must satisfy 0 <= mu < tau for every mission and day")
        for key, applies in spread.items():
            for name in (key, f"{key}_trans"):
                if getattr(cfg, name) is not None:
                    check(applies, _le(0.0, getattr(cfg, name)), name,
                          "must be >= 0 for every mission and day")
        mu = lookup("mu")
        for key, applies in spread.items():
            if getattr(cfg, key) is not None:
                check(applies, (mu != 0) | (lookup(key) == 0), key,
                      "must be 0 where the mean increment 'mu' is 0")
        if cfg.v is not None:
            v = lookup("v")
            # A variance within the tolerance below 0 counts as 0 under the square root.
            check(m["gaussian"], _le(3.0 * np.sqrt(np.maximum(v, 0.0)), mu), "v",
                  "must satisfy mu >= 3*sqrt(v) for every mission and day")
            if cfg.support is not None:
                check(m["bernstein"], _le(v, lookup("support") ** 2 / 4.0), "v",
                      "must satisfy v <= support^2/4 for every mission and day")
        if cfg.cgf is not None:
            check(m["chernoff"],
                  _le(cfg.s_chernoff[:, :, None, None] * mu, lookup("cgf"), _JENSEN_TOL), "cgf",
                  "must satisfy cgf >= s_chernoff*mu for every mission and day "
                  "(Jensen's inequality)")
        _check_off_profiles(cfg, m)


def _check_off_profiles(cfg: FleetConfig, m: dict) -> None:
    """Checks of the off-mission profiles: entry by entry, then after the phase lookup."""
    tau = cfg.tau[:, :, None]
    spread = {"v_off": m["v_profile"], "support_off": m["support"], "cgf_off": m["chernoff"]}

    def check(applies, ok, key, rule):
        _require(cfg, ~applies | ok.all(axis=2), key, rule)

    for key in ("mu_off", "mu_off_trans"):
        profile = getattr(cfg, key)
        if profile is not None:
            check(m["all"], _le(0.0, profile) & (profile < tau), key,
                  "must satisfy 0 <= mu_off < tau on every day")
    for key, applies in spread.items():
        for name in (key, f"{key}_trans"):
            if getattr(cfg, name) is not None:
                check(applies, _le(0.0, getattr(cfg, name)), name, "must be >= 0 on every day")
    mu = off_profile(cfg, "mu_off")
    for key, applies in spread.items():
        check(applies, (mu != 0) | (off_profile(cfg, key) == 0), key,
              "must be 0 where the mean increment 'mu_off' is 0")
    v, b, K = (off_profile(cfg, key) for key in ("v_off", "support_off", "cgf_off"))
    check(m["gaussian"], _le(3.0 * np.sqrt(np.maximum(v, 0.0)), mu), "v_off",
          "must satisfy mu_off >= 3*sqrt(v_off) on every day")
    check(m["bernstein"], _le(v, b ** 2 / 4.0), "v_off",
          "must satisfy v_off <= support_off^2/4 on every day")
    check(m["chernoff"], _le(cfg.s_chernoff[:, :, None] * mu, K, _JENSEN_TOL), "cgf_off",
          "must satisfy cgf_off >= s_chernoff*mu_off on every day (Jensen's inequality)")


def _check_flags(cfg: FleetConfig) -> None:
    """Loop check of the list "Repair and replacement flags" (spec "Consistency Checks").

    A cell that cannot lose damage in the operating phase has damage that grows on every
    off-mission day with mu_off > 0 (ValueError) and may grow on mission days (UserWarning).
    """
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    repairs = cfg.allow_repair & ~m["wiener"] & (~m["ard1"] | (cfg.rho == 1.0))
    can_lose = cfg.allow_replacement | repairs
    if can_lose.all():
        return
    H1 = cfg.H1
    mu_off = off_profile(cfg, "mu_off")[:, :, H1:]
    grows = ~can_lose[:, :, None] & (mu_off > 0)
    if grows.any():
        i, l = _first_cell(grows.any(axis=2))
        k = int(np.argmax(grows[i, l])) + H1 + 1
        raise ValueError(
            f"cell (i={i}, l={l}) model={cfg.model[i, l]}: 'mu_off' is > 0 on day k={k} of the "
            f"operating phase, and the cell cannot lose damage (no replacement, and no repair "
            f"that lowers the state to a fixed point): the damage grows on every such day, so "
            f"the loop rows have no solution.")
    mu = _lookup(cfg.mu, cfg.mu_trans, cfg.H1, cfg.H2)[..., H1:]
    served_mission = (cfg.d[:, H1:] > 0)[None, None, :, :] & cfg.eligible[:, None, :, None]
    risky = ~can_lose & ((mu > 0) & served_mission).any(axis=(2, 3))
    if risky.any():
        i, l = _first_cell(risky)
        warnings.warn(
            f"{int(risky.sum())} cell(s) cannot lose damage in the operating phase (no replacement, "
            f"and no repair that lowers the state to a fixed point) but their vehicle can serve "
            f"missions with mu > 0 there, for example cell (i={i}, l={l}); the loop rows allow "
            f"this only if the damage does not grow.", UserWarning, stacklevel=3)


def _derive(cfg: FleetConfig) -> None:
    """Set the Bernstein support constant and the row ranges ``sbar_row`` of the states."""
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.log(1.0 / cfg.epsilon)
        kappa_g = -ndtri(cfg.epsilon)
        b = np.nan_to_num(cfg.support_0, nan=0.0)
        for profile in (cfg.support, cfg.support_trans):
            if profile is not None:
                b = np.maximum(b, np.nan_to_num(profile, nan=0.0).max(axis=(2, 3)))
        b = np.maximum(b, np.where(cfg.allow_replacement,
                                   np.nan_to_num(cfg.support_new, nan=0.0), 0.0))
        b = np.maximum(b, off_profile(cfg, "support_off").max(axis=2))
        cfg.support_const = np.where(m["bernstein"], b, np.nan)
        # b_0: the supports of the draws and of the off-mission days, which every schedule meets
        b0 = np.maximum(np.nan_to_num(cfg.support_0, nan=0.0),
                        np.where(cfg.allow_replacement,
                                 np.nan_to_num(cfg.support_new, nan=0.0), 0.0))
        b0 = np.maximum(b0, off_profile(cfg, "support_off").max(axis=2))
        cfg.support_base = np.where(m["bernstein"], b0, np.nan)
    cfg.range_mu = cfg.tau.copy()           # the four ranges are set by set_natural_ranges
    cfg.range_v, cfg.range_R, cfg.range_K = _row_ranges(cfg, m)


# The natural ranges of ``v`` and ``R`` are the largest value that the reliability row of the cell
# allows, in the form that is built (spec, Eq. a_mmu). ``False`` gives the exact-form value for every
# form; the tests set it to compare the two.
TIGHT_RANGES = True


def row_support(cfg: FleetConfig) -> np.ndarray:
    """The Bernstein support of the row of the cell, (F, L): ``support_const`` (``b``) with the run option
    ``bernstein_support = "constant"``, ``support_base`` (``b_0``, the unconditional row) with ``"schedule"``."""
    if (getattr(cfg, "options", None) or {}).get("bernstein_support", "constant") == "schedule":
        return cfg.support_base
    return cfg.support_const


def mission_support(cfg: FleetConfig) -> np.ndarray:
    """``b_{lj} = max(b_0, largest support of mission j on any day)`` of every cell, (F, L, M); NaN at a
    cell that is not Bernstein. ``b_0`` is ``support_base``: the schedule-dependent row of the mission
    ``j`` has the support constant ``b_{lj}`` (spec, "Schedule-dependent Bernstein support")."""
    out = np.broadcast_to(cfg.support_base[:, :, None], (cfg.F, cfg.L, cfg.M)).copy()
    for profile in (cfg.support, cfg.support_trans):
        if profile is not None:
            out = np.maximum(out, np.nan_to_num(profile, nan=0.0).max(axis=3))
    return out


def _row_max(c2, c1, side, tau, impl, tangent_ref, P) -> np.ndarray:
    """Largest value of the bounded quantity that the row ``chi <= cap(mu)`` of the form ``impl`` allows
    with ``0 <= mu <= side``, (F, L). ``cap`` is piecewise linear (``tangent``, ``pwl``) or convex
    (``exact``), so the largest value is at ``0``, at ``side`` or at a segment end."""
    points = [np.zeros_like(tau), side] + [np.minimum(side, p * tau / P) for p in range(P + 1)]
    best = np.full(tau.shape, -np.inf)
    for mu in points:
        cap = _cap(mu, tau, c2, c1, impl, tangent_ref, P)
        best = np.maximum(best, np.where(np.isfinite(cap), cap, -np.inf))
    return best


def _row_ranges(cfg: FleetConfig, m: dict, tight: bool = False) -> tuple:
    """``sbar_row`` of the variance, of ``R`` and of ``K`` (spec, Eq. a_mmu); NaN where not tracked.

    With ``tight``, the variance of a quadratic cell and ``R`` are the largest value that the row allows
    in the form that is built (never above the exact-form value).
    """
    tau, eps = cfg.tau, cfg.epsilon
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.log(1.0 / eps)
        kappa_g = -ndtri(eps)
        c = kappa * row_support(cfg) / 3.0
        range_v = np.select(
            [m["gaussian"] | m["wiener"], m["cantelli"], m["bernstein"]],
            [tau ** 2 / kappa_g ** 2, eps * tau ** 2 / (1.0 - eps),
             tau * (tau - 2.0 * c) / (2.0 * kappa)], default=np.nan)
        range_R = np.where(m["hoeffding"], 2.0 * tau ** 2 / kappa, np.nan)
        range_K = np.where(m["chernoff"], cfg.s_chernoff * tau - kappa, np.nan)
        if tight and m["quadratic"].any():
            _, c2, c1, side = _quad_coefficients(cfg, m)
            allowed = _row_max(c2, c1, side, tau, cfg.reliability_impl, cfg.tangent_ref,
                               cfg.pwl_points)
            range_v = np.where(m["v_profile"] | m["wiener"], np.minimum(range_v, allowed), range_v)
            range_R = np.where(m["hoeffding"], np.minimum(range_R, allowed), range_R)
    return range_v, range_R, range_K


def _check_models(cfg: FleetConfig) -> None:
    """Checks of one model at a time: Gaussian, inverse Gaussian, Wiener, Gamma and rainflow."""
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    R, s, tau = cfg.allow_replacement, cfg.s_chernoff, cfg.tau

    def check(applies, ok, key, rule):
        _require(cfg, ~applies | ok, key, rule)

    def check_profile(applies, key):
        if getattr(cfg, key) is not None:
            check(applies, (getattr(cfg, key) > 0).all(axis=(2, 3)), key,
                  "must be > 0 for every mission and day")

    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.log(1.0 / cfg.epsilon)
        c = kappa * row_support(cfg) / 3.0
        # A variance within the tolerance below 0 counts as 0 under the square root.
        check(m["gaussian"], _le(3.0 * np.sqrt(np.maximum(cfg.v_0, 0.0)), cfg.mu_0), "mu_0",
              "must be >= 3*sqrt(v_0) at a gaussian cell")
        check(m["gaussian"] & R,
              _le(3.0 * np.sqrt(np.maximum(cfg.replacement_v, 0.0)), cfg.replacement_mu),
              "replacement_mu", "must be >= 3*sqrt(replacement_v) at a gaussian cell")
        check(m["inverse_gaussian"], cfg.eta > 0, "eta", "must be > 0")
        check(m["wiener"], cfg.sigma > 0, "sigma", "must be > 0")
        check_profile(m["gamma"], "gamma_beta")
        check_profile(m["gamma"], "gamma_beta_trans")
        for key in ("gamma_beta_0", "gamma_beta_new"):
            check(m["gamma"] & ~np.isnan(getattr(cfg, key)), getattr(cfg, key) > 0, key,
                  "must be > 0 where given")
        check(m["gamma"] & (off_profile(cfg, "mu_off") > 0).any(axis=2), cfg.gamma_beta_off > 0,
              "gamma_beta_off", "must be given, finite and > 0 at a cell with some mu_off > 0")
        given = m["variance"] & ~np.isnan(cfg.v_max_user)
        check(given, cfg.v_max_user > 0, "v_max_user", "must be > 0")
        check(given, _le(cfg.v_0, cfg.v_max_user), "v_max_user", "must be >= v_0")
        check(given & R, _le(cfg.replacement_v, cfg.v_max_user), "v_max_user",
              "must be >= replacement_v")
        check(m["bernstein"], _le(cfg.v_0, cfg.support_0 ** 2 / 4.0), "v_0",
              "must be <= support_0^2/4 at a bernstein cell")
        check(m["bernstein"] & R, _le(cfg.replacement_v, cfg.support_new ** 2 / 4.0),
              "replacement_v", "must be <= support_new^2/4 at a bernstein cell")
        check(m["bernstein"], tau > 2.0 * c, "tau",
              "must be > 2*ln(1/epsilon)*b/3, b the support constant of the cell")
        root = np.sqrt(tau * (tau - 2.0 * c))
        check(m["bernstein"] & m["tangent"], cfg.tangent_ref * tau < root, "tangent_ref",
              "must satisfy tangent_ref*tau < sqrt(tau*(tau - 2c)) at a bernstein cell")
        check(m["bernstein"] & m["pwl"], tau / (2.0 * cfg.pwl_points) < root, "pwl_points",
              "must satisfy tau/(2*pwl_points) < sqrt(tau*(tau - 2c)) at a bernstein cell")
        check(m["chernoff"], s > kappa / tau, "s_chernoff", "must be > ln(1/epsilon)/tau")
        check(m["chernoff"], _le(s * cfg.mu_0, cfg.cgf_0, _JENSEN_TOL), "cgf_0",
              "must be >= s_chernoff*mu_0 (Jensen's inequality)")
        check(m["ard1"] & m["chernoff"], _le(s * cfg.anchor_mu_0, cfg.anchor_K_0), "anchor_K_0",
              "must be >= s_chernoff*anchor_mu_0")
        check(m["chernoff"] & R, _le(s * cfg.replacement_mu, cfg.cgf_new, _JENSEN_TOL), "cgf_new",
              "must be >= s_chernoff*replacement_mu (Jensen's inequality)")


def _quad_coefficients(cfg: FleetConfig, m: dict) -> tuple:
    """(chi, c2, c1, side) of the quadratic reliability row at a replacement state.

    Spec, Eq. ``a_quad``: the row is ``chi <= c2 (tau - mu)^2 + c1 (tau - mu)`` with the
    side row ``mu <= side``. NaN at the cells whose row is not quadratic.
    """
    eps, tau, b = cfg.epsilon, cfg.tau, row_support(cfg)
    gw = m["gaussian"] | m["wiener"]
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.log(1.0 / eps)
        chi = np.select([gw | m["cantelli"] | m["bernstein"], m["hoeffding"]],
                        [cfg.replacement_v, cfg.R_new], default=np.nan)
        c2 = np.select([gw, m["cantelli"], m["hoeffding"], m["bernstein"]],
                       [1.0 / ndtri(eps) ** 2, eps / (1.0 - eps), 2.0 / kappa,
                        1.0 / (2.0 * kappa)], default=np.nan)
        c1 = np.select([gw | m["cantelli"] | m["hoeffding"], m["bernstein"]],
                       [0.0, -b / 3.0], default=np.nan)
        side = np.select([gw | m["cantelli"] | m["hoeffding"], m["bernstein"]],
                         [tau, tau - kappa * b / 3.0], default=np.nan)
    return chi, c2, c1, side


def _cap(mu, tau, c2, c1, impl, tangent_ref, P) -> np.ndarray:
    """Right-hand side of the quadratic row at the mean ``mu``, in the form ``impl``.

    ``pwl``: the largest cap over the segments that contain ``mu`` (-inf if none).
    """
    def f(x):
        return c2 * (tau - x) ** 2 + c1 * (tau - x)

    def fp(x):
        return -2.0 * c2 * (tau - x) - c1

    r = tangent_ref * tau
    tangent = f(r) + fp(r) * (mu - r)
    pwl = np.full(mu.shape, -np.inf)
    for p in range(1, P + 1):
        h = (p - 0.5) * tau / P
        inside = ((p - 1) * tau / P <= mu) & (mu <= p * tau / P)
        pwl = np.where(inside, np.maximum(pwl, f(h) + fp(h) * (mu - h)), pwl)
    return np.where(impl == "tangent", tangent, np.where(impl == "pwl", pwl, f(mu)))


def _check_ranges(cfg: FleetConfig) -> None:
    """Natural ranges of the initial and replacement states; rows of a replacement day."""
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    in_range = "must lie in [0, M], M the natural range of its state at this cell"

    def check(applies, ok, key, rule):
        _require(cfg, ~applies | ok, key, rule)

    with np.errstate(divide="ignore", invalid="ignore"):
        R = cfg.allow_replacement
        states = [("mu_0", m["all"], "tau"), ("v_0", m["variance"], "range_v"),
                  ("R_0", m["hoeffding"], "range_R"), ("cgf_0", m["chernoff"], "range_K"),
                  ("replacement_mu", m["all"] & R, "tau"),
                  ("replacement_v", m["variance"] & R, "range_v"),
                  ("R_new", m["hoeffding"] & R, "range_R"),
                  ("cgf_new", m["chernoff"] & R, "range_K")]
        for key, applies, bound in states:
            value = getattr(cfg, key)
            check(applies, _le(0.0, value) & _le(value, getattr(cfg, bound)), key, in_range)
        if not R.any():
            return
        chi, c2, c1, side = _quad_coefficients(cfg, m)
        mu = cfg.replacement_mu
        check(m["quadratic"] & R, _le(mu, side), "replacement_mu",
              "must satisfy the side row of the reliability row (mu <= tau, or mu <= tau - c "
              "at a bernstein cell)")
        cap = _cap(mu, cfg.tau, c2, c1, cfg.reliability_impl, cfg.tangent_ref, cfg.pwl_points)
        row = ("must satisfy the reliability row on a replacement day, "
               "in the form of reliability_impl")
        check(m["quadratic"] & ~m["hoeffding"] & R, _le(chi, cap), "replacement_v", row)
        check(m["hoeffding"] & R, _le(chi, cap), "R_new", row)
        check(m["markov"] & R, _le(mu, cfg.epsilon * cfg.tau), "replacement_mu",
              "must be <= epsilon*tau at a markov cell")
        ig = m["inverse_gaussian"] & R
        if ig.any():
            check(ig, _le(mu, _ig_caps(cfg, ig)), "replacement_mu",
                  "must be <= the mean cap tau/E[Z | Z > q] at an inverse_gaussian cell")
        if m["gamma"].any():
            check(m["gamma"] & R, _le(mu, _gamma_caps(cfg, m["gamma"] & R)), "replacement_mu",
                  "must be <= the Gamma cap A_1(beta_star*tau, epsilon)/beta_star at a gamma cell")


def _ig_caps(cfg: FleetConfig, cells: np.ndarray) -> np.ndarray:
    """The cap ``mu_bar`` of Eq. ig_row at the inverse Gaussian cells of ``cells``; NaN elsewhere.

    ``inverse_gaussian.py`` loads without Gurobi.
    """
    from fleet_management.degradation_model.inverse_gaussian import ig_mean_cap
    caps = np.full(cfg.tau.shape, np.nan)
    for i, l in np.argwhere(cells):
        caps[i, l] = ig_mean_cap(float(cfg.eta[i, l]), float(cfg.tau[i, l]),
                                 float(cfg.epsilon[i, l]))
    return caps


def _gamma_caps(cfg: FleetConfig, cells: np.ndarray) -> np.ndarray:
    """The cap ``A_1(beta* tau, epsilon)/beta*`` of Eqs. gm_betastar and gm_row at the Gamma
    cells of ``cells``; NaN elsewhere. ``gamma.py`` loads without Gurobi.
    """
    from fleet_management.degradation_model.gamma import mean_cap, smallest_rate
    mu_inc = _lookup(cfg.mu, cfg.mu_trans, cfg.H1, cfg.H2)
    beta_inc = _lookup(cfg.gamma_beta, cfg.gamma_beta_trans, cfg.H1, cfg.H2)
    mu_off = off_profile(cfg, "mu_off")
    caps = np.full(cfg.tau.shape, np.nan)
    for i, l in np.argwhere(cells):
        # the off-mission days join the terms of Eq. gm_betastar with their rate
        beta_star = smallest_rate(
            np.concatenate([mu_inc[i, l].ravel(), mu_off[i, l]]),
            np.concatenate([beta_inc[i, l].ravel(),
                            np.full(mu_off.shape[2], cfg.gamma_beta_off[i, l])]),
            float(cfg.mu_0[i, l]), float(cfg.gamma_beta_0[i, l]),
            float(cfg.replacement_mu[i, l]), float(cfg.gamma_beta_new[i, l]),
            bool(cfg.allow_replacement[i, l]))
        caps[i, l] = mean_cap(beta_star, float(cfg.tau[i, l]), float(cfg.epsilon[i, l]))
    return caps


def base_range(cfg: FleetConfig, q: str) -> np.ndarray:
    """``S_s = max(s_0, s_new, sbar_row)`` of the tracked quantity ``q``, (F, L): the natural range
    ``M_s`` without the off-mission increment (spec, Eq. a_mmu and the relaxation rows V1 to V3).
    NaN where ``q`` is not tracked. ``natural_range`` is this plus the largest off-mission increment.
    """
    return _range_parts(cfg, q)[0]


def natural_range(cfg: FleetConfig, q: str) -> np.ndarray:
    """Natural range ``M_s`` of the tracked quantity ``q`` (``mu``, ``v``, ``R``, ``K``), (F, L) (spec, Eq. a_mmu).

    ``M_s = max(s_0, s_new, sbar_row) + delta_off``: ``s_new`` counts only where
    ``allow_replacement`` is true; ``delta_off`` is the largest off-mission increment of ``s``
    (both phases; 0 without one); ``sbar_row`` is the largest value the rows allow on a day
    ``k >= 1``. For the mean: the IG cap (Eq. ig_row), the Gamma cap (Eq. gm_row),
    ``epsilon*tau`` (Markov), ``tau - kappa/s`` (Chernoff) and the side-row bound (``tau``, or
    ``tau - c`` at a Bernstein cell) at the other cells. For ``v``, ``R`` and ``K``: the
    ranges ``V_max``, ``V^C``, ``V^B``, ``2 tau^2/kappa`` and ``s tau - kappa``. NaN where
    ``q`` is not tracked. This is the only place that computes it; ``set_natural_ranges``
    stores the four results in ``cfg.range_mu``, ``range_v``, ``range_R`` and ``range_K``.
    """
    base, off, row = _range_parts(cfg, q)
    return np.where(np.isnan(row), np.nan, base + off)


def _range_parts(cfg: FleetConfig, q: str):
    """``(S_s, delta_off, sbar_row)`` of the tracked quantity ``q``, each (F, L); see ``natural_range``.

    ``S_s`` and ``sbar_row`` are NaN where ``q`` is not tracked; ``delta_off`` is the largest
    off-mission increment (0 without one).
    """
    m = _masks(cfg.model, cfg.bound_method, cfg.repair_model, cfg.reliability_impl)
    tau, eps = cfg.tau, cfg.epsilon
    R = cfg.allow_replacement
    with np.errstate(divide="ignore", invalid="ignore"):
        if q == "mu":
            kappa = np.log(1.0 / eps)
            side = np.where(m["bernstein"], tau - kappa * row_support(cfg) / 3.0, tau)
            ig = _ig_caps(cfg, m["inverse_gaussian"]) if m["inverse_gaussian"].any() else side
            ga = _gamma_caps(cfg, m["gamma"]) if m["gamma"].any() else side
            row = np.select([m["inverse_gaussian"], m["gamma"], m["markov"], m["chernoff"]],
                            [ig, ga, eps * tau, tau - kappa / cfg.s_chernoff], default=side)
            start, new, off = cfg.mu_0, cfg.replacement_mu, off_profile(cfg, "mu_off")
        else:
            row = dict(zip("vRK", _row_ranges(cfg, m, TIGHT_RANGES)))[q]
            start, new = {"v": (cfg.v_0, cfg.replacement_v), "R": (cfg.R_0, cfg.R_new),
                          "K": (cfg.cgf_0, cfg.cgf_new)}[q]
            if q == "v":
                off = np.where(m["wiener"][:, :, None], 0.0, off_profile(cfg, "v_off"))
            elif q == "R":
                off = off_profile(cfg, "support_off") ** 2      # the increment of R is b^2
            else:
                off = off_profile(cfg, "cgf_off")
        new = np.where(R, np.nan_to_num(new, nan=0.0), 0.0)
        base = np.maximum.reduce([np.nan_to_num(start, nan=0.0), new, row])
    return np.where(np.isnan(row), np.nan, base), off.max(axis=2), row


def set_natural_ranges(cfg: FleetConfig) -> None:
    """Set ``range_mu``, ``range_v``, ``range_R`` and ``range_K`` to ``natural_range`` (Eq. a_mmu)."""
    cfg.range_mu = natural_range(cfg, "mu")
    cfg.range_v = natural_range(cfg, "v")
    cfg.range_R = natural_range(cfg, "R")
    cfg.range_K = natural_range(cfg, "K")


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------
def load_config(data: dict) -> FleetConfig:
    """Check an input mapping and normalize it into a ``FleetConfig``.

    The keys are checked first (rejected, unknown, required), before any array is
    read.  Then come the sizes, the selectors, the cell values, the profiles and the
    run options, and last the checks of the spec section "Consistency Checks": state,
    increments, flags, models, natural ranges and replacement states.  A cell value, a
    selector or a profile is read only at the cells where its key applies.
    """
    _check_keys(data)
    F, M = _integer(data["F"], "F"), _integer(data["M"], "M")
    if F < 1 or M < 1:
        raise ValueError(f"'F' and 'M' must be >= 1 (got F={F}, M={M}).")
    if F <= M:
        raise ValueError(f"'F' must be > 'M' (got F={F}, M={M}).")
    H, H1, H2, T = _parse_horizon(data["H"])
    vehicles = _vehicles(data, "vehicles_per_mission", M, H2, 1)
    vehicles_trans = _vehicles(data, "vehicles_per_mission_trans", M, H1, None)
    d = _lookup(vehicles, vehicles_trans, H1, H2)
    need = d.sum(axis=0)                            # vehicles that the missions need, by day
    if F <= need.max():
        raise ValueError(f"'F' must be > the largest number of vehicles that the missions need "
                         f"on one day (got F={F}, largest={int(need.max())} "
                         f"on day k={int(np.argmax(need)) + 1}).")
    eligible = _flags(data, "eligible", F, M, per_column=False)
    _check_eligibility(eligible, d)
    L = _infer_L(data, F)
    everywhere = np.ones((F, L), dtype=bool)

    model = _selector(data, "model", F, L, everywhere, None, SUPPORTED_MODELS)
    repair_model = _selector(data, "repair_model", F, L, everywhere, "ardinf", REPAIR_MODELS)
    bound_method = _selector(data, "bound_method", F, L, model == "rainflow", "cantelli",
                             RAINFLOW_BOUNDS)
    m = _masks(model, bound_method, repair_model)
    reliability_impl = _selector(data, "reliability_impl", F, L, m["quadratic"], "exact",
                                 RELIABILITY_IMPLS, fill="exact")
    encoding = _selector(data, "encoding", F, L, everywhere, "bigm", ENCODINGS)
    m = _masks(model, bound_method, repair_model, reliability_impl)

    def cv(key, applies, default=None, optional=False):
        return _cell_value(data, key, F, L, applies, default, optional)

    def pf(key, Hs, applies, rates=False, required=False):
        return _profile(data, key, F, L, M, Hs, applies, rates, required)

    tau, epsilon, rho, mu_0 = (cv(key, everywhere) for key in ("tau", "epsilon", "rho", "mu_0"))
    s_chernoff = cv("s_chernoff", m["chernoff"])
    v_0 = cv("v_0", m["variance"], 0.0)
    support_0 = cv("support_0", m["bernstein"], 0.0)
    R_0 = cv("R_0", m["hoeffding"], 0.0)
    cgf_0 = cv("cgf_0", m["chernoff"], s_chernoff * mu_0)
    replacement_mu = cv("replacement_mu", everywhere, 0.0)
    replacement_v = cv("replacement_v", m["variance"], 0.0)
    support_new = cv("support_new", m["bernstein"], 0.0)
    R_new = cv("R_new", m["hoeffding"], 0.0)
    cgf_new = cv("cgf_new", m["chernoff"], s_chernoff * replacement_mu)
    anchor_mu_0 = cv("anchor_mu_0", m["ard1"], mu_0)
    anchor_v_0 = cv("anchor_v_0", m["variance_anchor"], v_0)
    anchor_R_0 = cv("anchor_R_0", m["ard1"] & m["hoeffding"], R_0)
    anchor_K_0 = cv("anchor_K_0", m["ard1"] & m["chernoff"], cgf_0)
    tangent_ref = cv("tangent_ref", m["tangent"], 0.5)
    sigma = cv("sigma", m["wiener"])
    eta = cv("eta", m["inverse_gaussian"])
    v_max_user = cv("v_max_user", m["variance"], optional=True)
    gamma_beta_0 = cv("gamma_beta_0", m["gamma"], optional=True)
    gamma_beta_new = cv("gamma_beta_new", m["gamma"], optional=True)
    gamma_beta_off = cv("gamma_beta_off", m["gamma"], optional=True)
    C_R, C_rep = cv("C_R", everywhere), cv("C_rep", everywhere)

    profiles = {}
    for key, applies, rates in (("mu", everywhere, False), ("v", m["v_profile"], False),
                                ("support", m["support"], False), ("cgf", m["chernoff"], False),
                                ("gamma_beta", m["gamma"], True)):
        profiles[key] = pf(key, H2, applies, rates, required=True)
        if f"{key}_trans" in data and key not in data:
            raise ValueError(f"'{key}_trans' needs the operating profile '{key}'.")
        profiles[f"{key}_trans"] = pf(f"{key}_trans", H1, applies, rates)

    for key, applies in (("mu_off", everywhere), ("v_off", m["v_profile"]),
                         ("support_off", m["support"]), ("cgf_off", m["chernoff"])):
        operating = _off_profile(data, key, F, L, H2, applies)
        if f"{key}_trans" in data and key not in data:
            raise ValueError(f"'{key}_trans' needs the operating profile '{key}'.")
        profiles[key] = np.zeros((F, L, H2)) if operating is None else operating
        profiles[f"{key}_trans"] = _off_profile(data, f"{key}_trans", F, L, H1, applies)

    pwl_points = _integer(data.get("pwl_points", 8), "pwl_points")
    if pwl_points < 1:
        raise ValueError("'pwl_points' must be an integer >= 1.")
    allow_repair = _flags(data, "allow_repair", F, L, per_column=True)
    allow_replacement = _flags(data, "allow_replacement", F, L, per_column=True)
    cycles = _cycles(data, F, L)
    replacement_as_new = _flag(data.get("replacement_as_new", False), "replacement_as_new")
    costs = {}
    for key in ("C_M", "C_D"):
        costs[key] = _number(data[key], key)
        if not (math.isfinite(costs[key]) and _le(0.0, costs[key])):
            raise ValueError(f"'{key}' must be a finite number >= 0.")
    penalty_type = data.get("penalty_type", "inf_norm")
    if penalty_type not in PENALTY_TYPES:
        raise ValueError(f"'penalty_type' must be one of {PENALTY_TYPES} (got {penalty_type!r}).")

    cfg = FleetConfig(
        F=F, M=M, L=L, H=H, H1=H1, H2=H2, T=T,
        vehicles_per_mission=vehicles, vehicles_per_mission_trans=vehicles_trans, d=d,
        component_names=_component_names(data.get("component_names", _ABSENT), L),
        model=model, repair_model=repair_model, bound_method=bound_method,
        reliability_impl=reliability_impl, encoding=encoding,
        tau=tau, epsilon=epsilon, tangent_ref=tangent_ref, rho=rho,
        anchor_mu_0=anchor_mu_0, anchor_v_0=anchor_v_0, anchor_R_0=anchor_R_0,
        anchor_K_0=anchor_K_0, mu_0=mu_0, v_0=v_0, support_0=support_0, R_0=R_0, cgf_0=cgf_0,
        replacement_mu=replacement_mu, replacement_v=replacement_v, support_new=support_new,
        R_new=R_new, cgf_new=cgf_new, s_chernoff=s_chernoff, sigma=sigma, eta=eta,
        v_max_user=v_max_user, gamma_beta_0=gamma_beta_0, gamma_beta_new=gamma_beta_new,
        gamma_beta_off=gamma_beta_off, eligible=eligible, allow_repair=allow_repair,
        allow_replacement=allow_replacement, cycles=cycles, C_R=C_R, C_rep=C_rep,
        pwl_points=pwl_points,
        replacement_as_new=replacement_as_new, C_M=costs["C_M"], C_D=costs["C_D"],
        penalty_type=penalty_type, **profiles,
        options=_run_options(data, H1, F),
    )
    _check_state(cfg)
    _warn_epsilon_limits(cfg)
    _check_increments(cfg)
    _check_flags(cfg)
    _derive(cfg)
    _check_models(cfg)
    _check_ranges(cfg)
    set_natural_ranges(cfg)
    cfg.symmetry_classes = symmetry_classes(cfg)
    return cfg


# Every FleetConfig attribute whose first axis is the vehicle (spec "Symmetry-Breaking Rows").
_VEHICLE_ARRAYS = (
    "eligible", "model", "repair_model", "bound_method", "reliability_impl", "encoding",
    "tau", "epsilon", "tangent_ref", "rho", "anchor_mu_0", "anchor_v_0", "anchor_R_0",
    "anchor_K_0", "mu_0", "v_0", "support_0", "R_0", "cgf_0", "replacement_mu",
    "replacement_v", "support_new", "R_new", "cgf_new", "s_chernoff", "sigma", "eta",
    "v_max_user", "gamma_beta_0", "gamma_beta_new", "gamma_beta_off", "allow_repair",
    "allow_replacement", "cycles", "C_R", "C_rep",
    "mu", "v", "support", "cgf", "gamma_beta",
    "mu_trans", "v_trans", "support_trans", "cgf_trans", "gamma_beta_trans",
    "mu_off", "v_off", "support_off", "cgf_off",
    "mu_off_trans", "v_off_trans", "support_off_trans", "cgf_off_trans",
    "support_const", "support_base", "range_mu", "range_v", "range_R", "range_K",
)


def symmetry_classes(cfg) -> list:
    """The classes of identical vehicles: lists of vehicle indices in increasing order.

    Vehicles i and i' are identical if every array of ``_VEHICLE_ARRAYS`` has equal values at
    i and i', NaN equal to NaN (an absent array, None, is equal to itself).  Only the
    classes with at least two vehicles are returned, ordered by their first vehicle.
    """
    def key(array, i):
        row = np.asarray(array[i])
        if row.dtype.kind in "fc":
            row = row.astype(float)
            nan = np.isnan(row)
            return (row.shape, (np.where(nan, 0.0, row) + 0.0).tobytes(), nan.tobytes())
        return (row.shape, row.dtype.kind, tuple(row.ravel().tolist()))

    groups = {}
    for i in range(cfg.F):
        signature = tuple(None if getattr(cfg, name) is None else key(getattr(cfg, name), i)
                          for name in _VEHICLE_ARRAYS)
        groups.setdefault(signature, []).append(i)
    return sorted((members for members in groups.values() if len(members) > 1),
                  key=lambda members: members[0])


def symmetry_relabel(source: dict, classes, days=None) -> tuple[dict, int]:
    """Relabel a warm-start source inside each class of identical vehicles.

    Spec, "Start, Hints and Completion". Inside each class (the members below the number of
    vehicles ``F'`` of the source), the vehicles are sorted by ``f = sum_k w_k x[i, 0, days[k]]``
    in non-increasing order; ties keep the index order. ``days[k]`` is the source day of the
    day ``k`` of the model (the day mapping of the warm start), so ``f`` is computed on the
    depot binaries mapped to the model, with the weights ``w_k = T - k`` of the model
    (``T = len(days)``, code day ``k = 0, ..., T - 1``). Without ``days``, the source is read
    on its own days (``days[k] = k``, ``T = T'``). Every array of the source with at least two
    axes and ``F'`` as first axis (``x``, ``m``, ``r``, ``r_cycles`` and the others) moves
    with its vehicle; the permutation commutes with the day mapping.
    Returns a new source and the number of vehicles that moved; the input is not changed.
    """
    if not source or source.get("x") is None:
        return source, 0
    x = np.asarray(source["x"], dtype=float)
    if x.ndim != 3:
        return source, 0                     # the shape check of the mapping reports it
    F_src, T_src = x.shape[0], x.shape[2]
    days = np.arange(T_src) if days is None else np.asarray(days, dtype=int)
    T = len(days)
    f = np.rint(x[:, 0, days]) @ (T - np.arange(T))
    perm = np.arange(F_src)
    moved = 0
    for members in classes:
        members = [i for i in members if i < F_src]
        order = sorted(members, key=lambda i: (-f[i], i))
        for a, i in enumerate(members):
            perm[i] = order[a]
            moved += int(order[a] != i)
    if moved == 0:
        return source, 0
    out = dict(source)
    for key, value in source.items():
        if (key != "d" and isinstance(value, np.ndarray) and value.ndim >= 2
                and value.shape[0] == F_src):
            out[key] = value[perm]
    for key in ("x", "m", "r", "r_cycles"):          # lists and other array-likes
        value = source.get(key)
        if value is not None and not isinstance(value, np.ndarray):
            array = np.asarray(value)
            if array.ndim >= 2 and array.shape[0] == F_src:
                out[key] = array[perm]
    return out, moved


# ---------------------------------------------------------------------------
# Input reader
# ---------------------------------------------------------------------------
INPUT_EXTENSIONS = (".yaml", ".yml", ".json", ".h5", ".hdf5")


def read_input(path) -> dict:
    """Read an input file (YAML, JSON or HDF5, chosen by the extension) into one mapping."""
    suffix = Path(path).suffix.lower()
    if suffix in (".yaml", ".yml"):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix in (".h5", ".hdf5"):
        data = _read_hdf5(path)
    else:
        raise ValueError(
            f"Unsupported input file type '{suffix}'. "
            f"Supported types: {list(INPUT_EXTENSIONS)}"
        )
    if not isinstance(data, dict):
        raise TypeError(f"the input file {path} must hold one mapping from key names to values.")
    return data


def _read_hdf5(path) -> dict:
    """One entry per root attribute and per root dataset of a flat HDF5 file."""
    import h5py
    data = {}
    with h5py.File(path, "r") as f:
        for name, value in f.attrs.items():
            data[name] = _hdf5_value(value, text_json=True)
        for name, item in f.items():
            if isinstance(item, h5py.Group):
                raise ValueError(f"HDF5 input must be flat: '{name}' is a group.")
            if name in data:
                raise ValueError(f"HDF5 key '{name}' is both an attribute and a dataset.")
            data[name] = _hdf5_value(item[()], text_json=False)
    return data


def _hdf5_text(item):
    """Nested list of bytes or str -> the same nesting with UTF-8 ``str``."""
    if isinstance(item, list):
        return [_hdf5_text(x) for x in item]
    return item.decode("utf-8") if isinstance(item, bytes) else str(item)


def _hdf5_value(value, *, text_json: bool):
    """HDF5 value -> Python value: UTF-8 text, JSON text if asked, lists, plain scalars."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = str(value)
        if text_json and value[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                raise ValueError(f"HDF5 attribute text {value[:40]!r} is not valid JSON.")
        return value
    if isinstance(value, np.ndarray):
        return _hdf5_text(value.tolist()) if value.dtype.kind in "SOU" else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
