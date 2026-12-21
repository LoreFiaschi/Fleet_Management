"""Input layer of version 1.2 of the specification (no Gurobi needed): the key ``cycles``.

Every expected outcome comes from spec/spec.tex: "Input Specification" (the row of ``cycles``) and
"Consistency Checks" (list "Repair and replacement flags": ``cycles`` is an integer >= 1 at every cell).

Inputs are small mappings written inline: F = 4 vehicles, M = 2 missions, L = 2 components, H = [2, 3].
"""

import numpy as np
import pytest

from fleet_management.config import CANONICAL_KEYS, load_config

F, M, L, H1, H2 = 4, 2, 2, 2, 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gauss(**changes):
    """A Gaussian fleet; ``changes`` replace keys, the value ``None`` removes one."""
    data = {"F": F, "M": M, "L": L, "H": [H1, H2], "model": "gaussian", "tau": 1.0,
            "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "v_0": 0.0, "mu": 0.05, "v": 0.0001,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return data


def _refuse(data, *words):
    """load_config raises ValueError, and its message contains every word."""
    with pytest.raises(ValueError) as info:
        load_config(data)
    for word in words:
        assert word in str(info.value), f"{word!r} not in {str(info.value)!r}"
    return str(info.value)


# ---------------------------------------------------------------------------
# Accepted shapes
# ---------------------------------------------------------------------------
def test_cycles_is_a_canonical_key():
    assert "cycles" in CANONICAL_KEYS


def test_default_is_one_everywhere():
    cfg = load_config(_gauss())
    assert cfg.cycles.shape == (F, L)
    assert cfg.cycles.dtype == np.int64
    assert (cfg.cycles == 1).all()


def test_scalar():
    cfg = load_config(_gauss(cycles=3))
    assert cfg.cycles.dtype == np.int64
    assert (cfg.cycles == 3).all()


def test_list_of_L_is_tiled_over_the_vehicles():
    cfg = load_config(_gauss(cycles=[2, 5]))
    assert cfg.cycles.shape == (F, L)
    assert (cfg.cycles[:, 0] == 2).all() and (cfg.cycles[:, 1] == 5).all()


def test_full_array():
    values = np.arange(1, F * L + 1).reshape(F, L)
    cfg = load_config(_gauss(cycles=values.tolist()))
    assert cfg.cycles.dtype == np.int64
    assert (cfg.cycles == values).all()


def test_float_with_integer_value_is_accepted():
    cfg = load_config(_gauss(cycles=[2.0, 1.0]))
    assert cfg.cycles.dtype == np.int64
    assert (cfg.cycles[:, 0] == 2).all()
    assert (load_config(_gauss(cycles=4.0)).cycles == 4).all()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", [0, -1])
def test_scalar_below_one_is_refused(value):
    _refuse(_gauss(cycles=value), "cycles", ">= 1", "i=0", "l=0")


def test_entry_below_one_names_the_cell():
    full = np.ones((F, L), dtype=int)
    full[2, 1] = 0
    _refuse(_gauss(cycles=full.tolist()), "cycles", "i=2", "l=1")
    _refuse(_gauss(cycles=[1, -1]), "cycles", "i=0", "l=1")


def test_non_integer_float_is_refused():
    _refuse(_gauss(cycles=2.5), "cycles", "integer")
    _refuse(_gauss(cycles=[1, 2.5]), "cycles", "l=1", "integer")


def test_non_integer_entry_of_a_full_array_names_the_cell():
    full = np.ones((F, L)).tolist()
    full[3][0] = 1.5
    _refuse(_gauss(cycles=full), "cycles", "i=3", "l=0", "integer")


def test_bool_is_refused():
    _refuse(_gauss(cycles=True), "cycles", "integer")
    _refuse(_gauss(cycles=[1, True]), "cycles", "l=1", "integer")


def test_string_is_refused():
    _refuse(_gauss(cycles="2"), "cycles", "integer")
    _refuse(_gauss(cycles=[1, "2"]), "cycles", "l=1", "integer")


def test_wrong_shape_is_refused():
    _refuse(_gauss(cycles=[1, 2, 3]), "cycles", "shape")
    _refuse(_gauss(cycles=[[1, 2]] * (F + 1)), "cycles", "shape")
