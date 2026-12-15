"""Alignment fixes of version 2.2 of the specification.

Every expected outcome comes from spec/spec.tex:

* Greedy Heuristic, loop pass, step 2: the side-row violation of a cell is divided by tau.
* Result Dictionary: z is NaN wherever it is not built (C_R = 0 or allow_repair = false), on every day.

The test that builds and solves a model needs a real ``gurobipy`` and skips on the stand-in.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from fleet_management import greedy_warm_start


def test_cell_excess_side_row_divided_by_tau(monkeypatch):
    """range_mu = 0.9 differs from tau = 0.4: the side-row excess is 0.2 / 0.4, not 0.2 / 0.9."""
    cfg = SimpleNamespace(H1=2, tau=np.array([[0.4]]), pwl_points=8)
    states = {"mu": np.array([0.5, 0.5, 0.5])}          # no loop excess; mu - side = 0.2
    monkeypatch.setattr(greedy_warm_start, "_reference_trajectory",
                        lambda *args: (states, {}))
    monkeypatch.setattr(greedy_warm_start, "_row_cap", lambda mu, *args: np.full_like(mu, 10.0))
    quantities = [{"q": "mu", "range": 0.9}]
    rows = {"q": "mu", "kind": "row", "c2": 0.0, "c1": 0.0, "form": "linear", "tangent_ref": 0.0,
            "side": np.array([0.3, 0.3, 0.3]), "v_max_user": float("inf")}
    e, raw, mean_ratio = greedy_warm_start._cell_excess(cfg, None, None, None, 0, 0,
                                                        quantities, rows)
    assert e == pytest.approx(0.2 / 0.4)
    assert raw == pytest.approx(0.2)
    assert mean_ratio == pytest.approx(0.5 / 0.4)


def _gp():
    return pytest.importorskip("gurobipy")


def _solves():
    if getattr(_gp(), "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")


def _data(**changes) -> dict:
    data = {
        "F": 2, "M": 1, "H": [2, 2], "model": "inverse_gaussian", "repair_model": "ardinf",
        "tau": 1.0, "epsilon": 0.1, "rho": 0.2, "eta": 0.5,
        "mu_0": 0.1, "replacement_mu": 0.05,
        "mu": [[[[0.15, 0.15]]], [[[0.0, 0.0]]]],
        "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
        "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0,
    }
    data.update(changes)
    return data


@pytest.mark.parametrize("allow_repair", [True, False])
@pytest.mark.parametrize("mode", ["total", "operating_average"])
def test_z_nan_where_not_built(allow_repair, mode):
    """With allow_repair = false, z is NaN on every day, the transitory days included."""
    _solves()
    from fleet_management.solver import solve_mapping
    result = solve_mapping(_data(allow_repair=allow_repair, objective_mode=mode), None)
    z = np.asarray(result["z"], dtype=float)
    if allow_repair:
        assert not np.isnan(z).all()
    else:
        assert np.isnan(z).all()
