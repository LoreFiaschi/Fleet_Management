"""Lagrangian decomposition of one vehicle by groups of components: case_study/scripts/instance/bus_decomposition.py.

Tests on tiny synthetic instances. (a) with one group that holds every component the bound is the vehicle optimum; (b) with
several groups vehicle LP <= L_best <= vehicle optimum <= best primal value, and the primal schedule is feasible for the
whole vehicle problem; (c) the cost split; (d) the box on the duals; (e) the options and the groups, without Gurobi.
The tests that build a model need ``gurobipy``.
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fleet_management.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
import bus_decomposition as bd                                                  # noqa: E402
import dw_core                                                                  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny instances
# ---------------------------------------------------------------------------
def _data(F=2, M=1, L=1, H=(2, 4), mu=None, off=0.0, mu_0=0.1, new=0.05, rho=0.5, repair="ardinf", **changes):
    """Gamma cells with one rate 2; mission increments `mu` of the L components and M missions over the H2 days."""
    H2 = H[1]
    mu = mu if mu is not None else [[[0.17, 0.12, 0.2, 0.15][:H2] + [0.15] * max(0, H2 - 4)] * M] * L
    data = {"F": F, "M": M, "L": L, "H": list(H), "model": "gamma", "repair_model": repair, "encoding": "bigm",
            "tau": 1.0, "epsilon": 0.1, "rho": rho, "mu_0": mu_0, "replacement_mu": new, "mu": mu,
            "mu_off": off, "gamma_beta": 2.0, "gamma_beta_off": 2.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0}
    data.update(changes)
    return data


CASES = {
    "two_components": _data(L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]]],
                            allow_repair=[True, False], allow_replacement=[True, True], off=0.02, new=0.06),
    "three_components": _data(L=3, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]], [[0.2, 0.1, 0.12, 0.14]]],
                              allow_repair=[True, False, True], allow_replacement=[True, True, True], off=0.02,
                              new=0.06),
}
GROUPS = {"two_components": [[[0], [1]]], "three_components": [[[0], [1], [2]], [[0, 1], [2]]]}
CASE_GROUPS = [(case, groups) for case, options in GROUPS.items() for groups in options]
PRICES = [(0.3, 0.1, -0.02), (1.5, 0.4, 0.05)]                  # lambda_jk = a + b j + c k
OPTS = dict(time_limit=120.0, group_time_limit=60.0, start_time_limit=30.0, start_gap=0.0, primal_time_limit=30.0,
            verbose=False)


def _gp():
    gp = pytest.importorskip("gurobipy")
    if getattr(gp, "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")
    return gp


def _decomposition(case, groups, prices=PRICES[0], vehicle=1):
    """The Decomposition of `vehicle` of a tiny instance at the prices a + b j + c k."""
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(CASES[case])
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.Params.OutputFlag = 0
    ctx.model.update()
    split = dw_core.split_by_vehicle(ctx.model, cfg.F)
    ctx.model.dispose()
    a, b, c = prices
    lmbda = {key: a + b * key[0] + c * key[1] for key in split.link_rows}
    return bd.Decomposition(split, vehicle, groups, lmbda), split


def _optimum(dec):
    res = dec.full.solve_mip(60, 0.0)
    assert res["optimal"]
    return res["ObjVal"], res["solutions"][0]


def _close(a, b):
    return a == pytest.approx(b, rel=1e-6, abs=1e-6)


# ---------------------------------------------------------------------------
# (a) one group with every component
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("prices", PRICES)
def test_one_group_gives_the_vehicle_optimum(case, prices):
    dec, split = _decomposition(case, [list(range(len(GROUPS[case][0])))], prices)
    vmip, _ = _optimum(dec)
    result = bd.run(dec, bd.Options(**OPTS))
    assert _close(result["L_best"], vmip), (result["L_best"], vmip)
    assert result["reason"] == "converged" and _close(result["best_primal"], vmip)
    result["master"].dispose()
    dec.dispose()


# ---------------------------------------------------------------------------
# (b) several groups
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case,groups", CASE_GROUPS)
@pytest.mark.parametrize("prices", PRICES)
def test_the_bound_lies_between_the_vehicle_lp_and_the_vehicle_optimum(case, groups, prices):
    dec, split = _decomposition(case, groups, prices)
    vlp = dec.full.solve_lp(60)
    vmip, _ = _optimum(dec)
    result = bd.run(dec, bd.Options(**OPTS))
    tol = 1e-6 * max(abs(vmip), 1.0)
    assert vlp - tol <= result["L_best"] <= vmip + tol, (vlp, result["L_best"], vmip)
    assert result["best_primal"] is not None and result["best_primal"] >= vmip - tol
    w = result["best_vector"]
    assert dec.feasible(w)
    assert float(dec.full.obj @ w) == pytest.approx(result["best_primal"], rel=1e-6, abs=1e-6)
    assert result["L0"] <= result["L_best"] + tol
    assert result["center_ok"] and result["L0"] >= vlp - tol                  # L at the LP center is at least v^LP
    assert _close(result["copy_lp"], vlp) and _close(result["vlp"], vlp)
    assert result["reason"] in ("converged", "no column", "time limit")
    assert all(h["L_best"] >= h0["L_best"] - tol for h0, h in zip(result["history"], result["history"][1:]))
    result["master"].dispose()
    dec.dispose()


# ---------------------------------------------------------------------------
# (c) the cost split
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case,groups", CASE_GROUPS)
def test_the_group_costs_of_a_vehicle_solution_add_up_to_the_vehicle_objective(case, groups):
    dec, split = _decomposition(case, groups, PRICES[1])
    vmip, w = _optimum(dec)
    parts = [dec.group_cost(g, dec.project(w, g)) for g in range(dec.n_groups)]
    assert _close(sum(parts), vmip) and _close(sum(parts), float(dec.full.obj @ w))
    first = dec.base_cost[0][dec.shared_pos[0]]
    assert all(np.all(dec.base_cost[g][dec.shared_pos[g]] == 0.0) for g in range(1, dec.n_groups))
    assert first.shape == (dec.n_shared,)
    for g in range(dec.n_groups):                                     # the groups share the same shared variables
        assert [dec.problems[g].names[p] for p in dec.shared_pos[g]] == [split.names[v] for v in dec.shared_idx]
    # the priced objective of the groups adds up to the vehicle objective for every u (the rows of u cancel)
    u = np.random.default_rng(1).normal(size=(dec.n_groups - 1, dec.n_shared))
    total = 0.0
    for g in range(dec.n_groups):
        dec.set_prices(g, u)
        total += float(dec.problems[g].obj @ dec.project(w, g))
    assert _close(total, vmip)
    dec.dispose()


# ---------------------------------------------------------------------------
# the copy LP and the first center
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case,groups", CASE_GROUPS)
@pytest.mark.parametrize("prices", PRICES)
def test_the_copy_lp_equals_the_vehicle_lp_and_its_duals_give_a_bound_at_least_the_vehicle_lp(case, groups, prices):
    dec, split = _decomposition(case, groups, prices)
    vlp = dec.full.solve_lp(60)
    value, u = dec.copy_lp(60)
    assert _close(value, vlp) and u.shape == (dec.n_groups - 1, dec.n_shared)
    total = 0.0                                   # the LPs of the groups at u add up to v^LP
    for g in range(dec.n_groups):
        dec.set_prices(g, u)
        total += dec.problems[g].solve_lp(60)
    assert _close(total, vlp)
    dec.dispose()


def test_the_old_start_still_works():
    dec, split = _decomposition("three_components", [[0], [1], [2]], PRICES[1])
    vlp = dec.full.solve_lp(60)
    vmip, _ = _optimum(dec)
    result = bd.run(dec, bd.Options(center_from_lp=False, box_rel=0.0, stall=1000, pool=0, **OPTS))
    tol = 1e-6 * max(abs(vmip), 1.0)
    assert vlp - tol <= result["L_best"] <= vmip + tol and result["center_ok"] is None and result["copy_lp"] is None
    result["master"].dispose()
    dec.dispose()


def test_the_pool_and_the_stall_option_keep_the_bounds_valid():
    dec, split = _decomposition("three_components", [[0], [1], [2]], PRICES[0])
    vlp = dec.full.solve_lp(60)
    vmip, _ = _optimum(dec)
    result = bd.run(dec, bd.Options(pool=5, stall=1, **OPTS))
    tol = 1e-6 * max(abs(vmip), 1.0)
    assert vlp - tol <= result["L_best"] <= vmip + tol and result["history"][-1]["share"] == result["history"][-1]["share"]
    result["master"].dispose()
    dec.dispose()


# ---------------------------------------------------------------------------
# (d) the box
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("box", [0.5, 5.0])
def test_the_duals_of_every_master_solve_lie_in_the_box(box):
    dec, split = _decomposition("three_components", [[0], [1], [2]], PRICES[1])
    vmip, _ = _optimum(dec)
    result = bd.run(dec, bd.Options(box=box, **{k: v for k, v in OPTS.items()}))
    assert result["box_violation"] <= 1e-6
    assert result["L_best"] <= vmip + 1e-6 * max(abs(vmip), 1.0)
    assert result["delta"] >= box
    result["master"].dispose()
    dec.dispose()


def test_a_run_without_the_box_has_no_violation_to_report():
    dec, split = _decomposition("two_components", [[0], [1]], PRICES[0])
    result = bd.run(dec, bd.Options(box=0, **{k: v for k, v in OPTS.items()}))
    assert result["delta"] is None and result["box_violation"] == 0.0
    result["master"].dispose()
    dec.dispose()


# ---------------------------------------------------------------------------
# (e) the options and the groups (no Gurobi)
# ---------------------------------------------------------------------------
NAMES = ["Traction battery", "Steer tires", "Drive tires", "Inverter"]


def test_the_groups_parse_to_component_indices():
    assert bd.parse_groups("tire;battery;inverter", NAMES) == [[1, 2], [0], [3]]
    assert bd.parse_groups("Steer;drive ; battery, inverter", NAMES) == [[1], [2], [0, 3]]
    assert bd.parse_groups("steer;drive;battery;inverter", NAMES) == [[1], [2], [0], [3]]
    for bad in ("", " ", ";", "tire;", ";tire", "tire;;battery", "gearbox;tire", "tire;gearbox"):
        with pytest.raises(SystemExit):
            bd.parse_groups(bad, NAMES)


def test_the_groups_must_partition_the_components_with_variables():
    everything = {0, 1, 2, 3}
    bd.check_groups([[1, 2], [0], [3]], NAMES, everything)
    bd.check_groups([[0], [1, 2, 3]], NAMES, {0, 1, 2})                     # a component without variables is free
    with pytest.raises(SystemExit, match="in group 1 and in group 2"):      # a component in two groups
        bd.check_groups(bd.parse_groups("tire;steer", NAMES), NAMES, everything)
    with pytest.raises(SystemExit, match="in no group"):                    # a component with variables in no group
        bd.check_groups(bd.parse_groups("tire;battery", NAMES), NAMES, everything)
    with pytest.raises(SystemExit, match="no component with variables"):    # a group without any such component
        bd.check_groups([[0], [1, 2], [3]], NAMES, {0, 1, 2})


def test_the_options_parse():
    args = bd.build_parser().parse_args(
        ["x.yaml", "--vehicle", "44", "--groups", "tire;battery;inverter", "--time-limit", "100", "--group-time-limit",
         "20", "--start-time-limit", "5", "--box", "25", "--box-rel", "0.3", "--stall", "4", "--pool", "2",
         "--no-center-from-lp", "--tol", "1e-5", "--primal-every", "3", "--threads", "4",
         "--relaxation-rows", "--out", "r.md"])
    assert args.vehicle == 44 and args.groups == "tire;battery;inverter" and args.time_limit == 100.0
    assert args.group_time_limit == 20.0 and args.start_time_limit == 5.0 and args.box_min == 25.0 and args.tol == 1e-5
    assert args.box_rel == 0.3 and args.stall == 4 and args.pool == 2 and args.center_from_lp is False
    assert args.primal_every == 3 and args.threads == 4 and args.relaxation_rows and args.out == "r.md"
    defaults = bd.build_parser().parse_args(["x.yaml", "--vehicle", "0", "--groups", "tire"])
    assert (defaults.time_limit, defaults.group_time_limit, defaults.start_time_limit, defaults.box_min, defaults.tol,
            defaults.primal_every) == (3600.0, 600.0, 60.0, 50.0, 1e-6, 5)
    assert (defaults.box_rel, defaults.stall, defaults.pool, defaults.center_from_lp) == (0.2, 3, 3, True)
    for missing in (["x.yaml", "--groups", "tire"], ["x.yaml", "--vehicle", "0"]):
        with pytest.raises(SystemExit):
            bd.build_parser().parse_args(missing)


def test_the_script_refuses_bad_options():
    script = str(SCRIPTS / "bus_decomposition.py")
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=120).stdout
    for option in ("--vehicle", "--groups", "--box", "--group-time-limit", "--start-time-limit", "--primal-every"):
        assert option in out
    done = subprocess.run([sys.executable, script, "x.yaml", "--vehicle", "0", "--groups", "tire",
                           "--symmetry-breaking"], capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "symmetry" in done.stderr
    done = subprocess.run([sys.executable, script, "x.yaml", "--vehicle", "0", "--groups", "tire", "--box", "-1"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "box" in done.stderr


def test_the_report_states_the_groups_the_rounds_and_the_comparison():
    args = bd.build_parser().parse_args(["x.yaml", "--vehicle", "3", "--groups", "tire;battery"])
    size = {"variables": 9, "binaries": 6, "integers": 6, "rows": 5, "nonzeros": 20}
    dec = SimpleNamespace(full=SimpleNamespace(size=lambda: size), n_shared=4,
                          problems=[SimpleNamespace(size=lambda: size), SimpleNamespace(size=lambda: size)])
    history = [{"round": 0, "t": 1.0, "z": float("nan"), "L": -10.0, "L_best": -10.0, "gap": float("nan"),
                "added": [1, 1], "times": [0.5, 0.2], "optimal": [True, True], "delta": 50.0, "primal": -8.0, "art": 0.0,
                "share": 0.0},
               {"round": 1, "t": 3.0, "z": -8.5, "L": -9.0, "L_best": -9.0, "gap": 0.05, "added": [2, 0],
                "times": [0.5, 0.2], "optimal": [True, False], "delta": 50.0, "primal": -8.0, "art": 0.0,
                "share": 0.25}]
    stats = {"master": 0.1, "groups": 1.4, "primal": 0.3, "start": 0.2, "rounds": 1, "columns": 4, "master_solves": 2,
             "primal_solves": 2}
    result = {"reason": "time limit", "z_master": -8.5, "L_best": -9.0, "best_primal": -8.0, "history": history,
              "stats": stats, "box_violation": 0.0, "delta": 50.0, "start": {"value": -8.0, "bound": -12.0,
              "optimal": False, "time": 0.2}, "columns": [3, 1], "time": 3.0, "artificial": 0.0}
    text = "\n".join(bd.report_lines(args, ["battery", "tire"], [[1], [0]], dec, -11.0, result))
    assert "| 1 | tire | 9 | 6 | 5 | 20 | 3 |" in text and "| 2 | battery |" in text
    assert "vehicle LP / Lagrangian decomposition bound / best schedule: -11 / -9 / -8" in text
    assert "| 1 | 3.0 | -8.5 | -9 | -9 | 5.00e-02 | [2, 0] |" in text and "master LP 0.1 s" in text
    assert "| 25.00% |" in text and "share of the gap" in text and "center from LP True" in text
