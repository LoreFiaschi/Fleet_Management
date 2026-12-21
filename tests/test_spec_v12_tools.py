"""Tools of version 1.2 of the specification: the cycles of a cell in the greedy heuristic, the validators and
the reference model.

Every expected outcome comes from spec/spec.tex: "Cycles of a Cell" (chained trajectory, loop rows on the last
cycle, Eq. cy_cost, damage penalty per cycle), "Greedy Heuristic" (the sentence on cells with C > 1),
"Structural Validator" (bullet "Cycles") and "Validators of the Gamma Model" (bullet "Cycles"). Values are
dyadic fractions, so that every sum is exact. Results with the keys of the cycles are built by hand; no test
needs Gurobi.
"""

import numpy as np
import pytest

import reference_model as rm
from fleet_management import greedy_warm_start as gw
from fleet_management.config import load_config
from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
    validate_gamma_replay_schedule,
)
from fleet_management.degradation_model.gamma_utils.gamma_stochastic_validator import (
    validate_gamma_schedule,
    validate_gamma_stochastic_schedule,
)
from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
    validate_gamma_tail_bound_schedule,
)
from fleet_management.validation.validator import check_result, recomputed_objective

# These tests check the saved values as saved. The polish default (``validation/polish.py``)
# recomputes them, so these functions run with ``polish=False``; ``tests/test_polish.py``
# tests the polish.
import functools as _functools
check_result = _functools.partial(check_result, polish=False)
validate_gamma_replay_schedule = _functools.partial(validate_gamma_replay_schedule, polish=False)
validate_gamma_tail_bound_schedule = _functools.partial(validate_gamma_tail_bound_schedule, polish=False)
validate_gamma_schedule = _functools.partial(validate_gamma_schedule, polish=False)

COSTS = {"C_M": 1.0, "C_R": 0.0, "C_rep": 5.0, "C_D": 0.0}
RECORD_KEYS = ["i", "l", "k", "event", "field", "expected", "saved", "error"]


def _inverter(**changes):
    """Two vehicles, one mission, one inverse Gaussian cell each: no repair, positive increments, 3 cycles."""
    data = {"F": 2, "M": 1, "H": [1, 4], "model": "inverse_gaussian", "tau": 1.0, "epsilon": 0.5,
            "rho": 1.0, "mu_0": 0.0625, "eta": 0.25, "mu": 0.0625, "allow_repair": False,
            "allow_replacement": True, "cycles": 3, "verbose": 0, **COSTS}
    data.update(changes)
    return data


def _chain(cfg, source):
    """The oracle trajectory (cycles) of a source of the greedy heuristic."""
    return rm.cycle_trajectory(cfg, source["x"], source["m"], source["r"], source.get("r_cycles"))


def _cycle_result(cfg, source):
    """A consistent result with the keys of the cycles, built from a source and the reference model."""
    F, L, T, H1, H2 = cfg.F, cfg.L, cfg.T, cfg.H1, cfg.H2
    x, m, r, rc = source["x"], source["m"], source["r"], source["r_cycles"]
    out, chain = _chain(cfg, source)
    c_max = rc.shape[2]
    valid = (np.arange(c_max)[None, None, :, None] < cfg.cycles[:, :, None, None])
    z = np.zeros((F, L, T))
    zc = np.where(valid, 0.0, np.nan) * np.ones((F, L, c_max, H2))
    u = rm.u_value_cycles(cfg, chain)
    x0 = x[:, 0, :][:, None, :]
    result = {
        "status": "optimal", "F": F, "M": cfg.M, "L": L, "H1": H1, "H2": H2, "T": T,
        "x": x, "m": m, "r": r, "z": z, "u": u, "mu": out["mu"][..., 1:],
        "idle": x0 - m - r, "y_mu": out["mu"][..., H1],
        "r_cycles": np.where(valid, rc, np.nan), "z_cycles": zc,
        "mu_cycles": out["mu_cycles"],
        "idle_cycles": np.where(valid, x[:, 0, H1:][:, None, None, :] - m[:, :, None, H1:] - rc,
                                np.nan),
    }
    result["objective"] = rm.costs(cfg, x, r, z, u, r_cycles=rc, z_cycles=zc)["objective"]
    return result


def _checks(report):
    return {c["name"]: c for c in report["checks"]}


@pytest.fixture(scope="module")
def inverter():
    cfg = load_config(_inverter())
    source, report = gw.build_greedy_warm_start(cfg)
    return cfg, source, report


# ---------------------------------------------------------------------------
# Greedy heuristic
# ---------------------------------------------------------------------------
def test_greedy_finds_one_replacement_in_one_cycle_and_the_last_cycle_closes_the_loop(inverter):
    cfg, source, report = inverter
    rc = source["r_cycles"]
    assert rc.shape == (2, 1, 3, 4)
    assert report.repeatability_failures == 0 and report.repairs == 0
    for i in range(2):
        assert rc[i].sum() == 1.0                    # one replacement per vehicle, in one cycle
        assert rc[i, 0, :2].sum() == 0.0             # not in cycle 1 or 2: it would not close the loop
        assert rc[i, 0, 2].sum() == 1.0
    assert source["r"].sum() == 0.0                  # r holds the transitory phase and cycle 1
    # the replacement is on a depot day of the vehicle
    for i, l, c, h in np.argwhere(rc > 0):
        assert source["x"][i, 0, cfg.H1 + h] == 1.0
    # the reference trajectory of the last cycle closes the loop; the oracle agrees
    out, chain = _chain(cfg, source)
    assert rm.cycle_loop_excess(cfg, chain) == 0.0
    assert rm.cycle_safety(cfg, chain) >= 0.0
    # the last cycle ends with the replacement value plus the increments that follow it
    assert out["mu_cycles"][0, 0, 2, -1] == pytest.approx(0.0625)
    assert out["mu_cycles"][1, 0, 2, -1] == pytest.approx(0.0)


def test_greedy_reference_trajectory_equals_the_oracle_chain(inverter):
    cfg, source, _ = inverter
    _, chain = _chain(cfg, source)
    profiles = gw._profiles(cfg)
    for i in range(cfg.F):
        quantities = gw._cell_quantities(cfg, i, 0, profiles)
        states, _ = gw._reference_trajectory(cfg, source["x"], source["m"], source["r"], i, 0,
                                             quantities, source["r_cycles"])
        assert len(states["mu"]) == cfg.H1 + 3 * cfg.H2
        np.testing.assert_allclose(states["mu"], chain["mu"][i, 0, 1:], atol=1e-15)


def test_greedy_without_cycles_is_unchanged(inverter):
    cfg1 = load_config(_inverter(cycles=1))
    source, report = gw.build_greedy_warm_start(cfg1)
    assert "r_cycles" not in source
    assert report.repeatability_failures == 0 and report.replacements == 2
    cfg_default = load_config({key: value for key, value in _inverter().items() if key != "cycles"})
    other, _ = gw.build_greedy_warm_start(cfg_default)
    for key in ("x", "m", "r"):
        np.testing.assert_array_equal(source[key], other[key])


def test_greedy_mixed_cycles_copies_cycle_one_at_a_cell_with_one_cycle():
    cfg = load_config(_inverter(L=2, cycles=[[3, 1], [3, 1]], mu=0.125))
    source, _ = gw.build_greedy_warm_start(cfg)
    rc, r = source["r_cycles"], source["r"]
    assert rc.shape == (2, 2, 3, 4)
    np.testing.assert_array_equal(rc[:, 1, 0, :], r[:, 1, cfg.H1:])     # C = 1: cycle 1 is r
    assert rc[:, 1, 1:, :].sum() == 0.0                                 # no other cycle
    _, chain = _chain(cfg, source)
    assert rm.cycle_loop_excess(cfg, chain) == 0.0


def test_greedy_repair_is_shared_by_every_cycle():
    cfg = load_config(_inverter(allow_repair=True, allow_replacement=False, rho=0.5, mu=0.125,
                                C_R=1.0))
    source, report = gw.build_greedy_warm_start(cfg)
    # a repair acts in every cycle: it lives in m, and the chain applies it three times
    assert source["m"][:, :, cfg.H1:].sum() > 0
    assert source["r_cycles"].sum() == 0.0
    _, chain = _chain(cfg, source)
    assert (report.repeatability_failures == 0) == (rm.cycle_loop_excess(cfg, chain) <= 1e-9)


# ---------------------------------------------------------------------------
# Structural validator
# ---------------------------------------------------------------------------
def test_validator_passes_a_consistent_result_with_cycles(inverter):
    cfg, source, _ = inverter
    result = _cycle_result(cfg, source)
    report = check_result(cfg, result)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]
    # Eq. cy_cost: the depot term every day, the replacement term C_rep / C per replacement
    x0 = source["x"][:, 0, :].sum()
    assert recomputed_objective(cfg, result) == pytest.approx(x0 + 2 * 5.0 / 3.0)
    assert report["recomputed_objective"] == pytest.approx(result["objective"])


def test_validator_flags_a_replacement_of_a_cycle_on_a_non_depot_day(inverter):
    cfg, source, _ = inverter
    result = _cycle_result(cfg, source)
    rc = result["r_cycles"].copy()
    h = int(np.argwhere(source["x"][0, 0, cfg.H1:] == 0)[0, 0])        # a day without depot
    rc[0, 0, 1, h] = 1.0
    result["r_cycles"] = rc
    checks = _checks(check_result(cfg, result))
    assert not checks["depot_gating"]["passed"] and checks["depot_gating"]["violation"] == 1.0
    assert not checks["idle"]["passed"]                                 # idle_cycles no longer matches


def test_validator_flags_a_cycle_replacement_where_it_is_not_allowed():
    cfg = load_config(_inverter(allow_replacement=[[True], [False]], cycles=3))
    source, _ = gw.build_greedy_warm_start(cfg)
    x = source["x"].copy()
    h = int(np.argwhere(x[1, 1, cfg.H1:] == 0)[0, 0])                   # a day without a mission
    x[1, 0, cfg.H1 + h] = 1.0                                           # on a depot day ...
    rc = source["r_cycles"].copy()
    rc[1, 0, 1, h] = 1.0                                                # ... but replacement is not allowed
    assert _checks(check_result(cfg, _cycle_result(cfg, dict(source, x=x))))["depot_gating"]["passed"]
    result = _cycle_result(cfg, dict(source, x=x, r_cycles=rc))
    assert not _checks(check_result(cfg, result))["depot_gating"]["passed"]


def test_validator_flags_a_last_cycle_that_does_not_close_the_loop(inverter):
    cfg, source, _ = inverter
    open_source = dict(source, r_cycles=np.zeros_like(source["r_cycles"]))
    result = _cycle_result(cfg, open_source)
    # y_mu is the start of the repetitions: the last cycle ends above it
    checks = _checks(check_result(cfg, result))
    assert not checks["loop_mu"]["passed"]
    assert checks["loop_mu"]["violation"] == pytest.approx(3 * 0.0625 * 2)   # two served per cycle
    assert checks["binary"]["passed"] and checks["depot_gating"]["passed"]
    # day T of the last cycle, not of cycle 1, is compared: cycle 1 alone would close the loop
    assert result["mu"][0, 0, -1] - result["y_mu"][0] == pytest.approx(0.0625 * 2)


def test_validator_names_the_missing_keys_of_the_cycles(inverter):
    cfg, source, _ = inverter
    for key in ("r_cycles", "z_cycles", "mu_cycles", "idle_cycles"):
        result = _cycle_result(cfg, source)
        del result[key]
        with pytest.raises(ValueError, match=key):
            check_result(cfg, result)
    result = _cycle_result(cfg, source)
    result["mu_cycles"] = result["mu_cycles"][:, :, :2]
    with pytest.raises(ValueError, match="mu_cycles"):
        check_result(cfg, result)


def test_validator_with_one_cycle_everywhere_needs_no_cycle_key():
    cfg = load_config(_inverter(cycles=1))
    source, _ = gw.build_greedy_warm_start(cfg)
    traj = rm.reference_trajectory(cfg, source["x"], source["m"], source["r"])
    T = cfg.T
    result = {"status": "optimal", "F": 2, "M": 1, "L": 1, "H1": cfg.H1, "H2": cfg.H2,
              "x": source["x"], "m": source["m"], "r": source["r"], "z": np.zeros((2, 1, T)),
              "u": 0.0, "mu": traj["mu"][..., 1:], "y_mu": traj["mu"][..., cfg.H1]}
    result["objective"] = rm.costs(cfg, source["x"], source["r"], result["z"], 0.0)["objective"]
    assert check_result(cfg, result)["passed"]


# ---------------------------------------------------------------------------
# Reference model
# ---------------------------------------------------------------------------
def test_oracle_chains_the_cycles_and_agrees_with_the_greedy(inverter):
    cfg, source, _ = inverter
    out, chain = _chain(cfg, source)
    # vehicle 0 serves on the operating days 2 and 4 of every cycle; its replacement is on day 3 of cycle 3
    served = source["x"][0, 1, cfg.H1:]
    assert served.tolist() == [0.0, 1.0, 0.0, 1.0]
    expected = [0.0625 + 0.0625]                                   # day H1: mu_0 plus the service of day 1
    s = expected[0]
    for c in range(3):
        for h in range(4):
            if source["r_cycles"][0, 0, c, h]:
                s = 0.0
            elif served[h]:
                s += 0.0625
            expected.append(s)
    np.testing.assert_allclose(out["mu_cycles"][0, 0].ravel(), expected[1:], atol=1e-15)
    np.testing.assert_allclose(chain["mu"][0, 0, cfg.H1 + 1:], expected[1:], atol=1e-15)
    # the base key holds the transitory phase and cycle 1
    np.testing.assert_allclose(out["mu"][0, 0, cfg.H1 + 1:], out["mu_cycles"][0, 0, 0], atol=1e-15)


def test_oracle_cost_and_penalty_of_cycles():
    cfg = load_config(_inverter(L=2, cycles=[[2, 1], [2, 1]], C_D=1.0, mu=0.125, C_R=1.0))
    x = np.zeros((2, 2, 5))
    x[0, 1, [0, 2, 4]] = 1.0
    x[1, 1, [1, 3]] = 1.0
    x[1, 0, [0, 2, 4]] = 1.0
    x[0, 0, [1, 3]] = 1.0
    m = np.zeros((2, 2, 5))
    r = np.zeros((2, 2, 5))
    rc = np.zeros((2, 2, 2, 4))
    rc[0, 0, 1, 0] = 1.0                                            # cycle 2, day k = 2
    out, chain = rm.cycle_trajectory(cfg, x, m, r, rc)
    u = rm.u_value_cycles(cfg, chain)
    mu_c = out["mu_cycles"]
    best = max(float(out["mu"][i, :, 1:2].sum()) for i in range(2))             # the transitory day
    for i in range(2):
        for c in range(2):
            for h in range(4):
                best = max(best, sum(mu_c[i, l, c % int(cfg.cycles[i, l]), h] for l in range(2)))
    assert u == pytest.approx(best)
    # cost: cycle 2 replaces once, on the day of index 1: C_rep / 2 there; C_M on every depot day
    cost = rm.costs(cfg, x, r, np.zeros((2, 2, 5)), u, r_cycles=rc,
                    z_cycles=np.zeros((2, 2, 2, 4)))
    assert cost["step_costs"][1] == pytest.approx(1.0 + 5.0 / 2.0)
    assert cost["step_costs"][2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Gamma validators
# ---------------------------------------------------------------------------
def _gamma(**changes):
    data = {"F": 2, "M": 1, "L": 1, "H": [1, 2], "model": "gamma", "tau": 2.0, "epsilon": 0.1,
            "rho": 0.5, "mu_0": 0.125, "mu": 0.25, "gamma_beta": 20.0, "gamma_beta_0": 20.0,
            "cycles": 2, "allow_repair": False, "verbose": 0, **COSTS}
    data.update(changes)
    return data


def _gamma_result(cfg, replace_cycle=1):
    """Vehicle 0 serves on day 1 and on the second operating day; vehicle 1 on the first operating day.

    Vehicle 0 replaces its cell in cycle 2 (index ``replace_cycle``) on the first operating day, a depot day.
    The saved states are those of the hand computation: 0.375 on day 1; cycle 1: 0.375, 0.625;
    cycle 2: 0.0, 0.25.
    """
    x = np.zeros((2, 2, 3))
    x[0, 1, [0, 2]] = 1.0
    x[1, 1, 1] = 1.0
    x[0, 0, 1] = 1.0                                               # the depot day of vehicle 0
    m, r = np.zeros((2, 1, 3)), np.zeros((2, 1, 3))
    rc = np.zeros((2, 1, 2, 2))
    rc[0, 0, replace_cycle, 0] = 1.0
    out, _ = rm.cycle_trajectory(cfg, x, m, r, rc)
    return {"status": "optimal", "T": 3, "model": np.array([["gamma"], ["gamma"]]), "x": x, "m": m,
            "r": r, "z": np.full((2, 1, 3), np.nan), "mu": out["mu"][..., 1:],
            "r_cycles": rc, "mu_cycles": out["mu_cycles"],
            "y_mu": np.array([[0.375], [0.625]]),           # the start of the repetitions
            "z_cycles": np.full((2, 1, 2, 2), np.nan)}


def test_gamma_replay_with_cycles_matches_a_hand_computation():
    cfg = load_config(_gamma())
    result = _gamma_result(cfg)
    # hand computation, vehicle 0: day 1: 0.125 + 0.25; cycle 1: idle, then a service; cycle 2: replacement
    # (value 0), then a service
    np.testing.assert_allclose(result["mu"][0, 0], [0.375, 0.375, 0.625], atol=1e-15)
    np.testing.assert_allclose(result["mu_cycles"][0, 0], [[0.375, 0.625], [0.0, 0.25]], atol=1e-15)
    report = validate_gamma_replay_schedule(cfg, result)
    assert report["valid"], report["violations"]
    assert report["transitions_checked"] == 2 * (1 + 2 * 2)
    assert report["replacements"] == 1 and report["repairs"] == 0


def test_gamma_replay_record_names_the_cycle():
    cfg = load_config(_gamma())
    result = _gamma_result(cfg)
    result["mu_cycles"] = result["mu_cycles"].copy()
    result["mu_cycles"][0, 0, 1, 1] = 0.125                         # reference 0.25: error 0.125
    report = validate_gamma_replay_schedule(cfg, result)
    assert not report["valid"]
    record = [v for v in report["violations"] if v["field"] == "tracked_mean"][0]
    assert record["cycle"] == 2 and record["k"] == 2 and (record["i"], record["l"]) == (0, 0)
    assert record["event"] == "mission"
    assert record["expected"] == pytest.approx(0.25) and record["error"] == pytest.approx(0.125)
    # a violation of the transitory phase at a cell with cycles has cycle None
    result = _gamma_result(cfg)
    result["mu"] = result["mu"].copy()
    result["mu"][0, 0, 0] = 0.25
    record = validate_gamma_replay_schedule(cfg, result)["violations"][0]
    assert record["k"] == 0 and record["cycle"] is None


def test_gamma_replay_reads_the_replacement_of_the_cycle():
    cfg = load_config(_gamma())
    result = _gamma_result(cfg)
    without = dict(result, r_cycles=np.zeros((2, 1, 2, 2)))         # cycle 2 no longer replaces
    report = validate_gamma_replay_schedule(cfg, without)
    # the reference of cycle 2 is 0.625 on the first day and 0.875 on the second: above the saved states
    fields = {(v["k"], v["cycle"], v["event"]) for v in report["violations"]}
    assert (1, 2, "idle") in fields and (2, 2, "mission") in fields
    # the state of the chain is carried on from the end of cycle 1
    first = [v for v in report["violations"] if v["k"] == 1 and v["cycle"] == 2][0]
    assert first["expected"] == pytest.approx(0.625) and first["saved"] == pytest.approx(0.0)


def test_gamma_replay_repeatability_reads_the_last_cycle():
    cfg = load_config(_gamma())
    closed = _gamma_result(cfg)
    assert validate_gamma_replay_schedule(cfg, closed)["valid"]
    # without a replacement in cycle 2 the last cycle ends at 0.875 > y: cycle 1 alone would not show it
    open_cfg_result = _gamma_result(cfg, replace_cycle=1)
    open_cfg_result["r_cycles"] = np.zeros((2, 1, 2, 2))
    out, _ = rm.cycle_trajectory(cfg, open_cfg_result["x"], open_cfg_result["m"],
                                 open_cfg_result["r"], open_cfg_result["r_cycles"])
    open_cfg_result["mu_cycles"] = out["mu_cycles"]
    report = validate_gamma_replay_schedule(cfg, open_cfg_result)
    record = [v for v in report["violations"] if v["field"] == "repeatability"][0]
    assert record["cycle"] == 2 and record["saved"] == pytest.approx(0.875)
    assert record["error"] == pytest.approx(0.875 - 0.375)


def test_gamma_record_of_a_cell_with_one_cycle_keeps_its_format():
    cfg = load_config(_gamma(cycles=1))
    result = _gamma_result(load_config(_gamma()))
    result = {key: value for key, value in result.items() if not key.endswith("_cycles")}
    out = rm.reference_trajectory(cfg, result["x"], result["m"], result["r"])
    result["mu"] = out["mu"][..., 1:].copy()
    result["y_mu"] = np.array([[1.0], [1.0]])
    assert validate_gamma_replay_schedule(cfg, result)["valid"]
    result["mu"][0, 0, 2] -= 0.0625
    report = validate_gamma_replay_schedule(cfg, result)
    assert report["violations"] and all(list(v) == RECORD_KEYS for v in report["violations"])


def test_gamma_exact_and_monte_carlo_validators_replay_the_cycles():
    cfg = load_config(_gamma())
    result = _gamma_result(cfg)
    exact = validate_gamma_tail_bound_schedule(cfg, result, include_steps=True)
    assert exact["valid"], exact["violations"]
    assert exact["transitions_checked"] == 10
    steps = [s for s in exact["steps"] if (s["i"], s["l"]) == (0, 0)]
    assert [s["cycle"] for s in steps] == [None, 1, 1, 2, 2]
    # the exact mean of cycle 2 follows the replacement: 0, then one service of mean 0.25
    assert steps[3]["exact_mean"] == pytest.approx(0.0, abs=1e-12)
    assert steps[4]["exact_mean"] == pytest.approx(0.25)
    stochastic = validate_gamma_stochastic_schedule(cfg, result, repetitions=200, batch_size=100)
    assert all("worst_cycle" in cell for cell in stochastic["cells"])
    both = validate_gamma_schedule(cfg, result, mode="both", repetitions=200, batch_size=100)
    assert both["deterministic"]["valid"]
    # a replacement of cycle 2 that the result lacks gives a larger state in the replay of the exact validator
    without = dict(result, r_cycles=np.zeros((2, 1, 2, 2)))
    assert not validate_gamma_tail_bound_schedule(cfg, without)["valid"]


def test_gamma_validators_refuse_a_result_without_the_states_of_the_cycles():
    cfg = load_config(_gamma())
    result = _gamma_result(cfg)
    del result["mu_cycles"]
    with pytest.raises(ValueError, match="mu_cycles"):
        validate_gamma_replay_schedule(cfg, result)
