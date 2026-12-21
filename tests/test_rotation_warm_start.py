"""The depot-rotation warm start of the library, ``fleet_management.rotation_warm_start``.

Regression: with the improvement step off, the library reproduces the schedule of the first version of
``case_study/scripts/instance/rotation_start.py`` (policy ``default``) on the weekly case-study instance. Then the
improvement step (never worse, every check passes), a small synthetic fleet that is not the case study, and the
greedy heuristic as the unchanged fall-back. No Gurobi is needed.
"""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fleet_management.config import load_config, read_input
from fleet_management.greedy_warm_start import _profiles, build_greedy_warm_start
from fleet_management import rotation_warm_start as rw

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "case_study" / "scripts" / "instance" / "build_instance.py"
WRAPPER = ROOT / "case_study" / "scripts" / "instance" / "rotation_start.py"

needs_case = pytest.mark.skipif(not BUILDER.exists(), reason="the folder case_study is missing")


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# ===========================================================================
# The weekly case-study instance
# ===========================================================================
@pytest.fixture(scope="module")
def week_cfg(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_instance_rotation_lib", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path_factory.mktemp("rotation_week") / "week.json"
    assert module.main(["--period", "week", "--H1", "13", "--out", str(path), "--no-check"]) == 0
    return load_config(read_input(path))


@pytest.fixture(scope="module")
def construction(week_cfg):
    """The construction of the library with the improvement step off."""
    sched, info, runs, notes = rw.build_rotation(week_cfg, policy="default")
    return sched, info, runs


@needs_case
def test_geometry_of_the_case_study_comes_from_the_input(week_cfg):
    geo = rw.lane_geometry(week_cfg)
    assert (geo.lanes, geo.visits, geo.spacing, geo.period) == (4, 3, 17, 52)
    assert rw.lane_sizes(week_cfg.F, geo.lanes) == [17, 16, 16, 16]
    assert rw.visit_weeks(16, geo) == [16, 33, 50]
    renewed = rw.renewed_cells(week_cfg)
    names = [str(n) for n in week_cfg.component_names]
    assert [names[l] for l in range(week_cfg.L) if renewed[:, l].any()] == ["Tires steer", "Tires drive 1", "Tires drive 2"]
    assert not renewed[:, [names.index("Battery"), names.index("Inverter")]].any()


@needs_case
def test_library_without_improvement_reproduces_the_default_policy_of_the_script(week_cfg, construction):
    sched, _, runs = construction
    assert _digest(sched.x, sched.m, sched.r, sched.rc) == "a16f2536d1db0ec6"
    assert (int(sched.m.sum()), int(sched.r.sum()), int(sched.rc.sum())) == (247, 649, 605)
    result = rw.result_from_schedule(week_cfg, sched, _profiles(week_cfg), runs)
    assert result["objective"] == pytest.approx(18123494.703432195, rel=1e-12)
    assert rw.check_schedule(week_cfg, result)["passed"]
    source, report = rw.build_rotation_warm_start(week_cfg, improve=False)
    for key, array in (("x", sched.x), ("m", sched.m), ("r", sched.r), ("r_cycles", sched.rc)):
        assert np.array_equal(source[key], array)
    assert source["complete_binary_start"] is True and (source["H1"], source["H2"]) == (week_cfg.H1, week_cfg.H2)
    assert report.feasible and report.objective == report.objective_before_improvement
    assert (report.improvement_trials, report.improvement_gain) == (0, 0.0)
    assert (report.repairs, report.replacements) == (247, 649) and (report.lanes, report.visits_per_bus) == (4, 3)


@needs_case
def test_wrapper_script_calls_the_library(week_cfg, construction):
    spec = importlib.util.spec_from_file_location("rotation_start_wrapper", WRAPPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build_rotation is rw.build_rotation and module.run_cell is rw.run_cell
    sched = module.build_rotation(week_cfg)[0]
    assert _digest(sched.x, sched.m, sched.r, sched.rc) == "a16f2536d1db0ec6"


@needs_case
def test_improvement_never_raises_the_objective_and_keeps_every_check(week_cfg, construction):
    sched, _, _ = construction
    source, report = rw.build_rotation_warm_start(week_cfg, improve=True)
    assert report.objective <= report.objective_before_improvement
    assert report.objective_before_improvement == pytest.approx(18123494.703432195, rel=1e-12)
    assert report.improvement_gain == pytest.approx(report.objective_before_improvement - report.objective)
    assert report.improvement_gain > 0.0 and report.improvement_removed > 0       # the default plan is generous
    assert report.feasible and report.validator_passed and report.cells_above_cap == 0 and report.cells_not_settled == 0
    assert report.maximum_state_ratio <= 1.0 + 1e-9
    # the missions and the depot weeks do not change; only the interventions
    assert np.array_equal(source["x"], sched.x)
    assert source["m"].sum() + source["r"].sum() < sched.m.sum() + sched.r.sum()
    # an independent check of the improved schedule: the reference trajectory of every cell, then the validator
    improved = type(sched)(week_cfg, source["x"].copy())
    improved.m, improved.r, improved.rc = source["m"].copy(), source["r"].copy(), source["r_cycles"].copy()
    profiles = _profiles(week_cfg)
    runs = {}
    for i in range(week_cfg.F):
        for l in range(week_cfg.L):
            runs[(i, l)] = rw.run_cell(week_cfg, improved, i, l, rw._cell_quantities(week_cfg, i, l, profiles),
                                       rw._cell_rows(week_cfg, i, l, profiles))
            assert rw.cell_passes(runs[(i, l)])
    result = rw.result_from_schedule(week_cfg, improved, profiles, runs)
    assert rw.check_schedule(week_cfg, result)["passed"]
    assert result["objective"] == pytest.approx(report.objective, rel=1e-12)


@needs_case
def test_improvement_step_respects_its_time_limit(week_cfg, construction):
    sched, _, runs = construction
    copy = sched.copy()
    stats = rw.improve_schedule(week_cfg, copy, _profiles(week_cfg), dict(runs), [], time_limit=0.0)
    assert stats["stopped"] and stats["trials"] == 0
    assert all(np.array_equal(a, b) for a, b in ((copy.m, sched.m), (copy.r, sched.r), (copy.rc, sched.rc)))


# ===========================================================================
# A small synthetic fleet (not the case study)
# ===========================================================================
def _data(**changes) -> dict:
    """F = 10 buses, two missions of 4 buses each, H = [3, 12]; cell 0: one cycle, replaceable (renewed at every
    visit); cell 1: repairable, replaceable, two cycles. Two free depot slots per week."""
    data = {"F": 10, "M": 2, "L": 2, "H": [3, 12], "model": "inverse_gaussian", "tau": 1.0, "epsilon": 0.1,
            "rho": 0.5, "eta": 0.5, "mu_0": 0.1, "replacement_mu": 0.05, "mu": 0.03,
            "vehicles_per_mission": [[4] * 12, [4] * 12],
            "allow_repair": [False, True], "allow_replacement": True, "cycles": [[1, 2]] * 10,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0, "verbose": 0, "mip_gap": 0, "time_limit": 60}
    data.update(changes)
    return data


def test_synthetic_fleet_gets_a_feasible_start():
    cfg = load_config(_data())
    geo = rw.lane_geometry(cfg)
    assert (geo.lanes, geo.visits, geo.spacing, geo.period) == (2, 2, 6, 12)      # 10 - 8 free slots, 2 visits 6 weeks apart
    source, report = rw.build_rotation_warm_start(cfg, improve=False)
    x = source["x"]
    assert x.shape == (10, 3, cfg.T) and source["r_cycles"].shape == (10, 2, 2, 12)
    assert np.all(x[:, 1:, :].sum(axis=0) == cfg.d) and np.all(x.sum(axis=1) <= 1)
    assert x[:, 0, :].sum(axis=0).max() <= 2 and np.all(x[:, 1:, :] <= cfg.eligible[:, :, None])
    assert report.feasible and report.validator_passed and report.cells_above_cap == 0
    assert report.maximum_state_ratio <= 1.0
    # every bus has its visits; a renewed cell is replaced at every visit, the repairable cell is repaired
    assert np.array_equal(source["r"][:, 0, :], x[:, 0, :])
    assert np.array_equal(source["m"][:, 1, :], x[:, 0, :])
    assert not source["m"][:, 0, :].any()


def test_synthetic_fleet_improvement_lowers_the_objective():
    cfg = load_config(_data())
    _, plain = rw.build_rotation_warm_start(cfg, improve=False)
    source, better = rw.build_rotation_warm_start(cfg)
    assert better.feasible and better.validator_passed
    assert better.objective < plain.objective and better.improvement_gain > 0.0
    assert better.objective_before_improvement == pytest.approx(plain.objective)
    assert better.improvement_removed > 0 and better.improvement_trials >= better.improvement_removed
    assert better.repairs + better.replacements < plain.repairs + plain.replacements
    keys = better.as_dict()
    assert list(keys)[:3] == ["policy", "repairs", "replacements"] and isinstance(keys["notes"], list)


def test_synthetic_fleet_policy_repairs_as_needed_passes_the_checks():
    cfg = load_config(_data())
    _, base = rw.build_rotation_warm_start(cfg, improve=False)
    source, report = rw.build_rotation_warm_start(cfg, "repairs-as-needed", improve=True)
    assert report.feasible and report.objective <= base.objective


def test_cycles_of_one_give_a_source_without_r_cycles():
    cfg = load_config(_data(cycles=[[1, 1]] * 10))
    source, report = rw.build_rotation_warm_start(cfg, improve=False)
    assert "r_cycles" not in source and report.validator_passed


def test_unknown_policy_is_rejected():
    cfg = load_config(_data())
    with pytest.raises(ValueError, match="unknown policy"):
        rw.build_rotation_warm_start(cfg, "no-such-policy")


def test_the_lanes_have_room_for_every_bus():
    """F buses need F <= lanes x period places; 10 buses with 9 busy and a period of 1 have 1 place only."""
    cfg = load_config(_data(H=[1, 1], vehicles_per_mission=[[4], [5]]))
    with pytest.raises(ValueError, match="fewer slots than buses"):
        rw.lane_geometry(cfg)


# ===========================================================================
# The option visits
# ===========================================================================
def _fast_slow(slow=0.09, fast=0.15):
    """The synthetic fleet with buses 0-4 wearing faster (increment ``fast``) than buses 5-9 (``slow``)."""
    mu = np.full((10, 2, 2), slow)
    mu[:5] = fast
    return load_config(_data(mu=mu.tolist()))


def test_visits_equal_is_the_default_and_unchanged():
    cfg = load_config(_data())
    a = rw.build_rotation(cfg)[0]
    b = rw.build_rotation(cfg, visits="equal")[0]
    assert _digest(a.x, a.m, a.r, a.rc) == _digest(b.x, b.m, b.r, b.rc)
    _, report = rw.build_rotation_warm_start(cfg, improve=False)
    assert report.visits_option == "equal" and report.visits_per_bus == 2
    assert [c["visits"] for c in report.visits_by_class] == [2.0]


def test_unknown_visits_is_rejected():
    with pytest.raises(ValueError, match="unknown visits"):
        rw.build_rotation(load_config(_data()), visits="no-such-option")


def test_need_is_larger_for_the_faster_wearing_buses():
    cfg = _fast_slow()
    needs = rw.visit_needs(cfg, _profiles(cfg))
    assert needs[:5].min() > needs[5:].max() > 0.0
    # renewed cell: H2 x increment / (cap - new), the cap of the synthetic cell being 0.3823...
    cap = rw._cell_rows(cfg, 0, 0, _profiles(cfg))["cap"]
    assert needs[0] == pytest.approx(12 * 0.15 / (cap - 0.05))


def test_allocation_is_in_proportion_to_the_needs_and_within_the_capacity():
    n = rw.allocate_visits([1.0, 2.0, 4.0], 14)                       # needs add up to 7: margin 2
    assert list(n) == [2, 4, 8] and n.sum() == 14
    n = rw.allocate_visits([6.0, 6.0, 1.0, 1.0], 8)                   # the needs exceed the capacity
    assert n.sum() <= 8 and n.min() >= 1 and n[0] >= n[2] and n[1] >= n[3]
    n = rw.allocate_visits([5.4] * 5 + [1.08] * 5, 24)
    assert n.sum() <= 24 and n[:5].min() > n[5:].max()
    assert rw.allocate_visits([30.0, 1.0], 40, period=12).max() <= 12   # at most one visit a week


def test_placement_has_one_bus_per_lane_and_week_and_even_gaps():
    n = [4, 4, 3, 2, 2, 1, 1, 1]
    calendar = rw.place_visits(n, 2, 12)
    slots = [(week, lane) for visits in calendar for week, lane in visits]
    assert len(slots) == len(set(slots)) == sum(n) and all(0 <= lane < 2 for _, lane in slots)
    assert [len(v) for v in calendar] == n
    assert all(len({w for w, _ in v}) == len(v) for v in calendar)             # one visit of a bus per week
    assert rw.cyclic_gap([w for w, _ in calendar[0]], 12) == 3                 # 4 visits in 12 weeks: gaps of 3
    assert rw.cyclic_gap([w for w, _ in calendar[2]], 12) <= 5


def test_by_need_gives_more_visits_to_the_faster_wearing_buses_within_the_capacity():
    cfg = _fast_slow()
    source, report = rw.build_rotation_warm_start(cfg, improve=False, visits="by-need")
    x = source["x"]
    visits = x[:, 0, :cfg.H2].sum(axis=1)
    assert visits[:5].sum() > visits[5:].sum() and visits[:5].min() >= visits[5:].max()
    assert visits.sum() <= 2 * cfg.H2 and x[:, 0, :].sum(axis=0).max() <= 2
    assert np.all(x[:, 1:, :].sum(axis=0) == cfg.d) and np.all(x.sum(axis=1) <= 1)
    assert report.validator_passed and report.visits_option == "by-need"
    assert [c["buses"] for c in report.visits_by_class] == [5, 5]
    assert report.visits_by_class[0]["visits"] < report.visits_by_class[1]["visits"]     # classes: increasing need


def test_by_need_reports_a_shortfall_and_does_not_raise():
    cfg = _fast_slow(slow=0.15, fast=0.3)                  # the needs exceed the 24 depot weeks
    needs = rw.visit_needs(cfg, _profiles(cfg))
    assert np.maximum(needs, 1.0).sum() > 24
    sched, info, runs, notes = rw.build_rotation(cfg, visits="by-need")
    assert int(info["depot"][:, :cfg.H2].sum()) <= 24
    assert sum(c["shortfall"] for c in info["visit_summary"]) > 0.0
    assert any("shortfall" in n for n in notes)


# ===========================================================================
# The greedy heuristic stays as the fall-back
# ===========================================================================
def test_greedy_warm_start_is_unchanged_by_the_rotation_start():
    cfg = load_config(_data(cycles=[[1, 1]] * 10))
    before, report = build_greedy_warm_start(cfg)
    rw.build_rotation_warm_start(cfg)                       # the rotation start leaves no state behind
    after, report_after = build_greedy_warm_start(cfg)
    assert sorted(before) == sorted(after) == sorted(["H1", "H2", "x", "m", "r", "complete_binary_start",
                                                      "completion_time_limit"])
    assert all(np.array_equal(before[k], after[k]) for k in ("x", "m", "r"))
    assert report.as_dict() == report_after.as_dict()
    assert np.all(before["x"][:, 1:, :].sum(axis=0) == cfg.d)
    assert not hasattr(report, "improvement_gain")          # the greedy report keeps its own keys

