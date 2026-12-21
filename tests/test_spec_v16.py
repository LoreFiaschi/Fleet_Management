"""Search controls (version 1.6 of the specification).

Every expected outcome comes from spec/spec.tex: the run options ``branch_priority``, ``partition``,
``partition_parts``, ``vehicle_groups``, ``partition_place`` and the subsection "Search Controls".

Small model: four vehicles, one mission, two components, ``H = [2, 3]`` (so ``H1 = 2``, ``H2 = 3``,
``T = 5``); the cell (1, 0) has 2 cycles, so its replacement binaries and selectors exist on the
virtual days 5, 6, 7 (the real days of the cycle 2 are 2, 3, 4 and the virtual day ``k >= T``
reads the real day ``H1 + (k - H1) mod H2``).

The tests that build a model need ``gurobipy`` (the recording stand-in is enough); the tests that
solve skip on the stand-in.
"""

import numpy as np
import pytest

from fleet_management.config import load_config

_F, _T, _H1, _H2 = 4, 5, 2, 3
_PRIORITY = {"replacement": 30, "repair": 20, "depot": 10, "mission": 5, "other": 1}


def _data(**changes) -> dict:
    data = {
        "F": _F, "M": 1, "L": 2, "H": [_H1, _H2], "model": "gaussian", "tau": 1.0,
        "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "v_0": 0.0, "mu": 0.05, "v": 0.0001,
        "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.5, "encoding": "indicator",
        "cycles": [[1, 1], [2, 1], [1, 1], [1, 1]],
        "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0,
    }
    data.update(changes)
    return data


def _gp():
    return pytest.importorskip("gurobipy")


def _solves():
    if getattr(_gp(), "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")


def _build(data):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    report = base.apply_search_controls(ctx)
    ctx.model.update()
    return ctx, report


def _continuous(ctx):
    from gurobipy import GRB
    return [v for v in ctx.model.getVars() if v.VType == GRB.CONTINUOUS]


# ---------------------------------------------------------------- the options
def test_defaults_and_valid_values():
    options = load_config(_data()).options
    assert options["branch_priority"] is None
    assert options["partition"] == "none"
    assert options["partition_parts"] == 4
    assert options["vehicle_groups"] is None
    assert options["partition_place"] is None
    options = load_config(_data(branch_priority={"depot": 3}, partition="vehicles", partition_parts=2,
                                vehicle_groups=[[0, 1], [3]], partition_place=12)).options
    assert options["branch_priority"] == {"depot": 3}
    assert options["vehicle_groups"] == [[0, 1], [3]]
    assert options["partition_place"] == 12


@pytest.mark.parametrize("changes", [
    {"branch_priority": {"cuts": 1}},                  # a key that is not a family
    {"branch_priority": {"depot": 1.5}},               # not an integer
    {"branch_priority": [1, 2]},                       # not a mapping
    {"partition": "weeks"},
    {"partition_parts": 0},
    {"partition_parts": 2.5},
    {"vehicle_groups": [[0, 1], [1, 2]]},                # a vehicle in two lists
    {"vehicle_groups": [[0, 0]]},                        # a vehicle twice in one list
    {"vehicle_groups": [[0, 9]]},                        # not a valid vehicle index
    {"vehicle_groups": [0, 1]},                          # not a list of lists
    {"partition_place": -1},
    {"partition_place": "15"},
])
def test_bad_options_are_rejected(changes):
    with pytest.raises(ValueError):
        load_config(_data(**changes))


# ---------------------------------------------------------------- with the options absent
def test_nothing_is_set_without_the_options():
    ctx, report = _build(_data())
    assert report == {"branch_priority": 0, "partition": 0}
    ctx.model.update()
    for var in ctx.model.getVars():
        assert _bp(var) == 0
        assert _part(var) == -1
    assert not _place_set(ctx)


def _bp(var):
    """BranchPriority; Gurobi's default 0 when the attribute is not set (stand-in: no attribute)."""
    return getattr(var, "BranchPriority", 0)


def _part(var):
    """Partition; Gurobi's default -1 when the attribute is not set (stand-in: no attribute)."""
    return getattr(var, "Partition", -1)


def _place(ctx):
    ctx.model.update()
    return getattr(ctx.model.Params, "PartitionPlace", 15)


def _place_set(ctx):
    """True if PartitionPlace was set (stand-in: recorded; Gurobi: differs from the default 15)."""
    if getattr(_gp(), "STUB", False):
        return "PartitionPlace" in vars(ctx.model.Params)
    return ctx.model.Params.PartitionPlace != 15


# ---------------------------------------------------------------- BranchPriority
def test_branch_priority_per_family():
    ctx, _ = _build(_data(branch_priority=_PRIORITY))
    assert len(ctx.nb) > 0 and len(ctx.m_rep) > 0
    assert all(v.BranchPriority == 30 for v in ctx.r_rep.values())
    assert all(v.BranchPriority == 20 for v in ctx.m_rep.values())
    for (i, j, k), v in ctx.x.items():
        assert v.BranchPriority == (10 if j == 0 else 5)
    assert all(v.BranchPriority == 1 for v in ctx.nb.values())
    for v in _continuous(ctx):
        assert _bp(v) == 0
    assert not _place_set(ctx)


def test_a_missing_family_key_is_zero():
    ctx, _ = _build(_data(branch_priority={"replacement": 7}))
    assert all(v.BranchPriority == 7 for v in ctx.r_rep.values())
    assert all(v.BranchPriority == 0 for v in ctx.m_rep.values())
    assert all(v.BranchPriority == 0 for v in ctx.x.values())
    assert all(v.BranchPriority == 0 for v in ctx.nb.values())


def test_branch_priority_sets_no_partition():
    ctx, _ = _build(_data(branch_priority=_PRIORITY))
    assert all(_part(v) == -1 for v in ctx.x.values())


# ---------------------------------------------------------------- Partition
def test_partition_of_vehicles_with_groups():
    ctx, _ = _build(_data(partition="vehicles", vehicle_groups=[[2, 3], [0]]))
    expected = {0: 2, 1: -1, 2: 1, 3: 1}               # the vehicle 1 is in no list
    for (i, j, k), v in ctx.x.items():
        assert v.Partition == expected[i]
    for (i, l, k), v in ctx.m_rep.items():
        assert v.Partition == expected[i]
    for (i, l, k), v in ctx.r_rep.items():
        assert v.Partition == expected[i]
    for (i, l, k), v in ctx.nb.items():
        assert v.Partition == expected[i]
    assert all(v.Partition == 0 for v in _continuous(ctx))
    assert all(_bp(v) == 0 for v in ctx.x.values())


def test_partition_of_vehicles_without_groups():
    ctx, _ = _build(_data(partition="vehicles", partition_parts=2))
    expected = {0: 1, 1: 1, 2: 2, 3: 2}                # blocks of consecutive vehicles
    for (i, j, k), v in ctx.x.items():
        assert v.Partition == expected[i]
    ctx, _ = _build(_data(partition="vehicles", partition_parts=3))
    assert sorted({v.Partition for v in ctx.x.values()}) == [1, 2, 3]
    assert [ctx.x[i, 0, 0].Partition for i in range(_F)] == [1, 1, 2, 3]   # i * 3 // 4 + 1


def test_partition_of_days_with_cycles():
    ctx, _ = _build(_data(partition="days", partition_parts=2))
    block = {k: k * 2 // _T + 1 for k in range(_T)}    # days 0, 1, 2 -> 1; days 3, 4 -> 2
    assert [block[k] for k in range(_T)] == [1, 1, 1, 2, 2]
    for (i, j, k), v in ctx.x.items():
        assert v.Partition == block[k]
    for (i, l, k), v in ctx.m_rep.items():
        assert v.Partition == block[k]
    virtual = [(key, v) for key, v in ctx.r_rep.items() if key[2] >= _T]
    assert virtual                                       # the cell (1, 0) has 2 cycles
    for (i, l, k), v in ctx.r_rep.items():
        assert v.Partition == block[ctx.vday(k)]
    for (i, l, k), v in ctx.nb.items():
        assert v.Partition == block[ctx.vday(k)]
    # the virtual day 5 repeats the real day 2, the virtual day 7 the real day 4
    assert ctx.r_rep[1, 0, 5].Partition == 1 and ctx.r_rep[1, 0, 7].Partition == 2
    assert all(v.Partition == 0 for v in _continuous(ctx))


def test_partition_place_is_set():
    ctx, _ = _build(_data(partition="days", partition_place=12))
    assert _place(ctx) == 12
    ctx, _ = _build(_data(partition_place=3))
    assert _place(ctx) == 3
    assert all(_part(v) == -1 for v in ctx.x.values())


# ---------------------------------------------------------------- the optimum
def test_the_optimum_does_not_change():
    _solves()
    from fleet_management.degradation_model import base
    plain = base.solve_mixed(load_config(_data()))["objective"]
    controls = dict(branch_priority=_PRIORITY, partition="vehicles", partition_parts=2,
                    partition_place=12)
    assert base.solve_mixed(load_config(_data(**controls)))["objective"] == pytest.approx(plain)
    controls = dict(branch_priority={"depot": 9}, partition="days", partition_parts=2)
    assert base.solve_mixed(load_config(_data(**controls)))["objective"] == pytest.approx(plain)
