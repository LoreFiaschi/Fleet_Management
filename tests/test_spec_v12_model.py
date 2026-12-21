"""Model builder, result dictionary and warm start of the cycles (version 1.2 of the specification).

Every expected outcome comes from spec/spec.tex: "Cycles of a Cell" (the variables, rows and cost
of Eq. cy_cost), "Decision Variables", "Result Dictionary" (the keys ``cycles`` and ``*_cycles``),
"Warm Starts" (the row of ``x^r``) and "Damage Penalty".

The tests that build a Gurobi model skip without gurobipy; the tests marked "without Gurobi" run
a subprocess with an empty stand-in for ``gurobipy`` (the arithmetic of the day axis and the
arrays of the result need no solver). Only the last test solves a model.

Layout of the fleet used below: F = 2 vehicles, M = 1 mission, L = 2 components, H = [1, 2], so
T = 3 and day index 1 is the first operating day. Cell (0, 0) has C = 3 and cell (1, 1) has
C = 2; the other two cells have C = 1. The virtual days of cell (0, 0) are 0 .. 6: the day
indices 1, 2 are cycle 1, 3, 4 are cycle 2 and 5, 6 are cycle 3.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fleet_management
from fleet_management import solver
from fleet_management.config import load_config

F, L = 2, 2
H1, H2 = 1, 2
CYCLES = [[3, 1], [1, 2]]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _gauss(**changes):
    data = {"F": F, "M": 1, "L": L, "H": [H1, H2], "model": "gaussian", "tau": 1.0,
            "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "v_0": 0.0, "mu": 0.05, "v": 0.0001,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.5, "reliability_impl": "tangent",
            "repair_model": "ard1",
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60, "cycles": CYCLES}
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return data


def _gurobi():
    """``gurobipy`` and ``base``; skipped without gurobipy."""
    gp = pytest.importorskip("gurobipy")
    from fleet_management.degradation_model import base
    return gp, base


def _real_gurobi():
    """``gp`` and ``base`` where a model can be solved: skipped without a licensed Gurobi."""
    gp, base = _gurobi()
    if getattr(gp, "STUB", False):
        pytest.skip("a stand-in gurobipy cannot solve")
    try:
        gp.Model("probe").dispose()
    except (RuntimeError, gp.GurobiError):
        pytest.skip("gurobipy cannot create a model")
    return gp, base


def _build(data):
    _, base = _gurobi()
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    return cfg, ctx


def _row(ctx, name):
    """(coefficients by variable name, right-hand side, sense) of the linear row ``name``."""
    constr = ctx.model.getConstrByName(name)
    assert constr is not None, f"row {name} is not built"
    expr = ctx.model.getRow(constr)
    coefficients = {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}
    return coefficients, constr.RHS, constr.Sense


def _no_row(ctx, name):
    assert ctx.model.getConstrByName(name) is None, f"row {name} must not exist"


def _all_rows(ctx):
    """{name: (coefficients, rhs, sense)} of every linear row."""
    return {c.ConstrName: _row(ctx, c.ConstrName) for c in ctx.model.getConstrs()}


def _name(constraint):
    """Name of a row, a quadratic row or a general constraint."""
    for attribute in ("ConstrName", "QCName", "GenConstrName"):
        if hasattr(constraint, attribute):
            return getattr(constraint, attribute)
    raise AttributeError("no name")


def _objective(ctx):
    expr = ctx.model.getObjective()
    return {expr.getVar(t).VarName: expr.getCoeff(t) for t in range(expr.size())}


def _run_without_gurobi(code):
    """Run ``code`` in a subprocess where ``gurobipy`` is an empty stand-in."""
    src = Path(fleet_management.__file__).resolve().parents[1]
    prelude = "\n".join([
        "import sys, types",
        "stub = types.ModuleType('gurobipy')",
        "stub.GRB = types.SimpleNamespace()",
        "sys.modules['gurobipy'] = stub",
        "import numpy as np",
        "from types import SimpleNamespace as NS",
        "from fleet_management.degradation_model import base",
    ])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-c", prelude + "\n" + code], check=True, env=env)


# ---------------------------------------------------------------------------
# Without Gurobi: the virtual day axis
# ---------------------------------------------------------------------------
def test_the_unrolling_map_of_the_day_axis():
    """Virtual day H1 + (c-1) H2 + h is day H1 + h of cycle c; ``x``, ``x^m`` read the real day."""
    _run_without_gurobi("""
ctx = base.FleetModel.__new__(base.FleetModel)
ctx.F, ctx.L, ctx.H1, ctx.H2, ctx.T = 2, 2, 1, 2, 3
ctx.cycles = np.array([[3, 1], [1, 2]])
assert [ctx.C(0, 0), ctx.C(0, 1), ctx.C(1, 1)] == [3, 1, 2]
assert [ctx.Tv(0, 0), ctx.Tv(0, 1), ctx.Tv(1, 1)] == [7, 3, 5]
assert [ctx.vday(k) for k in range(7)] == [0, 1, 2, 1, 2, 1, 2]
# cycle c (0-based) of the real day k; the transitory day has one copy
assert [ctx.cday(c, 1) for c in range(3)] == [1, 3, 5]
assert [ctx.cday(c, 2) for c in range(3)] == [2, 4, 6]
assert [ctx.cday(c, 0) for c in range(3)] == [0, 0, 0]
# a context without the field has C = 1 everywhere
ctx.cycles = None
assert ctx.C(0, 0) == 1 and ctx.Tv(1, 1) == 3
# xm reads the real day, xr the virtual day, the off-mission value the real day
ctx.cycles = np.array([[3, 1], [1, 2]])
ctx.m_rep = {(0, 0, 1): 'm001', (0, 0, 2): 'm002'}
ctx.r_rep = {(0, 0, 3): 'r003', (0, 0, 6): 'r006'}
assert ctx.xm(0, 0, 3) == 'm001' and ctx.xm(0, 0, 6) == 'm002' and ctx.xm(0, 0, 0) == 0.0
assert ctx.xr(0, 0, 3) == 'r003' and ctx.xr(0, 0, 4) == 0.0
ctx.off = {'mu': np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)}
assert ctx.off_increment('mu', 0, 0, 5) == ctx.off_increment('mu', 0, 0, 1) == 1.0
""")


def test_the_arrays_of_the_cycles_and_the_cost_of_eq_cy_cost():
    """Layout of ``*_cycles``: NaN beyond C and where the plain key is NaN; Eq. cy_cost is the mean."""
    _run_without_gurobi("""
F, L, H1, H2 = 1, 2, 1, 2
var = lambda value: NS(X=value)
ctx = NS(F=F, L=L, H1=H1, H2=H2)
cycles = np.array([[3, 1]])
# mu: cell 0 has 7 virtual days (0..6), cell 1 has 3; v only at cell 1; no replacement variable
ctx.mu_var = {(0, 0, k): var(10.0 + k) for k in range(7)}
ctx.mu_var.update({(0, 1, k): var(20.0 + k) for k in range(3)})
ctx.state_vars = {'v': {(0, 1, k): var(30.0 + k) for k in range(3)}, 'R': {}, 'K': {}}
ctx.anchor_vars = {'mu': {(0, 0, k): var(40.0 + k) for k in range(7)}, 'v': {}, 'R': {}, 'K': {}}
ctx.z_var = {(0, 0, k): var(1.0) for k in range(1, 7)}
ctx.r_rep = {(0, 0, k): var(1.0 if k == 4 else 0.0) for k in range(7)}
x = np.zeros((1, 2, 3)); x[0, 0, 1:] = 1.0
m = np.zeros((1, 2, 3)); m[0, 0, 2] = 1.0
out = base.cycle_arrays(ctx, cycles, x, m)
assert out['mu_cycles'].shape == (1, 2, 3, 2)
np.testing.assert_array_equal(out['mu_cycles'][0, 0], [[11, 12], [13, 14], [15, 16]])
np.testing.assert_array_equal(out['mu_cycles'][0, 1, 0], [21, 22])
assert np.isnan(out['mu_cycles'][0, 1, 1:]).all()                    # c > C_il
assert np.isnan(out['v_cycles'][0, 0]).all()                         # the plain key is NaN
np.testing.assert_array_equal(out['v_cycles'][0, 1, 0], [31, 32])
assert np.isnan(out['v_cycles'][0, 1, 1:]).all()
np.testing.assert_array_equal(out['g_mu_cycles'][0, 0, 2], [45, 46])
assert np.isnan(out['g_mu_cycles'][0, 1]).all()
assert np.isnan(out['R_cycles']).all() and np.isnan(out['K_cycles']).all()
# r_cycles: 0 or 1 where x^r is built, 0 at the cell without it, NaN beyond C
np.testing.assert_array_equal(out['r_cycles'][0, 0], [[0, 0], [0, 1], [0, 0]])
np.testing.assert_array_equal(out['r_cycles'][0, 1, 0], [0, 0])
assert np.isnan(out['r_cycles'][0, 1, 1:]).all()
# idle_cycles = x_0 - m - r^c
assert out['idle_cycles'][0, 0, 0, 0] == 1.0 and out['idle_cycles'][0, 0, 1, 0] == 1.0
assert out['idle_cycles'][0, 0, 0, 1] == 0.0 and out['idle_cycles'][0, 0, 1, 1] == -1.0
assert np.isnan(out['idle_cycles'][0, 1, 1:]).all()
# z_cycles: NaN where z is not built
assert np.isnan(out['z_cycles'][0, 1]).all() and out['z_cycles'][0, 0, 2, 1] == 1.0
assert not np.isnan(out['z_cycles'][0, 0]).any()
# Eq. cy_cost: the cost of an operating day is the mean over the cycles
r = np.zeros((1, 2, 3)); z = np.full((1, 2, 3), np.nan); z[0, 0, 1:] = 1.0
r_cost = base.mean_over_cycles(r, out['r_cycles'], cycles, H1)
assert abs(r_cost[0, 0, 2] - 1.0 / 3.0) < 1e-12 and r_cost[0, 0, 1] == 0.0
assert r_cost[0, 1, 2] == 0.0
z_cost = base.mean_over_cycles(z, out['z_cycles'], cycles, H1)
assert np.isnan(z_cost[0, 1]).all() and abs(z_cost[0, 0, 2] - 1.0) < 1e-12
""")


def test_the_peak_damage_reads_the_copy_of_each_cell_per_cycle():
    """u: per vehicle and operating day, one value per c <= C_i, copy ((c-1) mod C_il) + 1 of each cell."""
    _run_without_gurobi("""
H1 = 1
mu = np.array([[[0.0, 0.1, 0.2], [0.0, 0.3, 0.4]]])               # (1, 2, 3): cell 0 has C = 3
cycles = np.array([[3, 1]])
mu_cycles = np.full((1, 2, 3, 2), np.nan)
mu_cycles[0, 0] = [[0.1, 0.2], [0.5, 0.6], [0.7, 0.9]]              # cycle 1 equals mu
mu_cycles[0, 1, 0] = [0.3, 0.4]
assert abs(base.peak_damage(mu, 'inf_norm') - 0.6) < 1e-12
# the cycle 3, day 2 value 0.9 with the C = 1 cell 0.4 gives 1.3
assert abs(base.peak_damage(mu, 'inf_norm', mu_cycles, cycles, H1) - 1.3) < 1e-12
assert abs(base.peak_damage(mu, 'quadratic', mu_cycles, cycles, H1) - (0.81 + 0.16)) < 1e-12
# no cycles: the old value
assert base.peak_damage(mu, 'inf_norm', None, None, H1) == base.peak_damage(mu, 'inf_norm')
""")


def test_the_warm_start_of_the_cycles_reads_r_cycles():
    """x^{r,c} of an operating day reads r_cycles at cycle c; a missing cycle is not started."""
    _run_without_gurobi("""
UNDEF = 1e101
var = lambda: NS(Start=UNDEF, VarHintVal=UNDEF)
ctx = NS(F=1, M=1, L=1, H1=1, H2=2, T=3)
ctx.cycles = np.array([[3]])
ctx.C = lambda i, l: 3
ctx.Tv = lambda i, l: 7
ctx.vday = lambda k: k if k < 3 else 1 + (k - 1) % 2
ctx.x = {(0, j, k): var() for j in range(2) for k in range(3)}
ctx.m_rep = {(0, 0, k): var() for k in range(3)}
ctx.r_rep = {(0, 0, k): var() for k in range(7)}
ctx.nb = {(0, 0, k): var() for k in range(7)}
x = np.zeros((1, 2, 3)); x[0, 1, 1] = 1; x[0, 0, 2] = 1
m = np.zeros((1, 1, 3)); r = np.zeros((1, 1, 3)); r[0, 0, 2] = 1
rc = np.full((1, 1, 2, 2), np.nan)                                  # the source has two cycles
rc[0, 0] = [[0, 1], [0, 0]]
src = {'x': x, 'm': m, 'r': r, 'r_cycles': rc, 'H1': 1, 'H2': 2}
report = base.apply_binary_warm_start(ctx, src, 'start')
assert report['applied']
start = lambda k: ctx.r_rep[0, 0, k].Start
assert [start(k) for k in (0, 1, 2)] == [0.0, 0.0, 1.0]            # cycle 1 reads r
assert [start(k) for k in (3, 4)] == [0.0, 0.0]                      # cycle 2 reads r_cycles[0, 0, 1]
assert start(3) == 0.0 and start(4) == 0.0
assert start(5) == UNDEF and start(6) == UNDEF                       # the source has no cycle 3
assert ctx.nb[0, 0, 4].Start == 1.0 and ctx.nb[0, 0, 5].Start == UNDEF
# a source without r_cycles starts only what it starts now
src.pop('r_cycles')
for k in range(7):
    ctx.r_rep[0, 0, k].Start = UNDEF
base.apply_binary_warm_start(ctx, src, 'start')
assert [ctx.r_rep[0, 0, k].Start for k in (3, 4, 5, 6)] == [UNDEF] * 4
assert [ctx.r_rep[0, 0, k].Start for k in (0, 1, 2)] == [0.0, 0.0, 1.0]
""")


def test_the_warm_start_value_of_a_later_cycle():
    """The value 1 of r_cycles at cycle 3, source day 2 starts the variable of virtual day 6."""
    _run_without_gurobi("""
UNDEF = 1e101
var = lambda: NS(Start=UNDEF, VarHintVal=UNDEF)
ctx = NS(F=1, M=1, L=1, H1=1, H2=2, T=3)
ctx.C = lambda i, l: 3
ctx.Tv = lambda i, l: 7
ctx.vday = lambda k: k if k < 3 else 1 + (k - 1) % 2
ctx.x = {(0, j, k): var() for j in range(2) for k in range(3)}
ctx.m_rep = {(0, 0, k): var() for k in range(3)}
ctx.r_rep = {(0, 0, k): var() for k in range(7)}
ctx.nb = {}
x = np.zeros((1, 2, 3)); x[0, 1, 1] = 1; x[0, 0, 2] = 1
rc = np.full((1, 1, 3, 2), np.nan)
rc[0, 0] = [[0, 0], [0, 0], [0, 1]]
src = {'x': x, 'H1': 1, 'H2': 2, 'r': np.zeros((1, 1, 3)), 'r_cycles': rc}
base.apply_binary_warm_start(ctx, src, 'both')
assert ctx.r_rep[0, 0, 6].Start == 1.0 and ctx.r_rep[0, 0, 6].VarHintVal == 1.0
assert ctx.r_rep[0, 0, 5].Start == 0.0
try:
    base.apply_binary_warm_start(ctx, dict(src, r_cycles=np.zeros((1, 1, 3, 5))), 'start')
    raise SystemExit('ValueError expected')
except ValueError:
    pass
""")


# ---------------------------------------------------------------------------
# Without Gurobi: the result files
# ---------------------------------------------------------------------------
def _result_with_cycles():
    mu_cycles = np.full((F, L, 3, H2), np.nan)
    mu_cycles[0, 0] = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    mu_cycles[0, 1, 0] = [0.7, 0.8]
    mu_cycles[1, 0, 0] = [0.9, 1.0]
    mu_cycles[1, 1, :2] = [[0.11, 0.12], [0.13, 0.14]]
    result = {key: None for key in solver.RESULT_KEYS}
    result.update({"cycles": np.array(CYCLES, dtype=np.int64), "status": "optimal",
                   "F": F, "L": L, "H1": H1, "H2": H2})
    for key in solver._CYCLE_KEYS:
        result[key] = mu_cycles.copy()
    return result


@pytest.mark.parametrize("suffix", [".yaml", ".json", ".h5"])
def test_the_four_dimensional_arrays_round_trip_in_every_format(tmp_path, suffix):
    """YAML, JSON and HDF5 write and read the keys of the cycles; NaN returns as NaN."""
    result = _result_with_cycles()
    path = tmp_path / f"result{suffix}"
    solver._save_results(result, path)
    back = solver.read_result(path)
    assert back["cycles"].dtype == np.int64
    np.testing.assert_array_equal(back["cycles"], CYCLES)
    for key in solver._CYCLE_KEYS:
        assert back[key].shape == (F, L, 3, H2), key
        np.testing.assert_array_equal(back[key], result[key])


def test_the_result_keys_hold_the_cycles_after_u():
    keys = list(solver.RESULT_KEYS)
    assert keys.index("cycles") == keys.index("u") + 1
    assert keys[keys.index("cycles") + 1:keys.index("step_costs")] == list(solver._CYCLE_KEYS)
    assert set(solver._CYCLE_KEYS) | {"cycles"} <= set(solver._HDF5_DATASET_KEYS)


# ---------------------------------------------------------------------------
# With Gurobi (the model is built, not solved)
# ---------------------------------------------------------------------------
def test_a_cell_with_three_cycles_has_three_copies_and_shares_the_repair():
    cfg, ctx = _build(_gauss(reliability_impl="exact"))
    assert ctx.Tv(0, 0) == 7 and ctx.Tv(0, 1) == 3 and ctx.Tv(1, 1) == 5
    for q in ("mu", "v"):
        for (i, l), tv in {(0, 0): 7, (0, 1): 3, (1, 0): 3, (1, 1): 5}.items():
            assert {k for (a, b, k) in ctx.state_vars[q] if (a, b) == (i, l)} == set(range(tv))
            assert {k for (a, b, k) in ctx.anchor_vars[q] if (a, b) == (i, l)} == set(range(tv))
    for (i, l), tv in {(0, 0): 7, (0, 1): 3, (1, 0): 3, (1, 1): 5}.items():
        assert {k for (a, b, k) in ctx.r_rep if (a, b) == (i, l)} == set(range(tv))
        assert {k for (a, b, k) in ctx.z_var if (a, b) == (i, l)} == set(range(tv))
        assert {k for (a, b, k) in ctx.m_rep if (a, b) == (i, l)} == set(range(cfg.T))
    # the start variables and the shared binaries have no copy
    assert len(ctx.start_vars["mu"]) == 4 and len(ctx.x) == F * 2 * cfg.T
    # the repair x^m is shared: the cycle-2 rows of the cell read the real day of x^m and of x
    row, rhs, sense = _row(ctx, "mu_carry_0_0_3")
    assert "m[0,0,1]" in row and "x[0,1,1]" in row and "r[0,0,3]" in row
    assert not any(name.startswith("m[0,0,3") for name in row)
    row, _, _ = _row(ctx, "mu_repair_0_0_6")
    assert "m[0,0,2]" in row


def test_the_chaining_of_the_cycles_and_the_loop_row_on_the_last_cycle():
    _, ctx = _build(_gauss())
    # the first operating day reads y; the first day of cycle c reads the last day of cycle c - 1
    for k, previous in ((1, "ymu_0_0"), (3, "mu[0,0,2]"), (5, "mu[0,0,4]")):
        row, _, sense = _row(ctx, f"mu_carry_0_0_{k}")
        assert row[previous] == -1.0 and row[f"mu[0,0,{k}]"] == 1.0 and sense == ">"
    row, _, _ = _row(ctx, "mu_carry_0_0_2")
    assert row["mu[0,0,1]"] == -1.0                                  # inside a cycle
    # the anchors chain in the same way (ard1)
    row, _, _ = _row(ctx, "gmu_keep_lb_0_0_3")
    assert row["gmu[0,0,2]"] == -1.0 and row["gmu[0,0,3]"] == 1.0
    row, _, _ = _row(ctx, "gmu_keep_lb_0_0_1")
    assert row["ygmu_0_0"] == -1.0
    # the start row is unchanged; the loop row compares the last virtual day with y
    row, rhs, sense = _row(ctx, "start_mu_0_0")
    assert row == {"ymu_0_0": 1.0, "mu[0,0,0]": -1.0} and sense == ">" and rhs == 0.0
    row, rhs, sense = _row(ctx, "loop_mu_0_0")
    assert row == {"mu[0,0,6]": 1.0, "ymu_0_0": -1.0} and sense == "<" and rhs == 0.0
    row, _, _ = _row(ctx, "loop_g" + "mu_0_0")
    assert row == {"gmu[0,0,6]": 1.0, "ygmu_0_0": -1.0}
    row, _, _ = _row(ctx, "loop_mu_1_1")                              # C = 2: day 4 is the last
    assert row == {"mu[1,1,4]": 1.0, "ymu_1_1": -1.0}
    row, _, _ = _row(ctx, "loop_mu_0_1")                              # C = 1: as before
    assert row == {"mu[0,1,2]": 1.0, "ymu_0_1": -1.0}


def test_the_repair_cost_rows_and_the_depot_row_hold_in_every_cycle():
    _, ctx = _build(_gauss())
    row, _, _ = _row(ctx, "z_0_0_3")                                  # first day of cycle 2
    assert row["z[0,0,3]"] == 1.0 and row["mu[0,0,2]"] == -0.5 and row["m[0,0,1]"] == -0.5
    assert row["gmu[0,0,2]"] == 0.5
    row, _, _ = _row(ctx, "z_0_0_1")                                  # first day of cycle 1 reads y
    assert row["ymu_0_0"] == -0.5 and row["ygmu_0_0"] == 0.5
    for k in range(7):
        row, rhs, sense = _row(ctx, f"depot_0_0_{k}")
        real = 0 if k == 0 else 1 + (k - 1) % 2
        assert row[f"x[0,0,{real}]"] == -1.0 and sense == "<" and rhs == 0.0
        assert row[f"m[0,0,{real}]"] == 1.0 and row[f"r[0,0,{k}]"] == 1.0
    # a reliability row on every virtual day
    for k in range(7):
        assert ctx.model.getConstrByName(f"rel_side_0_0_{k}") is not None
    _no_row(ctx, "rel_side_0_0_7")


def test_the_objective_has_the_coefficient_c_rep_over_c():
    """Eq. cy_cost: C_rep / C and C_R / C per cycle on an operating day; the transitory day pays C_rep."""
    cfg, ctx = _build(_gauss())
    objective = _objective(ctx)
    for k in range(1, 7):                                            # cell (0, 0), C = 3
        assert objective[f"r[0,0,{k}]"] == pytest.approx(3.0 / 3)
        assert objective[f"z[0,0,{k}]"] == pytest.approx(2.0 / 3)
    assert objective["r[0,0,0]"] == 3.0 and objective["z[0,0,0]"] == 2.0
    for k in range(1, 5):                                            # cell (1, 1), C = 2
        assert objective[f"r[1,1,{k}]"] == pytest.approx(3.0 / 2)
    for k in range(1, 3):                                            # C = 1: unchanged
        assert objective[f"r[0,1,{k}]"] == 3.0 and objective[f"z[0,1,{k}]"] == 2.0
    # the depot term is paid once per real day
    assert objective["x[0,0,1]"] == 1.0 and objective["x[1,0,2]"] == 1.0
    assert objective["u"] == 0.5


def test_the_damage_penalty_has_one_row_per_cycle_of_the_vehicle():
    """Vehicle i has C_i = max_l C_il rows per operating day; the transitory days have one."""
    _, ctx = _build(_gauss(penalty_type="inf_norm"))
    names = {c.ConstrName for c in ctx.model.getConstrs() if c.ConstrName.startswith("u_")}
    assert names == {"u_0_0", "u_0_1", "u_0_1_c1", "u_0_1_c2", "u_0_2", "u_0_2_c1", "u_0_2_c2",
                     "u_1_0", "u_1_1", "u_1_1_c1", "u_1_2", "u_1_2_c1"}
    # vehicle 0: cell (0, 0) has C = 3, cell (0, 1) has C = 1 (copy 1 on every row)
    for name, expected in (("u_0_1", {"mu[0,0,1]", "mu[0,1,1]"}),
                           ("u_0_1_c1", {"mu[0,0,3]", "mu[0,1,1]"}),
                           ("u_0_1_c2", {"mu[0,0,5]", "mu[0,1,1]"}),
                           ("u_0_2_c2", {"mu[0,0,6]", "mu[0,1,2]"}),
                           ("u_1_1_c1", {"mu[1,0,1]", "mu[1,1,3]"}),
                           ("u_1_2_c1", {"mu[1,0,2]", "mu[1,1,4]"})):
        row, _, sense = _row(ctx, name)
        assert set(row) == expected | {"u"} and sense == ">", name
    _no_row(ctx, "u_1_1_c2")
    _no_row(ctx, "u_0_0_c1")


def test_the_quadratic_damage_penalty_has_the_same_rows():
    _, ctx = _build(_gauss(penalty_type="quadratic", reliability_impl="exact"))
    names = {_name(c) for c in ctx.model.getQConstrs() if _name(c).startswith("u_")}
    assert "u_0_1_c2" in names and "u_1_1_c1" in names and "u_1_1_c2" not in names
    assert "u_0_0_c1" not in names


def _snapshot(ctx):
    model = ctx.model
    sizes = (model.NumVars, model.NumBinVars, model.NumConstrs, model.NumGenConstrs,
             model.NumQConstrs, model.NumNZs)
    return sizes, _all_rows(ctx), _objective(ctx)


@pytest.mark.parametrize("encoding", ["bigm", "indicator"])
def test_every_cell_with_one_cycle_builds_the_model_of_the_other_sections(encoding):
    """cycles = 1 everywhere (given or absent) is the same model: variables, rows, coefficients."""
    absent = _snapshot(_build(_gauss(cycles=None, encoding=encoding))[1])
    ones = _snapshot(_build(_gauss(cycles=1, encoding=encoding))[1])
    assert absent == ones
    cfg, ctx = _build(_gauss(cycles=1, encoding=encoding))
    assert all(ctx.Tv(i, l) == cfg.T for i in range(F) for l in range(L))
    assert all(k < cfg.T for (_, _, k) in ctx.r_rep)
    assert not any(c.ConstrName.endswith(("_c1", "_c2")) for c in ctx.model.getConstrs())


def test_the_indicator_form_has_a_selector_and_an_indicator_row_per_cycle():
    cfg, ctx = _build(_gauss(encoding="indicator", cycles=[[3, 1], [1, 1]]))
    assert {k for (i, l, k) in ctx.nb if (i, l) == (0, 0)} == set(range(7))
    row, rhs, _ = _row(ctx, "sel_0_0_4")
    assert row["n[0,0,4]"] == 1.0 and row["m[0,0,2]"] == 1.0 and row["r[0,0,4]"] == 1.0
    assert rhs == 1.0
    names = {_name(g) for g in ctx.model.getGenConstrs()}
    assert "mu_carry_0_0_5" in names and "gmu_keep_0_0_6" in names


@pytest.mark.parametrize("data", [
    {"model": "inverse_gaussian", "eta": 0.5, "mu": 0.05},
    {"model": "gamma", "gamma_beta": 20.0},
    {"model": "wiener", "sigma": 0.05},
    {"model": "rainflow", "bound_method": "markov"},
    {"model": "rainflow", "bound_method": "hoeffding", "support": 0.05},
])
def test_every_model_unrolls_its_operating_phase(data):
    """The five models: the loop row reads the last virtual day and the cycles are chained."""
    _, ctx = _build(_gauss(**data))
    row, _, _ = _row(ctx, "loop_mu_0_0")
    assert row == {"mu[0,0,6]": 1.0, "ymu_0_0": -1.0}
    row, _, _ = _row(ctx, "mu_carry_0_0_3")
    assert row["mu[0,0,2]"] == -1.0 and row["mu[0,0,3]"] == 1.0
    row, _, _ = _row(ctx, "mu_carry_0_0_1")
    assert row["ymu_0_0"] == -1.0


# ---------------------------------------------------------------------------
# With Gurobi: warm start on the built model
# ---------------------------------------------------------------------------
def test_the_warm_start_sets_the_binaries_of_the_cycles():
    _, base = _gurobi()
    _, ctx = _build(_gauss())
    x = np.zeros((F, 2, 3)); x[0, 1, 1] = 1.0; x[1, 1, 2] = 1.0; x[0, 0, 2] = 1.0; x[1, 0, 1] = 1.0
    r_cycles = np.full((F, L, 3, 2), np.nan)
    r_cycles[0, 0] = [[0, 0], [0, 0], [0, 1]]
    r_cycles[0, 1, 0] = [0, 0]
    r_cycles[1, 0, 0] = [0, 0]
    r_cycles[1, 1, :2] = 0.0
    source = {"x": x, "m": np.zeros((F, L, 3)), "r": np.zeros((F, L, 3)),
              "r_cycles": r_cycles, "H1": H1, "H2": H2}
    report = base.apply_binary_warm_start(ctx, source, "start")
    assert report["applied"]
    ctx.model.update()                                               # Gurobi reads a new Start only after the update
    # virtual day of cycle c (1-based), operating day h (1..H2): H1 + (c - 1) * H2 + h - 1, so cycle 3, day 2 is 6
    assert ctx.r_rep[0, 0, 6].Start == 1.0 and ctx.r_rep[0, 0, 5].Start == 0.0
    assert ctx.r_rep[1, 1, 4].Start == 0.0                           # cycle 2 of cell (1, 1)


# ---------------------------------------------------------------------------
# With a licensed Gurobi: a small solve
# ---------------------------------------------------------------------------
def _inverter_like(cycles):
    """One vehicle that serves, one vehicle that cannot (F > M), one mission on the first operating day only, no repair.

    Day index 0 is the transitory day, 1 the operating day with the mission, 2 the operating
    day without it. A service adds 0.3 to the mean (tau = 1, no variance), so a loop of three
    served needs one replacement and a loop of one service needs one in every repetition.
    """
    return {"F": 2, "M": 1, "L": 1, "H": [1, 2], "eligible": [[True], [False]], "model": "gaussian", "tau": 1.0,
            "epsilon": 0.1, "rho": 1.0, "mu_0": 0.0, "v_0": 0.0, "mu": 0.3, "v": 0.0,
            "vehicles_per_mission": [[1, 0]], "vehicles_per_mission_trans": [[0]],
            "allow_repair": False, "allow_replacement": True, "cycles": cycles,
            "reliability_impl": "exact", "C_M": 1.0, "C_R": 0.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60}


def test_an_inverter_like_cell_is_replaced_once_in_three_cycles(tmp_path):
    _real_gurobi()
    three = solver.solve_mapping(_inverter_like(3), tmp_path / "three.h5")
    one = solver.solve_mapping(_inverter_like(1))
    assert three["status"] == "optimal" and one["status"] == "optimal"
    # C = 1: a replacement in every repetition, J = C_M + C_rep
    assert one["objective"] == pytest.approx(4.0)
    # C = 3: one replacement in the three cycles; the depot day is paid in every repetition
    assert three["objective"] == pytest.approx(1.0 + 3.0 / 3)
    r_cycles = three["r_cycles"]
    assert r_cycles.shape == (2, 1, 3, 2)                            # vehicle 1 never serves: no replacement
    assert np.nansum(r_cycles) == 1.0
    assert r_cycles[0, 0, :, 0].sum() == 0.0                         # no replacement on the service day
    assert three["r"][0, 0, 1:].sum() == r_cycles[0, 0, 0].sum()     # `r` holds cycle 1
    assert three["J_op"] == pytest.approx(2.0) and three["J_initialization"] == pytest.approx(0.0)
    # the chaining and the loop
    mu = three["mu_cycles"][0, 0]
    for c in range(1, 3):
        if r_cycles[0, 0, c - 1, 1] == 0.0:
            assert mu[c, 0] >= mu[c - 1, 1] + 0.3 - 1e-6
    assert mu[2, 1] <= three["y_mu"][0, 0] + 1e-6
    assert (mu <= 1.0 + 1e-6).all()
    # the file round trip keeps the four-dimensional arrays
    back = solver.read_result(tmp_path / "three.h5")
    np.testing.assert_allclose(back["mu_cycles"], three["mu_cycles"], atol=1e-9)
    np.testing.assert_array_equal(back["cycles"], [[3], [3]])
    # a warm start from the result has the same objective
    again = solver.solve_mapping(_inverter_like(3), warm_start=three)
    assert again["objective"] == pytest.approx(three["objective"])
    assert again["warm_start"]["applied"]
