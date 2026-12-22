"""Branch-and-price: case_study/scripts/instance/branch_price.py.

Tests on tiny synthetic instances (the helper _data of test_dw_core.py). (a) from no start, from a poor schedule and from
the optimal schedule, branch-and-price proves the optimum: its incumbent equals z_IP of the compact MIP, its gap is at most
1e-4, its schedule verifies, and every node bound is at most z_IP; (b) a root master that is fractional gives at least two
nodes; (c) with the optimal schedule as start, a root whose bound closes the gap is not branched; (d) the column pool puts
back, after a backtrack, the columns that the fixings of a sibling deleted; (e) the branching order (no Gurobi); (f) the
options of the script (no Gurobi); (g) the report. The tests that build a model need ``gurobipy``.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import branch_price                                                                  # noqa: E402
import colgen                                                                        # noqa: E402
import dw_core                                                                       # noqa: E402
from test_colgen import _compact                                                     # noqa: E402
from test_dw_core import CASES, _build, _data, _gp                                   # noqa: E402,F401

TOL = 1e-6
BP_CASES = dict(CASES, identical=_data(F=3))
ALL = ["one_mission", "two_missions", "two_components", "cycles2", "identical"]


def _make(data, **changes):
    """Model, split, units (one per vehicle), engine with exact pricing, and the search (tight tolerances)."""
    cfg, ctx, split = _build(data)
    classes = dw_core.vehicle_classes(split, cfg.symmetry_classes)
    units = colgen.make_units(split, classes, per_vehicle=True)
    values = dict(tol=1e-9, smoothing=0.0, pricing_gap=0.0, pricing_time_limit=60.0, pool=3, verbose=False,
                  master_ip_gap=0.0, share_pricing=True, rc_scale="cost", box_delta=None)
    values.update({k: v for k, v in changes.items() if k in values})
    cg = colgen.ColumnGeneration(split, units, colgen.Options(**values))
    opts = dict(time_limit=150.0, node_time_limit=60.0, gap=1e-9, prune_tol=1e-9, heuristic_every=3,
                heuristic_time_limit=30.0, verify_time_limit=60.0, threads=1, progress_every=0.0, verbose=False)
    opts.update({k: v for k, v in changes.items() if k in opts})
    bp = branch_price.BranchAndPrice(ctx.model, split, units, cg, branch_price.BPOptions(**opts))
    return cfg, ctx, split, units, cg, bp


def _poor_start(ctx, split):
    """The first feasible schedule that Gurobi finds in the compact model (nan where unset)."""
    gp = _gp()
    ctx.model.Params.SolutionLimit = 1
    ctx.model.Params.TimeLimit = 60.0
    ctx.model.optimize()
    assert ctx.model.SolCount >= 1
    starts = np.array(ctx.model.getAttr("X", ctx.model.getVars()), dtype=float)
    ctx.model.Params.SolutionLimit = gp.GRB.MAXINT
    starts[split.vtype == "C"] = np.nan
    return starts


def _finish(cg, ctx):
    cg.dispose()
    ctx.model.dispose()


def _check_run(res, bp, ctx, split, z_ip):
    """The invariants of every run: the optimum, the gap, the verified schedule, the valid bounds."""
    tol = TOL * max(abs(z_ip), 1.0)
    assert res["reason"] in ("gap", "no open node"), res
    assert res["incumbent"] == pytest.approx(z_ip, rel=TOL, abs=TOL), res
    assert res["gap"] <= 1e-4 and res["bound"] <= z_ip + tol
    verified = colgen.verify_schedule(ctx.model, split, bp.incumbent_vector, 60.0, 1)
    assert verified == pytest.approx(z_ip, rel=TOL, abs=TOL)
    for row in bp.rows:
        assert row["bound"] <= z_ip + tol, row                                         # a valid bound of a node
        if row["outcome"] == "branched":
            assert row["bound"] < row["inc"], row


# ---------------------------------------------------------------------------
# (a) the optimum
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ALL)
@pytest.mark.parametrize("start", ["none", "poor"])
def test_branch_and_price_proves_the_optimum(case, start):
    cfg, ctx, split, units, cg, bp = _make(BP_CASES[case])
    starts = _poor_start(ctx, split) if start == "poor" else None
    z_lp, _, z_ip, _ = _compact(ctx, split)
    if starts is not None:
        bp.set_start(starts)
        assert bp.incumbent_cost >= z_ip - TOL * max(abs(z_ip), 1.0)
    res = bp.run()
    print(f"{case}/{start}: nodes {res['nodes']}, z_LP {z_lp:.8g}, root bound {bp.rows[0]['bound']:.8g}, "
          f"z_IP {z_ip:.8g}, outcomes {[r['outcome'] for r in bp.rows]}")
    _check_run(res, bp, ctx, split, z_ip)
    _finish(cg, ctx)


# ---------------------------------------------------------------------------
# (b) a fractional root, (c) pruning by bound
# ---------------------------------------------------------------------------
def test_a_fractional_root_master_gives_at_least_two_nodes():
    most = 0
    for case in ALL:
        cfg, ctx, split, units, cg, bp = _make(BP_CASES[case])
        z_lp, _, z_ip, _ = _compact(ctx, split)
        res = bp.run()
        _check_run(res, bp, ctx, split, z_ip)
        root = bp.rows[0]
        if root["outcome"] == "branched":
            assert res["nodes"] >= 2 and root["branch"] is not None
        most = max(most, res["nodes"])
        _finish(cg, ctx)
    assert most >= 2


@pytest.mark.parametrize("case", ALL)
def test_pruning_by_bound_with_the_optimal_schedule_as_start(case):
    cfg, ctx, split, units, cg, bp = _make(BP_CASES[case])
    z_lp, _, z_ip, starts = _compact(ctx, split)
    bp.set_start(starts)
    assert bp.incumbent_cost == pytest.approx(z_ip, rel=TOL, abs=TOL)
    res = bp.run()
    _check_run(res, bp, ctx, split, z_ip)
    root = bp.rows[0]
    print(f"{case}: nodes {res['nodes']}, root bound {root['bound']:.10g}, z_IP {z_ip:.10g}, root {root['outcome']}")
    if root["bound"] >= z_ip - 1e-9 * abs(z_ip):
        assert res["nodes"] == 1 and root["outcome"] == "pruned"               # the root bound closes the gap
    else:
        assert root["outcome"] == "branched" and res["nodes"] >= 2
    _finish(cg, ctx)


def test_the_root_is_pruned_when_its_bound_closes_the_gap():
    """At least one tiny instance has a root bound equal to z_IP: then the optimal start prunes the root."""
    closed = []
    for case in ALL:
        cfg, ctx, split, units, cg, bp = _make(BP_CASES[case])
        z_lp, _, z_ip, starts = _compact(ctx, split)
        bp.set_start(starts)
        res = bp.run()
        if bp.rows[0]["bound"] >= z_ip - 1e-9 * abs(z_ip):
            closed.append(case)
            assert res["nodes"] == 1 and all(r["outcome"] != "branched" for r in bp.rows)
        _finish(cg, ctx)
    assert closed, "no tiny instance has a root bound that closes the gap"


# ---------------------------------------------------------------------------
# (d) the column pool
# ---------------------------------------------------------------------------
def test_the_column_pool_restores_the_columns_deleted_by_a_sibling():
    cfg, ctx, split, units, cg, bp = _make(CASES["two_missions"])
    unit = units[0]
    problem = cg._problem(unit)
    pos = problem.link_local[(1, 0)]
    pool = bp._pool_of(unit)

    def solve(fixings):
        node = branch_price.Node(1, 0, fixings)
        bp.activate(node)
        cg.reset_bounds()
        out = cg.run(60.0)
        assert out["reason"] in ("converged", "no column")
        bp.harvest()

    solve({})
    for value in (0.0, 1.0):                                   # two siblings: each deletes the columns of the other
        bp.activate(branch_price.Node(2, 1, {0: {pos: value}}))
        assert all(abs(col.vector[pos] - value) < 0.5 for col in unit.columns)
        in_pool = sum(1 for vec in pool.vectors if abs(vec[pos] - value) < 0.5)
        assert len(unit.columns) == in_pool                    # every column of the pool that satisfies the fixing is back
        cg.reset_bounds()
        cg.run(60.0)
        bp.harvest()
    assert any(vec[pos] > 0.5 for vec in pool.vectors) and any(vec[pos] < 0.5 for vec in pool.vectors)
    bp.activate(branch_price.Node(3, 0, {}))                   # back to the root: nothing is lost
    assert set(unit.by_key) == set(pool.keys) and len(unit.columns) == len(pool.keys)
    assert any(col.vector[pos] > 0.5 for col in unit.columns) and any(col.vector[pos] < 0.5 for col in unit.columns)
    other = units[1]                                           # a vehicle of the same class receives the pool too
    assert other.cls == unit.cls and set(other.by_key) == set(pool.keys)
    _finish(cg, ctx)


def test_one_pricing_per_class_and_equal_fixings():
    """With share_pricing the three identical vehicles are priced once (one model built) and give the same master value
    as without sharing."""
    values, built = [], []
    for share in (False, True):
        cfg, ctx, split, units, cg, bp = _make(_data(F=3), share_pricing=share)
        out = cg.run(60.0)
        assert out["reason"] in ("converged", "no column")
        values.append(cg.z_rmp)
        built.append(sum(1 for p in cg.problems.values() if p._models))
        _finish(cg, ctx)
    assert built == [3, 1]
    assert values[0] == pytest.approx(values[1], rel=TOL, abs=TOL)


# ---------------------------------------------------------------------------
# (e) the branching order (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_branching_order_follows_the_families():
    mission = (0, 10, "x[0,2,3]", 0.5)                       # the most fractional, but a mission
    repair = (1, 11, "m[1,0,4]", 0.3)
    replace = (2, 12, "r[2,0,5]", 0.45)
    depot = (3, 13, "x[3,0,6]", 0.1)
    other = (0, 14, "n[0,0,1]", 0.5)
    assert branch_price.choose_branching([mission, repair, replace, depot, other]) == depot
    assert branch_price.choose_branching([mission, repair, replace, other]) == replace
    assert branch_price.choose_branching([mission, repair, other]) == repair
    assert branch_price.choose_branching([mission, other]) == mission
    assert branch_price.choose_branching([other]) == other
    # within a family: the value closest to 1/2, then the earliest day, then the lowest vehicle
    a, b = (4, 20, "x[4,0,7]", 0.2), (5, 21, "x[5,0,2]", 0.8)
    c, d = (6, 22, "x[6,0,9]", 0.5), (2, 23, "x[2,0,9]", 0.5)
    e, f = (1, 24, "x[1,0,3]", 0.5), (3, 25, "x[3,0,3]", 0.5)
    assert branch_price.choose_branching([a, b]) == b        # same distance 0.3 from 1/2: the earlier day
    assert branch_price.choose_branching([a, b, c, d]) == d  # 0.5 is closest; tie on day 9: the lower vehicle
    assert branch_price.choose_branching([a, b, c, d, e, f]) == e   # tie: the earliest day 3, then the lower vehicle
    assert branch_price.branching_key(0, 5, "zeta[1,2]", 0.5)[0] == 4


# ---------------------------------------------------------------------------
# (f) the options of the script (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_options_parse():
    args = branch_price.build_parser().parse_args(
        ["x.yaml", "--start", "r.h5", "--time-limit", "30", "--node-time-limit", "7", "--pricing-time-limit", "5",
         "--pricing-gap", "0.01", "--pool", "7", "--smoothing", "0.8", "--center-from-lp", "--workers", "4",
         "--threads", "8", "--no-share-pricing", "--heuristic-every", "5", "--heuristic-time-limit", "9", "--gap", "0.01",
         "--best-cost", "1e6", "--out", "r.md", "--schedule-out", "s.npz", "--relaxation-rows", "--v3-form", "drop",
         "--gurobi-param", "A=1", "--tol", "1e-3", "--prune-tol", "1e-5", "--root-time-limit", "99", "--box", "50"])
    assert args.box == 50.0 and branch_price.build_parser().parse_args(["x.yaml"]).box is None
    assert args.start == "r.h5" and args.time_limit == 30.0 and args.node_time_limit == 7.0 and args.root_time_limit == 99.0
    assert args.pricing_time_limit == 5.0 and args.pricing_gap == 0.01 and args.pool == 7 and args.smoothing == 0.8
    assert args.center_from_lp and args.workers == 4 and args.threads == 8 and args.share_pricing is False
    assert args.heuristic_every == 5 and args.heuristic_time_limit == 9.0 and args.gap == 0.01 and args.best_cost == 1e6
    assert args.out == "r.md" and args.schedule_out == "s.npz" and args.relaxation_rows and args.v3_form == "drop"
    assert args.gurobi_param == ["A=1"] and args.tol == 1e-3 and args.prune_tol == 1e-5
    defaults = branch_price.build_parser().parse_args(["x.yaml"])
    assert defaults.share_pricing is True and defaults.heuristic_every == 20 and defaults.heuristic_time_limit == 120.0
    assert defaults.gap == 1e-4 and defaults.smoothing == 0.5 and defaults.start is None and not defaults.symmetry_breaking
    assert branch_price.BPOptions().heuristic_every == 20 and colgen.Options().share_pricing is False


def test_the_script_lists_the_options_and_refuses_symmetry_breaking():
    script = str(SCRIPTS / "branch_price.py")
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=120).stdout
    for option in ("--start", "--time-limit", "--node-time-limit", "--pricing-time-limit", "--pricing-gap", "--pool",
                   "--smoothing", "--center-from-lp", "--box", "--workers", "--threads", "--share-pricing", "--heuristic-every",
                   "--heuristic-time-limit", "--gap", "--best-cost", "--out", "--schedule-out"):
        assert option in out
    done = subprocess.run([sys.executable, script, "x.yaml", "--symmetry-breaking"], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode != 0 and "symmetry" in done.stderr


# ---------------------------------------------------------------------------
# (g) the report (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_report_has_the_nodes_the_totals_and_the_result():
    args = branch_price.build_parser().parse_args(["x.yaml", "--best-cost", "120"])
    options = branch_price.BPOptions()
    cg = type("CG", (), {"options": colgen.Options(share_pricing=True), "delta": None, "stats": {}})()
    bp = type("BP", (), {})()
    bp.cg, bp.units, bp.pools = cg, [colgen.Unit([0]), colgen.Unit([1])], {}
    row = {"node": 1, "depth": 0, "via": "root", "outcome": "branched", "branch": "x[0,0,1] = 0.500", "bound": 90.0,
           "z": 100.0, "iters": 4, "cols": 12, "readded": 0, "t": 2.0, "master": 0.5, "wall": 1.0, "sum": 3.0, "ip": 0.2,
           "verify": 0.1, "other": 0.2, "inc": 110.0, "open": 2}
    bp.rows, bp.incumbent_log = [row], [{"t": 1.0, "cost": 110.0, "source": "start", "node": 0}]
    bp.totals = lambda: {k: row[k] for k in ("t", "master", "wall", "sum", "ip", "verify", "other", "iters", "cols",
                                             "readded")}
    result = {"reason": "time limit", "incumbent": 110.0, "bound": 95.0, "gap": 15 / 110, "nodes": 1, "time": 2.5}
    text = "\n".join(branch_price.report_lines(args, options, bp, result))
    assert "| 1 | 0 | root | branched | x[0,0,1] = 0.500 | 90 | 100 |" in text and "## Totals and time split" in text
    assert "final incumbent (verified in the compact model): 110" in text and "global bound: 95" in text
    assert "master IP heuristic 0.2" in text and "(best cost - bound) / best cost" in text


# ---------------------------------------------------------------------------
# the search with the box stabilization
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["two_missions", "identical"])
def test_branch_and_price_with_the_box_proves_the_optimum(case):
    cfg, ctx, split, units, cg, bp = _make(BP_CASES[case], box_delta=0.05)
    z_lp, _, z_ip, _ = _compact(ctx, split)
    res = bp.run()
    _check_run(res, bp, ctx, split, z_ip)
    assert cg.stats["box_violation"] <= 1e-6
    _finish(cg, ctx)
