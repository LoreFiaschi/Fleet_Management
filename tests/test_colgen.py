"""Column generation and price-and-branch: case_study/scripts/instance/colgen.py.

Tests on tiny synthetic instances (the helper _data of test_dw_core.py). (a) exact pricing: LB_best = z_RMP at
convergence and z_LP <= z_RMP <= z_IP; (b) smoothing on and off give the same z_RMP; (c) one unit per class and one unit
per vehicle give the same z_RMP; (d) price-and-branch from the optimal schedule returns z_IP and its verified compact cost
equals its master cost; (e) fixings; (f) the columns of a start reproduce its cost; (g) the options of the script;
(h) the helpers and the report; (i) the values of the master; (j) gurobipy threads run concurrently. The tests that build
a model need ``gurobipy``; the options and the helpers do not.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import colgen                                                                    # noqa: E402
import dw_core                                                                   # noqa: E402
from test_dw_core import CASES, M2, _build, _data, _gp                           # noqa: E402,F401

TOL = 1e-6


def _setup(data, per_vehicle=False, **changes):
    """Model, split, units and engine with exact pricing and no smoothing (the options of `changes` replace them)."""
    cfg, ctx, split = _build(data)
    classes = dw_core.vehicle_classes(split, cfg.symmetry_classes)
    units = colgen.make_units(split, classes, per_vehicle=per_vehicle)
    values = dict(tol=1e-9, smoothing=0.0, pricing_gap=0.0, pricing_time_limit=60.0, pool=3, verbose=False,
                  master_ip_gap=0.0)
    values.update(changes)
    cg = colgen.ColumnGeneration(split, units, colgen.Options(**values))
    return cfg, ctx, split, units, cg


def _compact(ctx, split):
    """z_LP, the duals lambda* of the coverage rows, z_IP and the optimal schedule as a start array (nan: unset)."""
    import gap_split
    relaxed = gap_split.solve_lp(ctx.model, 60, 1)
    z_lp = float(relaxed.ObjVal)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    ctx.model.Params.MIPGap = 0.0
    ctx.model.Params.TimeLimit = 120.0
    ctx.model.optimize()
    assert ctx.model.Status == 2
    starts = np.array(ctx.model.getAttr("X", ctx.model.getVars()), dtype=float)
    starts[split.vtype == "C"] = np.nan
    return z_lp, lmbda, float(ctx.model.ObjVal), starts


def _run(cg, limit=120.0):
    out = cg.run(limit)
    assert out["reason"] in ("converged", "no column"), out
    return out


# ---------------------------------------------------------------------------
# (a) exact pricing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["one_mission", "two_missions", "two_components", "cycles2"])
def test_exact_pricing_bound_equals_master_and_brackets_the_relaxations(case):
    cfg, ctx, split, units, cg = _setup(CASES[case])
    z_lp, _, z_ip, _ = _compact(ctx, split)
    out = _run(cg)
    assert out["reason"] == "converged"
    assert cg.best_lb == pytest.approx(cg.z_rmp, rel=TOL, abs=TOL)
    assert out["artificial"] <= 1e-6
    tol = TOL * max(abs(z_ip), 1.0)
    assert z_lp <= cg.z_rmp + tol and cg.z_rmp <= z_ip + tol, (z_lp, cg.z_rmp, z_ip)
    assert cg.best_lb <= z_ip + tol
    assert all(r["lb"] <= z_ip + tol for r in cg.history)
    cg.dispose()
    ctx.model.dispose()


@pytest.mark.parametrize("case", ["one_mission", "two_missions"])
def test_one_unit_per_vehicle_gives_a_valid_bound_with_the_cost_scale(case):
    """With one unit per vehicle the duals at the end of the artificial phase can be of size M_art: the threshold of the
    reduced cost must not scale with pi (rc_scale "cost"), or the run stops above z_IP with LB_best = z_RMP."""
    cfg, ctx, split, units, cg = _setup(CASES[case], per_vehicle=True, rc_scale="cost")
    z_lp, _, z_ip, _ = _compact(ctx, split)
    out = _run(cg)
    tol = TOL * max(abs(z_ip), 1.0)
    assert cg.z_rmp <= z_ip + tol and cg.best_lb <= z_ip + tol and cg.best_lb == pytest.approx(cg.z_rmp, rel=TOL, abs=TOL)
    assert all(r["lb"] <= z_ip + tol for r in cg.history)
    cg.dispose()
    ctx.model.dispose()


@pytest.mark.parametrize("case,per_vehicle,delta", [("two_missions", False, 0.5), ("two_missions", True, 0.01),
                                                    ("one_mission", True, 0.01), ("two_components", False, 1e3)])
def test_box_stabilization_reaches_the_same_master_value_and_keeps_the_duals_in_the_box(case, per_vehicle, delta):
    cfg, ctx, split, units, cg0 = _setup(CASES[case], per_vehicle=per_vehicle, rc_scale="cost")
    _run(cg0)
    z0 = cg0.z_rmp
    cg0.dispose()
    ctx.model.dispose()
    cfg, ctx, split, units, cg = _setup(CASES[case], per_vehicle=per_vehicle, rc_scale="cost", box_delta=delta)
    out = _run(cg)
    assert out["artificial"] <= 1e-6 and cg.z_rmp == pytest.approx(z0, rel=TOL, abs=TOL)
    assert cg.best_lb == pytest.approx(cg.z_rmp, rel=TOL, abs=TOL)
    assert cg.stats["box_violation"] <= 1e-6                                      # the duals of every master solve
    assert cg.stats["serious"] >= 1 and all(r["delta"] is not None for r in cg.history)
    if delta < 0.1:                                                               # a box that binds is enlarged
        assert cg.stats["box_enlargements"] >= 1 and cg.delta > delta
    assert "box" in colgen.ColumnGeneration._line(cg.history[-1])
    cg.dispose()
    ctx.model.dispose()


@pytest.mark.parametrize("per_vehicle", [False, True])
def test_the_start_check_ignores_the_box(per_vehicle):
    """With a box the artificials are cheap; the check of the start columns uses M_art, reproduces the start cost, and
    the box is back afterwards."""
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"], per_vehicle=per_vehicle, rc_scale="cost", box_delta=0.3)
    z_lp, _, z_ip, starts = _compact(ctx, split)
    colgen.add_start_columns(cg, starts)
    start_cost = sum(col.cost * col.start_count for unit in units for col in unit.columns) + split.obj_const
    assert start_cost == pytest.approx(z_ip, rel=TOL, abs=TOL)
    first = colgen.solve_start_master(cg)
    assert first["art"] <= 1e-9 and first["z"] <= z_ip + TOL * max(abs(z_ip), 1.0) and cg.delta == 0.3
    _run(cg)
    assert cg.z_rmp <= z_ip + TOL * max(abs(z_ip), 1.0) and cg.stats["box_violation"] <= 1e-6
    cg.dispose()
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (b), (c) smoothing, units
# ---------------------------------------------------------------------------
def test_smoothing_on_and_off_converge_to_the_same_master_value():
    values = []
    for alpha in (0.0, 0.5, 0.9):
        cfg, ctx, split, units, cg = _setup(CASES["two_missions"], smoothing=alpha)
        _, lmbda, _, _ = _compact(ctx, split)
        if alpha > 0:
            cg.set_center(lmbda)
        _run(cg)
        values.append(cg.z_rmp)
        assert cg.best_lb == pytest.approx(cg.z_rmp, rel=TOL, abs=TOL)
        cg.dispose()
        ctx.model.dispose()
    assert values[1] == pytest.approx(values[0], rel=TOL, abs=TOL) and values[2] == pytest.approx(values[0], rel=TOL, abs=TOL)


def test_one_unit_per_class_and_one_per_vehicle_give_the_same_master_value():
    values = []
    for per_vehicle in (False, True):
        cfg, ctx, split, units, cg = _setup(_data(F=3), per_vehicle=per_vehicle)
        assert len(units) == (3 if per_vehicle else 1)
        _run(cg)
        values.append(cg.z_rmp)
        cg.dispose()
        ctx.model.dispose()
    assert values[0] == pytest.approx(values[1], rel=TOL, abs=TOL)


def test_two_classes_and_workers():
    """A changed initial state gives two units; two workers (two environments) give the same value as one."""
    values = []
    for workers, threads in ((1, 1), (2, 2)):
        cfg, ctx, split, units, cg = _setup(_data(F=3, mu_0=[[0.4], [0.1], [0.1]]), workers=workers, threads=threads)
        assert [u.vehicles for u in units] == [[0], [1, 2]]
        _run(cg)
        values.append(cg.z_rmp)
        cg.dispose()
        ctx.model.dispose()
    assert values[0] == pytest.approx(values[1], rel=TOL, abs=TOL)


# ---------------------------------------------------------------------------
# (d) price-and-branch, (f) the start columns
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["one_mission", "two_missions", "two_components"])
def test_price_and_branch_from_the_optimal_schedule(case):
    cfg, ctx, split, units, cg = _setup(CASES[case])
    z_lp, _, z_ip, starts = _compact(ctx, split)
    colgen.add_start_columns(cg, starts)
    start_cost = sum(col.cost * col.start_count for unit in units for col in unit.columns) + split.obj_const
    assert start_cost == pytest.approx(z_ip, rel=TOL, abs=TOL)                      # (f)
    first = cg.solve_master()
    assert first["art"] <= 1e-9 and first["z"] <= z_ip + TOL * max(abs(z_ip), 1.0)
    _run(cg)
    ip = cg.solve_master_ip(60.0)
    assert ip["cost"] == pytest.approx(z_ip, rel=TOL, abs=TOL)
    full = colgen.assemble_full_vector(split, ip["assignment"])
    verified = colgen.verify_schedule(ctx.model, split, full, 60.0, 1)
    assert verified == pytest.approx(ip["cost"], rel=TOL, abs=TOL)
    assert cg.best_lb <= ip["cost"] + TOL * max(abs(z_ip), 1.0)
    assert sorted(ip["assignment"]) == list(range(cfg.F))
    for u, unit in enumerate(units):
        assert int(ip["theta"][u].sum()) == unit.n
    cg.dispose()
    ctx.model.dispose()


def test_the_schedule_file_has_the_integer_variables(tmp_path):
    cfg, ctx, split, units, cg = _setup(CASES["one_mission"])
    _, _, z_ip, starts = _compact(ctx, split)
    colgen.add_start_columns(cg, starts)
    ip = cg.solve_master_ip(60.0)
    full = colgen.assemble_full_vector(split, ip["assignment"])
    path = tmp_path / "schedule.npz"
    colgen.write_schedule(path, split, full)
    with np.load(path) as f:
        assert "x_index" in f.files and "x_value" in f.files and "x_key" in f.files and "full_values" in f.files
        idx, val, key = f["x_index"], f["x_value"], f["x_key"]
        assert all(split.names[v] == f"x[{a},{b},{k}]" for v, (a, b, k) in zip(idx, key))
        assert np.array_equal(val, np.round(full[idx]))
        assert not any(split.vtype[v] == "C" for name in f.files if name.endswith("_index") for v in f[name])
    cg.dispose()
    ctx.model.dispose()


def test_start_columns_with_vehicles_of_different_schedules_in_one_class():
    """Three identical vehicles that follow different schedules give columns with start counts that add up to n."""
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"])
    _, _, z_ip, starts = _compact(ctx, split)
    colgen.add_start_columns(cg, starts)
    assert sum(col.start_count for unit in units for col in unit.columns) == cfg.F
    cg.dispose()
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (e) fixings
# ---------------------------------------------------------------------------
def test_fixings_remove_columns_restrict_the_pricing_and_do_not_lower_the_value():
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"], per_vehicle=True)
    _run(cg)
    z0 = cg.z_rmp
    unit = units[0]
    problem = cg._problem(unit)
    pos = problem.link_local[(1, 0)]
    violating = [col.vector.copy() for col in unit.columns if col.vector[pos] > 0.5]
    cg.set_fixings(unit, {pos: 0})
    assert all(col.vector[pos] < 0.5 for col in unit.columns)
    assert cg.add_columns(unit, violating) == [] if violating else True
    problem.set_prices({key: 0.2 + 0.1 * (key[0] + key[1] % 3) for key in split.link_rows})   # the pricing respects it
    res = problem.solve_mip(60.0, 0.0, pool=5)
    assert res["solutions"] and all(vec[pos] < 0.5 for vec in res["solutions"])
    out = cg.run(120.0)
    assert out["reason"] in ("converged", "no column", "infeasible")
    assert cg.infeasible or cg.z_rmp >= z0 - TOL * max(abs(z0), 1.0)
    assert all(col.vector[pos] < 0.5 for col in unit.columns)
    cg.master_values()
    cg.set_fixings(unit, {pos: 1})                                                 # deletes every column: the cache is stale
    assert unit.columns == []
    with pytest.raises(RuntimeError):
        cg.master_values()
    cg.set_fixings(unit, {})
    assert unit.fixings == {}
    cg.dispose()
    ctx.model.dispose()


def test_a_fixed_unit_with_no_feasible_schedule_is_infeasible():
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"], per_vehicle=True)
    _run(cg)
    unit = units[0]
    problem = cg._problem(unit)
    cg.set_fixings(unit, {problem.link_local[(1, 0)]: 1, problem.link_local[(2, 0)]: 1})   # two missions in one day
    assert unit.columns == []
    out = cg.run(60.0)
    assert out["reason"] == "infeasible" and cg.infeasible and cg.best_lb == float("inf")
    cg.reset_bounds()
    assert cg.best_lb == -float("inf") and not cg.infeasible
    cg.dispose()
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (i) the values of the master
# ---------------------------------------------------------------------------
def test_master_values_and_aggregated_vector():
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"])
    out = _run(cg)
    values = cg.master_values()
    assert values["artificial"] <= 1e-6 and values["z"] == pytest.approx(cg.z_rmp)
    for u, unit in enumerate(units):
        theta = values["theta"][u]
        assert len(theta) == len(unit.columns) and theta.sum() == pytest.approx(unit.n, abs=1e-7)
        agg = cg.aggregated(unit)
        assert agg.shape == (len(split.blocks[unit.vehicles[0]].var_idx),)
        assert (agg >= -1e-9).all()
    assert cg.stats["iterations"] >= 1 and cg.stats["columns_added"] >= len(units)
    assert len(cg.history) == cg.stats["rounds"] and cg.history[-1]["lb"] == pytest.approx(cg.best_lb)
    cg.dispose()
    ctx.model.dispose()


def test_lb_target_prunes_the_run():
    cfg, ctx, split, units, cg = _setup(CASES["two_missions"])
    out = cg.run(60.0, lb_target=-1e30)
    assert out["reason"] == "pruned"
    cg.dispose()
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (g) the options of the script (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_options_parse():
    args = colgen.build_parser().parse_args(
        ["x.yaml", "--start", "r.h5", "--time-limit", "30", "--pricing-time-limit", "5", "--pricing-gap", "0.01",
         "--pool", "7", "--smoothing", "0.8", "--center-from-lp", "--workers", "4", "--threads", "8",
         "--master-ip-time-limit", "0", "--best-cost", "1e6", "--out", "r.md", "--schedule-out", "s.npz",
         "--relaxation-rows", "--v3-form", "drop", "--gurobi-param", "A=1", "--per-vehicle", "--tol", "1e-3",
         "--box", "250"])
    assert args.box == 250.0 and colgen.build_parser().parse_args(["x.yaml"]).box is None
    assert args.start == "r.h5" and args.time_limit == 30.0 and args.pricing_time_limit == 5.0
    assert args.pricing_gap == 0.01 and args.pool == 7 and args.smoothing == 0.8 and args.center_from_lp
    assert args.workers == 4 and args.threads == 8 and args.master_ip_time_limit == 0.0 and args.best_cost == 1e6
    assert args.out == "r.md" and args.schedule_out == "s.npz" and args.relaxation_rows and args.per_vehicle
    assert args.v3_form == "drop" and args.gurobi_param == ["A=1"] and args.tol == 1e-3
    defaults = colgen.build_parser().parse_args(["x.yaml"])
    assert defaults.smoothing == 0.5 and defaults.tol == 1e-4 and defaults.pricing_gap == 1e-4 and defaults.start is None
    assert not defaults.center_from_lp and not defaults.symmetry_breaking and defaults.workers is None
    assert colgen.Options().rc_scale == "pi" and colgen.Options().share_pricing is False


def test_the_script_lists_the_options_and_refuses_symmetry_breaking():
    script = str(SCRIPTS / "colgen.py")
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=120).stdout
    for option in ("--start", "--time-limit", "--pricing-time-limit", "--pricing-gap", "--pool", "--smoothing", "--box",
                   "--center-from-lp", "--workers", "--threads", "--master-ip-time-limit", "--best-cost", "--out",
                   "--schedule-out"):
        assert option in out
    done = subprocess.run([sys.executable, script, "x.yaml", "--symmetry-breaking"], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode != 0 and "symmetry" in done.stderr


# ---------------------------------------------------------------------------
# (h) the helpers and the report (no Gurobi)
# ---------------------------------------------------------------------------
def test_mispricing_alpha_and_reduced_cost():
    assert colgen.mispricing_alpha(0.5, 1) == 0.5 and colgen.mispricing_alpha(0.5, 2) == 0.0
    assert colgen.mispricing_alpha(0.8, 1) == pytest.approx(0.8) and colgen.mispricing_alpha(0.8, 3) == pytest.approx(0.4)
    assert colgen.mispricing_alpha(0.8, 6) == 0.0 and colgen.mispricing_alpha(0.0, 1) == 0.0
    lmbda = {(1, 0): 2.0, (1, 1): 3.0}
    assert colgen.reduced_cost(10.0, {(1, 0), (1, 1)}, lmbda, 1.5) == pytest.approx(3.5)
    assert colgen.reduced_cost(10.0, set(), lmbda, 0.0) == 10.0


def test_units_and_fixings_are_plain_objects():
    unit = colgen.Unit([2, 3, 5], {4: 1})
    assert unit.vehicles == [2, 3, 5] and unit.n == 3 and unit.fixings == {4: 1} and unit.columns == []
    split = type("S", (), {"F": 3})()
    assert [u.vehicles for u in colgen.make_units(split, [[0, 1], [2]])] == [[0, 1], [2]]
    assert [u.vehicles for u in colgen.make_units(split, [[0, 1], [2]], per_vehicle=True)] == [[0], [1], [2]]
    assert [u.cls for u in colgen.make_units(split, [[0, 1], [2]], per_vehicle=True)] == [0, 0, 1]     # share_pricing
    assert [u.cls for u in colgen.make_units(split, [[0, 1], [2]])] == [0, 1] and colgen.Unit([0]).cls is None


def test_the_report_has_the_table_the_totals_and_the_gaps():
    args = colgen.build_parser().parse_args(["x.yaml"])
    options = colgen.Options()
    units = [colgen.Unit([0, 1]), colgen.Unit([2])]
    history = [{"it": 1, "try": 1, "t": 2.0, "z": 110.0, "lag": 90.0, "lb": 90.0, "gap": 0.18, "alpha": 0.0, "added": 3,
                "art": 0.0, "master_time": 0.1, "pricing_wall": 1.0, "pricing_sum": 1.5, "pricing_max": 0.9,
                "optimal": 2, "units": 2}]
    stats = {"iterations": 1, "rounds": 1, "columns_added": 3, "master_time": 0.1, "pricing_wall": 1.0,
             "pricing_sum": 1.5, "master_ip_time": 0.5}
    result = {"z_rmp": 110.0, "best_lb": 90.0, "reason": "time limit", "best_cost": 120.0, "start_cost": 115.0,
              "ip": {"cost": 112.0, "bound": 111.0, "status": 2, "time": 0.5}, "polished": 112.0, "verified": 112.0}
    text = "\n".join(colgen.report_lines(args, options, units, history, stats, result))
    assert "| 1.1 | 2.0 | 110 | 90 | 90 |" in text and "[0,1]; [2]" in text
    assert "master IP: cost 112" in text and "verified cost" in text and "final gap" in text
    assert "(best cost - LB_best) / best cost: 25.0000%" in text and "pricing time 1.0 s (wall), 1.5 s (sum" in text


# ---------------------------------------------------------------------------
# (j) gurobipy runs threads concurrently
# ---------------------------------------------------------------------------
def test_gurobipy_models_in_separate_environments_run_concurrently():
    gp = _gp()
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(1)
    A = rng.integers(1, 100, (5, 45))

    def make():
        env = colgen._new_env()
        md = gp.Model(env=env)
        md.Params.OutputFlag, md.Params.Threads, md.Params.TimeLimit = 0, 1, 1.0
        x = md.addVars(45, vtype=gp.GRB.BINARY)
        for r in range(5):
            md.addConstr(gp.quicksum(int(A[r, t]) * x[t] for t in range(45)) == int(A[r].sum() // 2))
        md.setObjective(gp.quicksum(x[t] for t in range(45)), gp.GRB.MINIMIZE)
        return env, md

    def solve(pair):
        pair[1].optimize()
        return pair[1].Runtime

    pairs = [make() for _ in range(4)]
    t = time.perf_counter()
    seq = sum(solve(p) for p in pairs)
    seq_wall = time.perf_counter() - t
    pairs = [make() for _ in range(4)]
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        par = sum(pool.map(solve, pairs))
    par_wall = time.perf_counter() - t
    print(f"sequential: wall {seq_wall:.2f} s, runtimes {seq:.2f} s; threads: wall {par_wall:.2f} s, runtimes {par:.2f} s")
    if seq_wall < 3.0:
        pytest.skip("the test models solved too fast to measure concurrency")
    assert par_wall < 0.7 * seq_wall
