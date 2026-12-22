"""Split by vehicle and Lagrangian bound: case_study/scripts/instance/dw_core.py and lagrange_bound.py.

Tests on tiny synthetic instances. (a) the split covers every variable and every non-linking row once and finds the
coverage rows; (b) the identity z_LP = lambda*.d + ObjCon + sum_i v_i^LP at the duals of the LP, (c) z_LP <= L(lambda*)
<= z_IP; (d) the classes of identical vehicles; (e) the columns; (g) the vehicle problem with some components only (a relaxation,
the mapping of the variable families); (f) the options of the script. The tests that build a
model need ``gurobipy``; the splitting of a hand-made matrix and the options do not.
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fleet_management.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"
sys.path.insert(0, str(SCRIPTS))
import dw_core                                                                  # noqa: E402
import lagrange_bound                                                           # noqa: E402


# ---------------------------------------------------------------------------
# Tiny instances
# ---------------------------------------------------------------------------
def _data(F=3, M=1, L=1, H=(2, 4), mu=None, off=0.0, mu_0=0.1, new=0.05, rho=0.5, repair="ardinf", **changes):
    """Gamma cells with one rate 2 (the cap is 0.4149 at tau = 1, epsilon = 0.1); mission increments `mu` of the
    L components and M missions over the H2 operating days, shape (L, M, H2)."""
    H2 = H[1]
    mu = mu if mu is not None else [[[0.17, 0.12, 0.2, 0.15][:H2] + [0.15] * max(0, H2 - 4)] * M] * L
    data = {"F": F, "M": M, "L": L, "H": list(H), "model": "gamma", "repair_model": repair, "encoding": "bigm",
            "tau": 1.0, "epsilon": 0.1, "rho": rho, "mu_0": mu_0, "replacement_mu": new, "mu": mu,
            "mu_off": off, "gamma_beta": 2.0, "gamma_beta_off": 2.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0,
            "verbose": 0, "mip_gap": 0.0, "time_limit": 60.0}
    data.update(changes)
    return data


M2 = [[[0.1, 0.08, 0.12, 0.09], [0.07, 0.11, 0.06, 0.1]]]
CASES = {
    "one_mission": _data(F=2),
    "two_missions": _data(M=2, mu=M2, off=0.01),
    "relaxation_rows": _data(repair="ard1", off=0.02, new=0.08, relaxation_rows=True),
    "cycles2": _data(H=(2, 3), mu=[[[0.17, 0.12, 0.2]]], cycles=2, off=0.01),
    "two_components": _data(L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.1, 0.15, 0.1, 0.18]]],
                            allow_repair=[True, False], allow_replacement=[True, True], off=0.02, new=0.06),
}


def _gp():
    gp = pytest.importorskip("gurobipy")
    if getattr(gp, "STUB", False):
        pytest.skip("the recording stand-in of gurobipy cannot solve")
    return gp


def _build(data):
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(data)
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.Params.OutputFlag = 0
    ctx.model.update()
    return cfg, ctx, dw_core.split_by_vehicle(ctx.model, cfg.F)


def _close(a, b):
    return a == pytest.approx(b, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------------------
# The splitting of a hand-made model (no Gurobi)
# ---------------------------------------------------------------------------
def _hand(extra_row=None, copy_vehicle_1=True, zero_cell=None):
    """Two vehicles, one mission, two days. Variables x[i,0,k], x[i,1,k] (k = 0, 1), a variable y[i] that depends on
    x[i,0,0], and z[i], a variable in no row. Rows: assign_i_k, demand_1_k, def_y_i."""
    names = [f"x[{i},{j},{k}]" for i in range(2) for k in range(2) for j in range(2)]
    names += ["y[0]", "y[1]", "z[0]", "z[1]"]
    if zero_cell is not None:                      # a block without a variable x: states of a cell with zero increments
        names += [f"mu[{zero_cell},4,0]", f"mu[{zero_cell},4,1]"]
    col = {name: v for v, name in enumerate(names)}
    rows, row_names, sense, rhs = [], [], [], []

    def add(name, terms, s, b):
        rows.append({col[n]: c for n, c in terms.items()})
        row_names.append(name)
        sense.append(s)
        rhs.append(b)
    for i in range(2):
        for k in range(2):
            add(f"assign_{i}_{k}", {f"x[{i},0,{k}]": 1.0, f"x[{i},1,{k}]": 1.0}, "<", 1.0)
        add(f"def_y_{i}", {f"y[{i}]": 1.0, f"x[{i},0,0]": -1.0}, ">", 0.0)
    for k in range(2):
        add(f"demand_1_{k}", {f"x[0,1,{k}]": 1.0, f"x[1,1,{k}]": 1.0}, "=", 1.0)
    if zero_cell is not None:
        add(f"carry_{zero_cell}_4_1", {f"mu[{zero_cell},4,1]": 1.0, f"mu[{zero_cell},4,0]": -1.0}, "=", 0.0)
    if extra_row:
        add(*extra_row[:1], extra_row[1], extra_row[2], extra_row[3])
    A = sp.lil_matrix((len(rows), len(names)))
    for r, row in enumerate(rows):
        for v, c in row.items():
            A[r, v] = c
    n = len(names)
    cost = np.array([1.0 if name.startswith("y") else 0.5 for name in names])
    if not copy_vehicle_1:
        cost[col["y[1]"]] = 2.0
    return dict(A=A.tocsr(), c=cost, lb=np.zeros(n), ub=np.full(n, 1.0), vtype=np.array(["B"] * n, dtype="<U1"),
                names=names, sense=np.array(sense, dtype="<U1"), rhs=np.array(rhs), row_names=row_names,
                obj_const=3.0)


def test_hand_split_covers_variables_and_rows_once():
    data = _hand()
    split = dw_core.split_arrays(data, 2)
    n, m = len(data["names"]), len(data["row_names"])
    all_vars = np.concatenate([b.var_idx for b in split.blocks])
    all_rows = np.concatenate([b.row_idx for b in split.blocks] + [np.array(list(split.link_rows.values()))])
    assert sorted(all_vars) == list(range(n)) and sorted(all_rows) == list(range(m))
    assert set(split.link_rows) == {(1, 0), (1, 1)} and split.d == {(1, 0): 1.0, (1, 1): 1.0}
    assert not split.orphan_rows and split.obj_const == 3.0
    names0 = [data["names"][v] for v in split.blocks[0].var_idx]
    assert "y[0]" in names0 and "z[0]" in names0 and "z[1]" not in names0         # z[i]: no row, the name decides
    assert "z[1]" in [data["names"][v] for v in split.blocks[1].var_idx]            # the variable in no row
    assert {key: data["names"][v] for key, v in split.blocks[1].link.items()} == {(1, 0): "x[1,1,0]",
                                                                                   (1, 1): "x[1,1,1]"}


def test_hand_split_refuses_a_row_that_links_two_vehicles():
    bad = _hand(("order_0_1", {"x[0,0,0]": 1.0, "x[1,0,0]": -1.0}, ">", 0.0))
    with pytest.raises(ValueError, match="vehicles"):
        dw_core.split_arrays(bad, 2)


def test_hand_split_gives_a_block_without_x_to_the_vehicle_of_its_names():
    data = _hand(zero_cell=1)
    split = dw_core.split_arrays(data, 2)
    names1 = [data["names"][v] for v in split.blocks[1].var_idx]
    assert "mu[1,4,0]" in names1 and "mu[1,4,1]" in names1
    assert not any(n.startswith("mu") for n in [data["names"][v] for v in split.blocks[0].var_idx])
    n, m = len(data["names"]), len(data["row_names"])
    all_rows = np.concatenate([b.row_idx for b in split.blocks] + [np.array(list(split.link_rows.values()))])
    assert sorted(np.concatenate([b.var_idx for b in split.blocks])) == list(range(n)) and sorted(all_rows) == list(range(m))
    bad = _hand(zero_cell=1)
    bad["names"][bad["names"].index("mu[1,4,1]")] = "mu[0,4,1]"                   # names of two vehicles in one block
    with pytest.raises(ValueError, match="first integer"):
        dw_core.split_arrays(bad, 2)


def test_the_split_gives_a_cell_with_zero_increments_to_its_vehicle():
    cfg, ctx, split = _build(_data(L=2, mu=[[[0.17, 0.12, 0.2, 0.15]], [[0.0, 0.0, 0.0, 0.0]]], mu_0=[[0.1, 0.0]] * 3,
                                   allow_repair=[True, False], allow_replacement=[True, False], off=0.0))
    assert len(split.blocks) == cfg.F
    assert sorted(np.concatenate([b.var_idx for b in split.blocks])) == list(range(ctx.model.NumVars))
    ctx.model.dispose()


def test_hand_split_lists_a_row_without_variable():
    data = _hand(("empty_row", {}, "<", 1.0))
    split = dw_core.split_arrays(data, 2)
    assert split.orphan_rows == [len(data["row_names"]) - 1]


def test_hand_classes_equal_blocks_and_a_changed_cost_splits_the_class():
    assert dw_core.vehicle_classes(dw_core.split_arrays(_hand(), 2), [[0, 1]]) == [[0, 1]]
    assert dw_core.vehicle_classes(dw_core.split_arrays(_hand(copy_vehicle_1=False), 2), [[0, 1]]) == [[0], [1]]
    assert dw_core.vehicle_classes(dw_core.split_arrays(_hand(), 2), []) == [[0], [1]]


# ---------------------------------------------------------------------------
# (a) the split of built models
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(CASES))
def test_the_split_covers_every_variable_and_row_once(case):
    cfg, ctx, split = _build(CASES[case])
    model = ctx.model
    all_vars = np.concatenate([b.var_idx for b in split.blocks])
    all_rows = np.concatenate([b.row_idx for b in split.blocks] + [np.array(sorted(split.link_rows.values()))])
    assert sorted(all_vars) == list(range(model.NumVars))
    assert sorted(all_rows) == list(range(model.NumConstrs)) and not split.orphan_rows
    assert set(split.link_rows) == {(j, k) for j in range(1, cfg.M + 1) for k in range(ctx.T)}
    for i, block in enumerate(split.blocks):
        assert len(block.link) == cfg.M * ctx.T
        assert all(split.names[v] == f"x[{i},{j},{k}]" for (j, k), v in block.link.items())
        assert all(re.match(rf"^x\[{i},", split.names[v]) for v in block.var_idx if split.names[v].startswith("x["))
    ctx.model.dispose()


def test_the_split_refuses_general_constraints():
    _gp()
    from fleet_management.degradation_model import base
    cfg = load_config(_data(encoding="indicator", off=0.015, new=0.04))
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    with pytest.raises(ValueError, match="general constraints"):
        dw_core.split_by_vehicle(ctx.model, cfg.F)
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (b), (c) the identity and the bounds
# ---------------------------------------------------------------------------
def _lagrange(data):
    """z_LP, lambda*.d, ObjCon, the v_i^LP, the v_i (MIP, gap 0) and z_IP of a tiny instance."""
    import gap_split
    cfg, ctx, split = _build(data)
    relaxed = gap_split.solve_lp(ctx.model, 60, 1)
    z_lp = float(relaxed.ObjVal)
    lmbda = {key: float(relaxed.getConstrByName(split.row_names[r]).Pi) for key, r in split.link_rows.items()}
    relaxed.dispose()
    lam_d = sum(lmbda[key] * split.d[key] for key in lmbda)
    vlp, vmip = [], []
    for i in range(cfg.F):
        problem = dw_core.VehicleProblem(split, i)
        problem.set_prices(lmbda)
        vlp.append(problem.solve_lp(60))
        res = problem.solve_mip(60, 0.0)
        assert res["optimal"]
        vmip.append(res["ObjVal"])
        assert res["ObjBound"] == pytest.approx(res["ObjVal"], rel=1e-9, abs=1e-9)
        problem.dispose()
    ctx.model.Params.MIPGap = 0.0
    ctx.model.Params.TimeLimit = 120.0
    ctx.model.optimize()
    assert ctx.model.Status == 2
    z_ip = float(ctx.model.ObjVal)
    ctx.model.dispose()
    return z_lp, lam_d, split.obj_const, vlp, vmip, z_ip


@pytest.mark.parametrize("case", list(CASES))
def test_the_identity_and_the_bounds(case):
    z_lp, lam_d, obj_const, vlp, vmip, z_ip = _lagrange(CASES[case])
    assert _close(z_lp, lam_d + obj_const + sum(vlp)), (z_lp, lam_d, obj_const, sum(vlp))
    lagr = lam_d + obj_const + sum(vmip)
    tol = 1e-6 * max(abs(z_ip), 1.0)
    assert z_lp <= lagr + tol and lagr <= z_ip + tol, (z_lp, lagr, z_ip)
    assert all(a <= b + 1e-7 for a, b in zip(vlp, vmip))


# ---------------------------------------------------------------------------
# (d) the classes of identical vehicles
# ---------------------------------------------------------------------------
def test_identical_vehicles_form_one_class_with_equal_blocks():
    cfg, ctx, split = _build(_data(F=3))
    assert cfg.symmetry_classes == [[0, 1, 2]]
    assert dw_core.vehicle_classes(split, cfg.symmetry_classes) == [[0, 1, 2]]
    sizes = {len(b.var_idx) for b in split.blocks} | {len(b.row_idx) for b in split.blocks}
    assert len(sizes) == 2
    ctx.model.dispose()


def test_a_changed_initial_state_splits_the_class():
    cfg, ctx, split = _build(_data(F=3, mu_0=[[0.4], [0.1], [0.1]]))
    assert cfg.symmetry_classes == [[1, 2]]
    assert dw_core.vehicle_classes(split, cfg.symmetry_classes) == [[0], [1, 2]]
    assert dw_core.vehicle_classes(split, [[0, 1, 2]]) == [[0], [1, 2]]        # a wrong class is split
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (e) the columns
# ---------------------------------------------------------------------------
def test_a_column_gives_the_cost_and_the_coverage_of_the_schedule():
    cfg, ctx, split = _build(_data(M=2, mu=M2, off=0.01))
    i = 1
    problem = dw_core.VehicleProblem(split, i)
    lmbda = {key: 0.3 + 0.1 * key[0] - 0.02 * key[1] for key in split.link_rows}
    problem.set_prices(lmbda)
    res = problem.solve_mip(60, 0.0, pool=3)
    assert res["optimal"] and 1 <= len(res["solutions"]) <= 4
    for w in res["solutions"]:
        col = problem.column(w)
        block = split.blocks[i]
        assert col["cost"] == pytest.approx(sum(split.c[v] * w[p] for p, v in enumerate(block.var_idx)))
        expected = set()
        for p, v in enumerate(block.var_idx):
            mt = re.match(rf"^x\[{i},(\d+),(\d+)\]$", split.names[v])
            if mt and int(mt.group(1)) >= 1 and w[p] > 0.5:
                expected.add((int(mt.group(1)), int(mt.group(2))))
        assert col["coverage"] == expected
        assert list(col["var_index"]) == list(block.var_idx) and len(col["values"]) == len(block.var_idx)
        assert all(split.vtype[v] != "C" and w[list(block.var_idx).index(v)] > 0.5 for v in col["ones"])
    best = problem.column(res["solutions"][0])
    priced = best["cost"] - sum(lmbda[key] * res["solutions"][0][problem.link_local[key]] for key in lmbda)
    assert res["ObjVal"] == pytest.approx(priced, rel=1e-7, abs=1e-8)
    other = int(split.blocks[0].var_idx[0])
    with pytest.raises(KeyError):
        problem.set_prices(lmbda, extra={other: 5.0})
    own = int(split.blocks[i].var_idx[0])
    problem.set_prices(lmbda, extra={own: 5.0})
    pos = split.local(i, own)
    price = sum(lmbda[key] for key, loc in problem.link_local.items() if loc == pos)
    assert problem.obj[pos] == pytest.approx(problem.c[pos] - price + 5.0)
    problem.dispose()
    ctx.model.dispose()


# ---------------------------------------------------------------------------
# (g) the vehicle problem with some components only
# ---------------------------------------------------------------------------
def _hand2(link=False):
    """Two vehicles, two components, two days. Variables x[i,j,k] (j = 0, 1), and for each component l: mu[i,l,k],
    m[i,l,k], ymu_i_l. Rows: assign_i_k, depot_i_l_k (m <= x[i,0,k]), carry_i_l_1, loop_i_l, demand_1_k; with `link` a
    row that holds mu of both components of vehicle 0."""
    names = []
    for i in range(2):
        names += [f"x[{i},{j},{k}]" for k in range(2) for j in range(2)]
        for l in range(2):
            names += [f"mu[{i},{l},{k}]" for k in range(2)] + [f"m[{i},{l},{k}]" for k in range(2)] + [f"ymu_{i}_{l}"]
    col = {name: v for v, name in enumerate(names)}
    rows, row_names, sense, rhs = [], [], [], []

    def add(name, terms, s, b):
        rows.append({col[n]: c for n, c in terms.items()})
        row_names.append(name)
        sense.append(s)
        rhs.append(b)
    for i in range(2):
        for k in range(2):
            add(f"assign_{i}_{k}", {f"x[{i},0,{k}]": 1.0, f"x[{i},1,{k}]": 1.0}, "<", 1.0)
        for l in range(2):
            for k in range(2):
                add(f"depot_{i}_{l}_{k}", {f"m[{i},{l},{k}]": 1.0, f"x[{i},0,{k}]": -1.0}, "<", 0.0)
            add(f"carry_{i}_{l}_1", {f"mu[{i},{l},1]": 1.0, f"mu[{i},{l},0]": -1.0, f"m[{i},{l},1]": 0.5}, ">", 0.1)
            add(f"loop_{i}_{l}", {f"ymu_{i}_{l}": 1.0, f"mu[{i},{l},1]": -1.0}, ">", 0.0)
    for k in range(2):
        add(f"demand_1_{k}", {f"x[0,1,{k}]": 1.0, f"x[1,1,{k}]": 1.0}, "=", 1.0)
    if link:
        add("link_0", {"mu[0,0,0]": 1.0, "mu[0,1,0]": -1.0}, "<", 0.0)
    A = sp.lil_matrix((len(rows), len(names)))
    for r, row in enumerate(rows):
        for v, c in row.items():
            A[r, v] = c
    n = len(names)
    cost = np.array([2.0 if name.startswith("m[") else 0.5 for name in names])
    vtype = np.array(["B" if name[0] in "xm" and name[1] == "[" else "C" for name in names], dtype="<U1")
    return dict(A=A.tocsr(), c=cost, lb=np.zeros(n), ub=np.full(n, 1.0), vtype=vtype, names=names,
                sense=np.array(sense, dtype="<U1"), rhs=np.array(rhs), row_names=row_names, obj_const=0.0)


def test_variable_component_maps_every_family():
    assert dw_core.variable_component("x[3,0,12]") is None and dw_core.variable_component("zeta[3,2]") is None
    for name in ("m[1,2,3]", "r[1,2,30]", "mu[1,2,3]", "z[1,2,3]", "v[1,2,3]", "R[1,2,3]", "K[1,2,3]", "gmu[1,2,3]",
                 "gv[1,2,3]", "n[1,2,3]", "w[1,2,3,4]", "rdeg[1,2,3]", "rmw[1,2,3]", "rmv[1,2,3]", "ymu_1_2", "yv_1_2",
                 "ygmu_1_2", "yR_1_2", "ygK_1_2"):
        assert dw_core.variable_component(name) == 2, name
    for name in ("u", "q[1,2,3]", "m[1,2]", "x[1,2]", "w[1,2,3]", "ymu_1", "mu_1_2_3"):
        with pytest.raises(ValueError, match="not mapped"):
            dw_core.variable_component(name)


def test_hand_components_keep_the_vehicle_variables_and_the_rows_of_their_components():
    data = _hand2()
    split = dw_core.split_arrays(data, 2)
    full = dw_core.VehicleProblem(split, 0)
    assert full.components is None and list(full.var_idx) == list(split.blocks[0].var_idx)
    both = dw_core.VehicleProblem(split, 0, components={0, 1})
    assert list(both.var_idx) == list(full.var_idx) and list(both.row_idx) == list(full.row_idx)
    assert (both.A != full.A).nnz == 0 and np.array_equal(both.c, full.c) and both.link_local == full.link_local
    one = dw_core.VehicleProblem(split, 1, components={1})
    expected = [f"x[1,{j},{k}]" for k in range(2) for j in range(2)] + [f"mu[1,1,{k}]" for k in range(2)] \
        + [f"m[1,1,{k}]" for k in range(2)] + ["ymu_1_1"]
    assert sorted(one.names) == sorted(expected)
    rows = sorted(data["row_names"][r] for r in one.row_idx)
    assert rows == sorted(["assign_1_0", "assign_1_1", "depot_1_1_0", "depot_1_1_1", "carry_1_1_1", "loop_1_1"])
    assert one.size() == {"variables": 9, "binaries": 6, "integers": 6, "rows": 6, "nonzeros": one.A.nnz}
    assert one.A.shape == (6, 9) and len(one.c) == 9
    assert set(one.link_local) == {(1, 0), (1, 1)}
    assert all(one.names[pos] == f"x[1,1,{k}]" for (j, k), pos in one.link_local.items())
    none = dw_core.VehicleProblem(split, 0, components=set())
    assert none.size()["variables"] == 4 and none.size()["rows"] == 2
    col = one.column(np.zeros(9))                                         # the vectors are over the kept variables
    assert list(col["var_index"]) == list(one.var_idx) and col["ones"] == []
    with pytest.raises(KeyError):                                         # a dropped variable has no position
        one.local(data["names"].index("mu[1,0,0]"))
    assert one.local(data["names"].index("mu[1,1,0]")) == one.names.index("mu[1,1,0]")


def test_hand_components_refuse_a_row_that_links_two_components():
    split = dw_core.split_arrays(_hand2(link=True), 2)
    for kept in ({0}, {1}):
        with pytest.raises(ValueError, match="link_0"):
            dw_core.VehicleProblem(split, 0, components=kept)
    both = dw_core.VehicleProblem(split, 0, components={0, 1})
    assert "link_0" in [split.row_names[r] for r in both.row_idx]
    assert dw_core.VehicleProblem(split, 1, components={0}).size()["rows"] == 6      # vehicle 1 has no such row


def test_the_components_of_the_variables_of_a_built_model_are_mapped():
    for case in CASES:
        cfg, ctx, split = _build(CASES[case])
        families = {}
        for i in range(cfg.F):
            for v in split.blocks[i].var_idx:
                name = split.names[v]
                comp = dw_core.variable_component(name)
                key = re.sub(r"\d+", "#", name)                                 # the family, for the printed list
                families.setdefault(key, [0, "vehicle" if comp is None else "component"])[0] += 1
                if name.startswith(("x[", "zeta[")):
                    assert comp is None
                else:
                    assert 0 <= comp < cfg.L
        print(f"families of {case} ({cfg.F} vehicles, {cfg.L} components): "
              + "; ".join(f"{key} {count} {kind}" for key, (count, kind) in sorted(families.items())))
        ctx.model.dispose()


def _values(problem, lmbda):
    problem.set_prices(lmbda)
    lp = problem.solve_lp(60)
    res = problem.solve_mip(60, 0.0)
    assert res["optimal"]
    problem.dispose()
    return lp, res["ObjVal"]


def _own_component(name, L):
    """The component of a variable name by a rule written apart from dw_core: None for x and zeta."""
    if name.startswith(("x[", "zeta[")):
        return None
    mt = re.match(r"^\w+\[(\d+),(\d+),", name) or re.match(r"^yg?\w+?_(\d+)_(\d+)$", name)
    assert mt, name
    return int(mt.group(2))


@pytest.mark.parametrize("case", ["two_components", "one_mission", "relaxation_rows", "cycles2"])
def test_a_reduced_vehicle_problem_is_a_relaxation_with_exactly_the_kept_variables(case):
    cfg, ctx, split = _build(CASES[case])
    lmbda = {key: 0.3 + 0.1 * key[0] - 0.02 * key[1] for key in split.link_rows}
    i = 1
    block = split.blocks[i]
    full = dw_core.VehicleProblem(split, i)
    lp_full, mip_full = _values(full, lmbda)
    tol = 1e-6 * max(abs(mip_full), 1.0)
    every = dw_core.VehicleProblem(split, i, components=set(range(cfg.L)))
    assert list(every.var_idx) == list(block.var_idx) and list(every.row_idx) == list(block.row_idx)
    lp_all, mip_all = _values(every, lmbda)
    assert _close(lp_all, lp_full) and _close(mip_all, mip_full)
    for l in range(cfg.L):
        problem = dw_core.VehicleProblem(split, i, components={l})
        expected = [v for v in block.var_idx if _own_component(split.names[v], cfg.L) in (None, l)]
        assert list(problem.var_idx) == expected
        dropped = [v for v in block.var_idx if v not in set(expected)]
        assert all(split.c[v] >= 0 for v in dropped)
        assert len(problem.row_idx) <= len(block.row_idx)
        lp, mip = _values(problem, lmbda)
        assert lp <= lp_full + tol and mip <= mip_full + tol and lp <= mip + tol, (case, l, lp, lp_full, mip, mip_full)
    ctx.model.dispose()


def test_the_components_option_parses_and_selects_the_components():
    args = lagrange_bound.build_parser().parse_args(["x.yaml", "--components", "Tire, inv"])
    assert args.components == "Tire, inv"
    assert lagrange_bound.build_parser().parse_args(["x.yaml"]).components is None
    names = ["Traction battery", "Steer tires", "Drive tires", "Inverter"]
    assert lagrange_bound.component_indices(args.components, names) == [1, 2, 3]
    assert lagrange_bound.component_indices("battery", names) == [0]
    for bad in ("gearbox", "tire,gearbox", ",", ""):
        with pytest.raises(SystemExit):
            lagrange_bound.component_indices(bad, names)


def test_the_report_with_components_has_no_identity_and_states_the_kept_components():
    args = lagrange_bound.build_parser().parse_args(["x.yaml", "--components", "tire"])
    mip = {"ObjVal": 11.0, "ObjBound": 10.5, "runtime": 1.0, "status": 2, "optimal": True}
    features = {"lines": {1: 3.0}, "depot": 2.0, "idle": 1, "repair": [1.0, 2.0], "replace": [0.0, 4.0]}
    sizes = {"variables": 9, "binaries": 6, "rows": 6}
    records = [{"members": [0, 1], "mult": 2, "vlp": 10.0, "mip": mip, "features": features, "sizes": sizes}]
    text = "\n".join(lagrange_bound.report_lines(args, 25.0, 4.0, 1.0, records, ["battery", "tire"], True, None, [1]))
    assert "components kept: tire" in text and "variables 9, binaries 6, rows 6" in text
    assert "identity z_LP" not in text and "L(lambda*) =" not in text
    assert "m tire" in text and "m battery" not in text and "| 2 | 4 |" in text
    done = subprocess.run([sys.executable, str(SCRIPTS / "lagrange_bound.py"), "x.yaml", "--components", "tire",
                           "--best-cost", "1"], capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "components" in done.stderr


# ---------------------------------------------------------------------------
# (f) the options of the script (no Gurobi)
# ---------------------------------------------------------------------------
def test_the_options_parse():
    args = lagrange_bound.build_parser().parse_args(
        ["x.yaml", "--vehicles", "0,3-5", "--vehicle-time-limit", "30", "--vehicle-mip-gap", "0.01", "--threads", "4",
         "--relaxation-rows", "--v3-form", "drop", "--best-cost", "1e6", "--out", "r.md", "--gurobi-param", "A=1"])
    assert args.vehicles == "0,3-5" and args.vehicle_time_limit == 30.0 and args.vehicle_mip_gap == 0.01
    assert args.threads == 4 and args.relaxation_rows and args.v3_form == "drop" and args.best_cost == 1e6
    assert args.gurobi_param == ["A=1"] and args.out == "r.md"
    defaults = lagrange_bound.build_parser().parse_args(["x.yaml"])
    assert defaults.vehicles == "all" and defaults.vehicle_time_limit == 600.0 and not defaults.symmetry_breaking


def test_parse_vehicles():
    assert lagrange_bound.parse_vehicles("all", 4) == [0, 1, 2, 3]
    assert lagrange_bound.parse_vehicles("0,3-5, 2", 8) == [0, 2, 3, 4, 5]
    for bad in ("", "a", "0-9", "-1", "3-x"):
        with pytest.raises(SystemExit):
            lagrange_bound.parse_vehicles(bad, 8)


def test_the_script_lists_the_options_and_refuses_bad_ones():
    script = str(SCRIPTS / "lagrange_bound.py")
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=120).stdout
    for option in ("--vehicles", "--vehicle-time-limit", "--vehicle-mip-gap", "--threads", "--out", "--best-cost"):
        assert option in out
    done = subprocess.run([sys.executable, script, "x.yaml", "--symmetry-breaking"], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode != 0 and "symmetry" in done.stderr
    done = subprocess.run([sys.executable, script, "x.yaml", "--vehicles", "0", "--best-cost", "1"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "best-cost" in done.stderr


def test_the_report_has_the_identity_and_the_bound():
    args = lagrange_bound.build_parser().parse_args(["x.yaml"])
    mip = {"ObjVal": 11.0, "ObjBound": 10.5, "runtime": 1.0, "status": 2, "optimal": True}
    features = {"lines": {1: 3.0}, "depot": 2.0, "idle": 1, "repair": [1.0], "replace": [0.0]}
    records = [{"members": [0, 1], "mult": 2, "vlp": 10.0, "mip": mip, "features": features}]
    text = "\n".join(lagrange_bound.report_lines(args, 25.0, 4.0, 1.0, records, ["tire"], True, 40.0))
    assert "identity" in text and "L(lambda*)" in text and "share closed" in text
    assert "| 0,1 | 2 | 10 | 11 | 10.5 | 0.5 | 1 |" in text
    assert "Delta" in text and "line 1" in text


def test_features_counts_weeks_lines_and_interventions():
    names =["x[0,0,0]", "x[0,1,0]", "x[0,0,1]", "x[0,1,1]", "m[0,0,0]", "r[0,0,1]"]
    block = dw_core.VehicleBlock(0, np.arange(6), np.array([], dtype=int))
    split = type("S", (), {"blocks": [block], "names": names})()
    out = lagrange_bound.features(split, 0, np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]), 1)
    assert out["lines"] == {1: 1.0} and out["depot"] == 0.0 and out["idle"] == 1
    assert out["repair"] == [1.0] and out["replace"] == [1.0]
