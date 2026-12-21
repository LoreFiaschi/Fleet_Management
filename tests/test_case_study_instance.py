"""The input generator of the case study (case_study/scripts/instance/build_instance.py).

Runs the generator with H1 = 7 and H2 = 7 (daily mode) and with --period week --H1 13 (weekly mode, design
section 8.1) and checks the files against the design (case_study/instance_design.md). No Gurobi is needed.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "case_study" / "scripts" / "instance" / "build_instance.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the folder case_study is missing")

BAT, INV, STEER, DRIVE1, DRIVE2 = range(5)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_instance", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path_factory.mktemp("instance") / "case.yaml"
    assert module.main(["--H1", "7", "--H2", "7", "--out", str(path), "--no-check"]) == 0
    from fleet_management.config import load_config, read_input
    cfg = load_config(read_input(path))
    return module, path, cfg


def test_load_config_accepts_the_file(generated):
    module, path, cfg = generated
    assert (cfg.M, cfg.L, cfg.H1, cfg.H2) == (8, 5, 7, 7)
    assert cfg.F == 65                                    # 15 HESS, 22 MAN 12 E, 28 MAN 18 E
    assert path.with_name("case_report.md").exists()


def test_eligibility(generated):
    module, _, cfg = generated
    lines = module.LINES
    restricted = [lines.index("31"), lines.index("83")]
    types = [k for k, t in enumerate(module.TYPES) for _ in range(t["n"])]
    for i, k in enumerate(types):
        for j in range(cfg.M):
            expected = not (k in (0, 1) and j in restricted)
            assert bool(cfg.eligible[i, j]) == expected
    assert cfg.eligible[:15].sum() == 15 * 6              # HESS: six lines
    assert (~cfg.eligible).sum() == (15 + 22) * 2


def test_mu_off_positive_only_on_the_battery(generated):
    _, _, cfg = generated
    positive = cfg.mu_off > 0
    assert positive[:, BAT].all()
    assert not positive[:, [INV, STEER, DRIVE1, DRIVE2]].any()


def _check_inert_cells(cfg):
    two_axle = np.arange(cfg.F) < 15 + 22                # HESS and MAN 12 E
    assert np.all(cfg.mu[two_axle, DRIVE2] == 0.0)
    assert np.all(cfg.mu_0[two_axle, DRIVE2] == 0.0)
    assert not cfg.allow_repair[two_axle, DRIVE2].any()
    assert not cfg.allow_replacement[two_axle, DRIVE2].any()
    assert np.all(cfg.C_rep[two_axle, DRIVE2] == 0.0) and np.all(cfg.C_R[two_axle, DRIVE2] == 0.0)
    assert np.all(cfg.tau[two_axle, DRIVE2] == 100.0)      # percent units: tau = 100 also at the inert cell
    assert cfg.mu[~two_axle, DRIVE2].max() > 0.0          # the second drive axle of the MAN 18 E wears


def _check_units_and_inverter_row(module, cfg, argv):
    """Change of units (tau = 100, cap ratios unchanged) and the Chernoff row of the inverter cells."""
    import math

    from fleet_management.degradation_model.gamma import sharp_cap
    from fleet_management.degradation_model.inverse_gaussian import ig_mean_cap

    eps = float(cfg.epsilon[0, 0])
    kappa = math.log(1.0 / eps)
    assert np.all(cfg.tau == 100.0)
    # bound_method is chernoff exactly at the inverter cells
    is_chernoff = np.array([[b == "chernoff" for b in row] for row in cfg.bound_method])
    assert np.array_equal(is_chernoff, np.arange(cfg.L)[None, :].repeat(cfg.F, 0) == INV)
    s = cfg.s_chernoff[:, INV]
    assert np.all(s > math.log(1000.0) / 100.0)
    # Jensen: cgf >= s mu at every mission and period, and cgf_0 >= s mu_0, cgf_new >= s replacement_mu = 0
    mu_inv, cgf_inv = cfg.mu[:, INV], cfg.cgf[:, INV]
    assert np.all(cgf_inv >= s[:, None, None] * mu_inv)
    assert np.all(cfg.cgf_0[:, INV] >= s * cfg.mu_0[:, INV])
    assert np.all(cfg.cgf_new[:, INV] >= 0.0) and np.all(cfg.cgf_new[:, INV] <= s * 100.0 - kappa)
    assert not np.isfinite(cfg.cgf[:, [BAT, STEER, DRIVE1, DRIVE2]]).any()
    # tightness at mu_star, in one cell per bus type: s' mu*' + s'^2 R* / 8 = s' 100 - kappa, R* = a' mu*'
    data, ctx = module.build(module.parse_args(argv))
    for k, t in enumerate(module.TYPES):
        r = ctx["inv_info"][k]
        c = 100.0 / r["tau"]
        mu_star_p, a_p, s_p = r["mu_star"] * c, r["a"] * c, r["s_pct"]
        lhs = s_p * mu_star_p + s_p ** 2 * (a_p * mu_star_p) / 8.0
        assert lhs == pytest.approx(s_p * 100.0 - kappa, rel=1e-9)
        i0 = ctx["type_of"].index(k)
        assert cfg.s_chernoff[i0, INV] == pytest.approx(s_p, rel=1e-8)
    # cap ratios of the tires and the battery equal those of the original units
    for i in range(cfg.F):
        for l in (STEER, DRIVE1, DRIVE2):
            if l == DRIVE2 and i < 15 + 22:
                continue
            kind = module.tire_kind(module.TYPES[ctx["type_of"][i]], l)
            ratio_old = ig_mean_cap(module.TIRE_ETA, module.TIRE_TAU[kind], eps) / module.TIRE_TAU[kind]
            ratio_new = ig_mean_cap(cfg.eta[i, l], cfg.tau[i, l], cfg.epsilon[i, l]) / cfg.tau[i, l]
            assert ratio_new == pytest.approx(ratio_old, rel=1e-9)
    ratio_old = sharp_cap(module.GAMMA_BETA * module.BAT_TAU, eps) / module.GAMMA_BETA / module.BAT_TAU
    for i in range(cfg.F):
        beta, tau = cfg.gamma_beta[i, BAT, 0, 0], cfg.tau[i, BAT]
        assert sharp_cap(beta * tau, eps) / beta / tau == pytest.approx(ratio_old, rel=1e-9)
        assert beta * tau == pytest.approx(module.GAMMA_BETA * module.BAT_TAU, rel=1e-9)   # beta tau has no unit


def test_inert_cells_have_zero_increments(generated):
    _, _, cfg = generated
    _check_inert_cells(cfg)


def _check_tire_mu_0(cfg):
    """Tire mu_0 = (((i - 1) mod 5) / 5) cap: 0, 0.2, ..., 0.8 of the inverse Gaussian mean cap, never above it."""
    from fleet_management.degradation_model.inverse_gaussian import ig_mean_cap
    two_axle = np.arange(cfg.F) < 15 + 22
    for i in range(cfg.F):
        for l in (STEER, DRIVE1, DRIVE2):
            if l == DRIVE2 and two_axle[i]:
                continue                                   # inert cell, mu_0 = 0 (see _check_inert_cells)
            cap = ig_mean_cap(cfg.eta[i, l], cfg.tau[i, l], cfg.epsilon[i, l])
            assert cfg.mu_0[i, l] == pytest.approx(((i % 5) / 5) * cap, rel=1e-8)
            assert cfg.mu_0[i, l] <= 0.8 * cap * (1 + 1e-8)
    assert cfg.mu_0[0, STEER] == 0.0
    assert cfg.mu_0[1, STEER] < cfg.mu_0[2, STEER] < cfg.mu_0[3, STEER] < cfg.mu_0[4, STEER]


def test_tire_mu_0_is_staggered_below_the_cap(generated):
    _, _, cfg = generated
    _check_tire_mu_0(cfg)


# ---------------------------------------------------------------------------
# Weekly mode (design s. 8.1): --period week --H1 13, spec version 1.2
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def generated_week(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_instance_week", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path_factory.mktemp("instance_week") / "week.json"
    assert module.main(["--period", "week", "--H1", "13", "--out", str(path), "--no-check"]) == 0
    from fleet_management.config import load_config, read_input
    cfg = load_config(read_input(path))
    return module, path, cfg


def test_week_load_config_accepts_the_file(generated_week):
    module, path, cfg = generated_week
    assert (cfg.F, cfg.M, cfg.L, cfg.H1, cfg.H2) == (65, 8, 5, 13, 52)
    report = path.with_name("week_report.md").read_text(encoding="utf-8")
    assert "week 33" in report and "70" in report


def test_week_objective_mode_and_evaluation_horizon_are_inferred_from_the_cycles(generated_week, tmp_path):
    module, path, cfg = generated_week
    assert cfg.options["objective_mode"] == "evaluation_total"
    assert int(np.max(cfg.cycles)) == 10 and cfg.options["evaluation_horizon"] == cfg.H1 + 10 * cfg.H2 == 533
    report = path.with_name("week_report.md").read_text(encoding="utf-8")
    assert "E = 533" in report and "C_max = 10" in report
    other = tmp_path / "week_c3.json"
    assert module.main(["--period", "week", "--H1", "13", "--cycles-long", "3", "--out", str(other), "--no-check"]) == 0
    from fleet_management.config import load_config, read_input
    assert load_config(read_input(other)).options["evaluation_horizon"] == 13 + 3 * 52
    given = tmp_path / "week_y4.json"
    assert module.main(["--period", "week", "--H1", "13", "--evaluation-years", "4", "--out", str(given),
                        "--no-check"]) == 0
    assert load_config(read_input(given)).options["evaluation_horizon"] == 13 + 4 * 52
    old = tmp_path / "week_avg.json"
    assert module.main(["--period", "week", "--H1", "13", "--objective-mode", "operating_average", "--out", str(old),
                        "--no-check"]) == 0
    assert load_config(read_input(old)).options["objective_mode"] == "operating_average"


def test_week_cycles_only_at_battery_and_inverter(generated_week):
    _, _, cfg = generated_week
    assert (cfg.cycles[:, [BAT, INV]] == 10).all()
    assert (cfg.cycles[:, [STEER, DRIVE1, DRIVE2]] == 1).all()


def test_week_battery_increment_winter_against_summer(generated_week):
    module, _, cfg = generated_week
    j70 = module.LINES.index("70")
    winter, summer = 3 - 1, 33 - 1                       # week 3 is the coldest, week 33 the warmest
    names = np.array([t["name"] for t in module.TYPES for _ in range(t["n"])])
    hp = np.isin(names, module.HP_TYPES)                  # MAN types: a diesel heater below 7 C, only the heat pump runs
    # electric heating raises the winter increment of the HESS; a MAN bus below 7 C spends less than in summer
    assert np.all(cfg.mu[~hp, BAT, j70, winter] > cfg.mu[~hp, BAT, j70, summer])
    assert np.all(cfg.mu[hp, BAT, j70, winter] < cfg.mu[hp, BAT, j70, summer])
    # the parked bus is the other way round: the calendar fade grows with the temperature
    assert np.all(cfg.mu_off[:, BAT, summer] > cfg.mu_off[:, BAT, winter])


def test_week_mu_off_positive_only_on_the_battery(generated_week):
    _, _, cfg = generated_week
    positive = cfg.mu_off > 0
    assert positive[:, BAT].all()
    assert not positive[:, [INV, STEER, DRIVE1, DRIVE2]].any()


def test_week_inert_cells_have_zero_increments(generated_week):
    _, _, cfg = generated_week
    _check_inert_cells(cfg)


def test_week_tire_mu_0_is_staggered_below_the_cap(generated_week):
    _, _, cfg = generated_week
    _check_tire_mu_0(cfg)


def test_week_depot_capacity_and_cap_check(generated_week):
    module, path, cfg = generated_week
    report = path.with_name("week_report.md").read_text(encoding="utf-8")
    assert "Depot capacity" in report and "cells with mu_0 above the cap = 0" in report
    data = module.build(module.parse_args(["--period", "week", "--H1", "13", "--out", str(path)]))[0]
    lines, above = module.cap_check(data)
    assert above == 0
    cap = module.depot_capacity(data)
    assert cap["free"] == 4 and (cap["first"] <= 1).sum() <= cap["free"]


def test_week_units_and_inverter_chernoff_row(generated_week):
    module, path, cfg = generated_week
    _check_units_and_inverter_row(module, cfg, ["--period", "week", "--H1", "13", "--out", str(path)])
    report = path.with_name("week_report.md").read_text(encoding="utf-8")
    assert "Units and the inverter row" in report


def test_rho_week_function():
    spec = importlib.util.spec_from_file_location("build_instance_rho", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.rho_week(30.0, 30.0, 30.0) == pytest.approx(1.0 / 7.0, rel=1e-12)
    assert 1.0 / 7.0 < module.rho_week(40.0, 20.0, 10.0) < 1.0
    assert module.rho_week(40.0, 0.0, 0.0) == pytest.approx(1.0 / 5.0, rel=1e-12)


def test_week_rho_per_line_and_budget(generated_week):
    module, path, cfg = generated_week
    lines = module.read_lines()
    for ln in module.LINES:
        assert 1.0 / 7.0 - 1e-12 <= lines[ln]["rho"] <= 1.0
    # new budget <= old budget: s' mu <= cgf <= s' mu + s'^2 b'^2 / 8, b' = f mu'
    s = cfg.s_chernoff[:, INV]
    mu = cfg.mu[:, INV]
    f = np.array([module.INV_SUPPORT[module.TYPES[k]["inv"]]
                  for k, t in enumerate(module.TYPES) for _ in range(t["n"])])
    cgf = cfg.cgf[:, INV]
    old = s[:, None, None] * mu + (s[:, None, None] * f[:, None, None] * mu) ** 2 / 8.0
    assert np.all(cgf >= s[:, None, None] * mu - 1e-12)
    assert np.all(cgf <= old + 1e-9)
    assert np.all(cgf < old)                                 # rho_j < 1 on every line
    report = path.with_name("week_report.md").read_text(encoding="utf-8")
    assert "rho_j" in report


ROTATION = ROOT / "case_study" / "scripts" / "instance" / "rotation_start.py"


@pytest.fixture(scope="module")
def rotation(generated_week):
    """The depot-rotation construction on the weekly instance of the generator (no Gurobi, a few seconds)."""
    spec = importlib.util.spec_from_file_location("rotation_start", ROTATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, _, cfg = generated_week
    sched, info, runs, notes = module.build_rotation(cfg)
    return module, cfg, sched, info, runs


def test_rotation_every_week_has_the_demand_and_at_most_four_buses_in_the_depot(rotation):
    module, cfg, sched, info, _ = rotation
    x = sched.x
    assert np.all(x[:, 1:, :].sum(axis=0) == cfg.d)                    # demand of every mission, every week
    assert np.all(x.sum(axis=1) <= 1)                                  # one activity per bus and week
    assert x[:, 0, :].sum(axis=0).max() <= cfg.F - int(cfg.d[:, 0].sum()) == 4
    assert np.all(x[:, 1:, :] <= cfg.eligible[:, :, None])
    check = module.structure_checks(cfg, sched, info)
    assert check["max_cyclic_gap"] <= 18 and check["min_visits_per_year"] == 3


def test_rotation_respects_the_caps_and_the_structural_validator(rotation):
    from fleet_management.greedy_warm_start import _profiles
    from fleet_management.validation.validator import check_result
    module, cfg, sched, info, runs = rotation
    for l in range(cfg.L):
        assert all(runs[(i, l)]["converged"] for i in range(cfg.F))
        assert all(runs[(i, l)]["ratio"] <= 1.0 + 1e-9 for i in range(cfg.F) if not np.isnan(runs[(i, l)]["ratio"]))
    result = module.result_from_schedule(cfg, sched, _profiles(cfg), runs)
    assert check_result(cfg, result)["passed"]
    source = sched.source()
    assert source["x"].shape == (cfg.F, cfg.M + 1, cfg.T) and source["r_cycles"].shape[3] == cfg.H2


def test_rotation_default_policy_is_unchanged(rotation, generated_week):
    """The default policy keeps the schedule of the first version of the construction (objective and arrays)."""
    import hashlib
    from fleet_management.greedy_warm_start import _profiles
    module, cfg, sched, _, runs = rotation
    h = hashlib.sha256()
    for a in (sched.x, sched.m, sched.r, sched.rc):
        h.update(np.ascontiguousarray(a).tobytes())
    assert h.hexdigest()[:16] == "a16f2536d1db0ec6"     # increments of the heating rule of the MAN types (21 Dec 2026)
    assert (int(sched.m.sum()), int(sched.r.sum()), int(sched.rc.sum())) == (247, 649, 605)
    result = module.result_from_schedule(cfg, sched, _profiles(cfg), runs)
    # objective mode evaluation_total, E = H1 + 10 H2 = 533: J_init + 10 J_op in EUR over E weeks
    assert cfg.options["objective_mode"] == "evaluation_total" and cfg.options["evaluation_horizon"] == 533
    assert result["objective"] == pytest.approx(18123494.703432195, rel=1e-12)
    assert result["objective"] / 533 == pytest.approx(34002.8043, rel=1e-6)
    again = module.build_rotation(cfg, policy="default")[0]
    assert all(np.array_equal(getattr(again, k), getattr(sched, k)) for k in ("x", "m", "r", "rc"))


def test_rotation_repairs_as_needed_is_cheaper_and_passes_the_checks(rotation):
    """Policy repairs-as-needed (the transitory phase is priced by the mode evaluation_total, so the free battery
    replacement at the transitory visit is no longer a gain): same missions, the cheapest plan per tire and battery cell."""
    from fleet_management.greedy_warm_start import _profiles
    from fleet_management.validation.validator import check_result
    module, cfg, base, _, base_runs = rotation
    sched, info, runs, _ = module.build_rotation(cfg, policy="repairs-as-needed")
    assert np.array_equal(sched.x, base.x)
    for l in range(cfg.L):
        assert all(runs[(i, l)]["converged"] for i in range(cfg.F))
        assert all(runs[(i, l)]["ratio"] <= 1.0 + 1e-9 for i in range(cfg.F) if not np.isnan(runs[(i, l)]["ratio"]))
    profiles = _profiles(cfg)
    result = module.result_from_schedule(cfg, sched, profiles, runs)
    assert check_result(cfg, result)["passed"]
    default = module.result_from_schedule(cfg, base, profiles, base_runs)
    assert result["objective"] < 0.95 * default["objective"]
    assert sched.m[:, 0, cfg.H1:].sum() < base.m[:, 0, cfg.H1:].sum()          # fewer battery repairs
    assert sched.rc[:, 2, 0, :].sum() < base.rc[:, 2, 0, :].sum()              # fewer steer tire replacements


def test_units_and_inverter_chernoff_row(generated):
    module, path, cfg = generated
    _check_units_and_inverter_row(module, cfg, ["--H1", "7", "--H2", "7", "--out", str(path)])
    report = path.with_name("case_report.md").read_text(encoding="utf-8")
    assert "Units and the inverter row" in report


def test_week_classes_of_identical_vehicles(generated_week):
    _, _, cfg = generated_week
    sizes = sorted((len(c) for c in cfg.symmetry_classes), reverse=True)
    assert sizes == [6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3]
    assert sum(sizes) == cfg.F == 65
    assert sum(n - 1 for n in sizes) == 50              # rows of Eq. a_symmetry


def test_week_vehicle_groups_by_type(generated_week):
    """The option --vehicle-groups-by-type of solve_case.py: classes ignoring the initial states are the 3 bus types."""
    scripts = ROOT / "case_study" / "scripts" / "instance"
    spec = importlib.util.spec_from_file_location("solve_case", scripts / "solve_case.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, path, _ = generated_week
    from fleet_management.config import read_input
    groups = module.groups_by_type(read_input(path))
    assert [len(g) for g in groups] == [15, 22, 28]
    assert sorted(i for g in groups for i in g) == list(range(65))


def test_week_vehicle_groups_by_class(generated_week):
    """The option --vehicle-groups-by-class of solve_case.py: the 15 classes of identical vehicles, every vehicle once."""
    scripts = ROOT / "case_study" / "scripts" / "instance"
    spec = importlib.util.spec_from_file_location("solve_case", scripts / "solve_case.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, path, _ = generated_week
    from fleet_management.config import read_input
    groups = module.groups_by_class(read_input(path))
    assert sorted((len(g) for g in groups), reverse=True) == [6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3]
    assert sorted(i for g in groups for i in g) == list(range(65))
    assert module.parse_gurobi_param("MIPFocus=1") == ("MIPFocus", 1)
    assert module.parse_gurobi_param("Heuristics=0.5") == ("Heuristics", 0.5)
    assert module.parse_gurobi_param("X=abc") == ("X", "abc")


def test_lines_option_keeps_the_chosen_lines_and_the_default_is_unchanged(generated_week, tmp_path):
    """--lines 83: one mission, MAN 18 E only (weekday demand + 4 free buses); the default keeps eight lines, 65 buses."""
    from fleet_management.config import load_config, read_input
    spec = importlib.util.spec_from_file_location("build_instance_lines", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "line83.h5"
    assert module.main(["--period", "week", "--lines", "83", "--out", str(path), "--no-check"]) == 0
    cfg = load_config(read_input(path))
    n83 = 10                                                                  # n_j_wd of line 83
    assert (cfg.M, cfg.F) == (1, n83 + 4)
    assert int(cfg.vehicles_per_mission.sum(axis=0).max()) == n83
    assert cfg.eligible.all()
    assert [t["short"] for t in module.TYPES] == ["MAN 18 E"] and module.LINES == ["83"]
    assert (np.asarray(cfg.tau) == 100.0).all() and int(np.max(cfg.cycles)) == 10
    _, _, cfg_all = generated_week
    assert (cfg_all.M, cfg_all.F) == (8, 65)
