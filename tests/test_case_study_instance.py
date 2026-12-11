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
    assert np.all(cfg.tau[two_axle, DRIVE2] == 1.0)
    assert cfg.mu[~two_axle, DRIVE2].max() > 0.0          # the second drive axle of the MAN 18 E wears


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


def test_week_cycles_only_at_battery_and_inverter(generated_week):
    _, _, cfg = generated_week
    assert (cfg.cycles[:, [BAT, INV]] == 10).all()
    assert (cfg.cycles[:, [STEER, DRIVE1, DRIVE2]] == 1).all()


def test_week_winter_battery_increment_exceeds_summer(generated_week):
    module, _, cfg = generated_week
    j70 = module.LINES.index("70")
    winter, summer = 3 - 1, 33 - 1                       # week 3 is the coldest, week 33 the warmest
    assert np.all(cfg.mu[:, BAT, j70, winter] > cfg.mu[:, BAT, j70, summer])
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
