"""Tests of steps 8 and 9 (failures of one realisation, Monte Carlo). Synthetic data only; hand-computed values."""

import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from simulator import failures as fl
from simulator import montecarlo as mc

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.path.join(REPO, "case_study", "scripts", "instance", "build_instance.py")


# ---------------------------------------------------------------------------
# The three factor laws
# ---------------------------------------------------------------------------
def test_gamma_factor_mean_and_cv():
    x = fl.draw_gamma_factor(np.random.default_rng(1), 400_000, 0.29)
    assert abs(x.mean() - 1.0) < 0.005
    assert abs(x.std() / x.mean() - 0.29) < 0.005


def test_inverse_gaussian_factor_mean_and_cv():
    x = fl.draw_ig_factor(np.random.default_rng(2), 400_000, 0.30)
    assert abs(x.mean() - 1.0) < 0.005
    assert abs(x.std() / x.mean() - 0.30) < 0.01


def test_weibull_probability_at_one_is_015():
    for k in (3.0, 5.0):
        assert fl.weibull_cdf(1.0, k) == pytest.approx(0.15, abs=1e-12)
    assert fl.weibull_cdf(0.0, 5.0) == 0.0


def test_weibull_draw_unconditional_and_conditional():
    rng = np.random.default_rng(3)
    s = fl.draw_strength(rng, 0.0, 5.0, (200_000,))
    assert abs(np.mean(s <= 1.0) - 0.15) < 0.004
    d0, k = 0.8, 5.0
    s = fl.draw_strength(rng, d0, k, (200_000,))
    assert (s > d0).all()
    want = (fl.weibull_cdf(1.0, k) - fl.weibull_cdf(d0, k)) / (1.0 - fl.weibull_cdf(d0, k))   # P(S <= 1 | S > d0)
    assert abs(np.mean(s <= 1.0) - want) < 0.004


def test_wilson_interval():
    lo, hi = mc.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = mc.wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)


# ---------------------------------------------------------------------------
# A hand-built model: one bus, H1 = 1, H2 = 2, C_max = 1 (three weeks)
# ---------------------------------------------------------------------------
def make_model(F=1, H1=1, H2=2, C_max=1, M=1, valid_cells=(0, 1, 2), cycles=1):
    T = H1 + H2
    L = 5
    valid = np.zeros((F, fl.U), dtype=bool)
    for c in valid_cells:
        valid[:, fl.UNIT_CELL == c] = True
    return fl.Model(
        x=np.zeros((F, M + 1, T)), m=np.zeros((F, L, T)), r=np.zeros((F, L, T)),
        rc=np.zeros((F, L, C_max, H2)), cycles=np.full((F, L), cycles), H1=H1, H2=H2,
        mu0=np.zeros((F, L)), new=np.zeros((F, L)), rho=np.full((F, L), 0.5), conv=np.ones((F, L)),
        unit_valid=valid, inv_tau=np.ones(F), inv_shape=np.full(F, 5.0), off_day=np.zeros((F, H2)),
        tables={}, type_name=["T"] * F, epsilon=np.full((F, L), 0.01), lines=["L"])


def force_factors(monkeypatch, strength=None):
    monkeypatch.setattr(fl, "draw_gamma_factor", lambda rng, size, cv: np.ones(size))
    monkeypatch.setattr(fl, "draw_ig_factor", lambda rng, size, cv: np.ones(size))
    if strength is not None:
        monkeypatch.setattr(fl, "draw_strength", lambda rng, d0, k, size=None: np.full(size, strength))


def two_week_model():
    """Week 0 (transitory, year week 1): mission. Week 1 (operating h = 0): depot, battery repaired.
    Week 2 (h = 1, year week 1): mission, steer tires replaced at its start."""
    mod = make_model()
    mod.x[0, 1, 0] = 1.0
    mod.x[0, 0, 1] = 1.0
    mod.x[0, 1, 2] = 1.0
    mod.mu0[0, fl.BAT], mod.mu0[0, fl.STEER] = 10.0, 20.0
    mod.m[0, fl.BAT, 1] = 1.0
    mod.r[0, fl.STEER, 2] = 1.0
    mod.rc[0, fl.STEER, 0, 1] = 1.0
    tab = np.zeros((1, 1, 2, 6))
    tab[0, 0, :, fl.BAT] = [3.0, 4.0]          # daily fade in week of the year 1 and 2 (index 0 and 1)
    tab[0, 0, :, fl.STEER] = [1.0, 12.0]
    mod.tables[(0, "T")] = tab
    mod.off_day[0] = [0.5, 1.0]
    return mod


def test_one_bus_two_weeks_states_and_first_failure(monkeypatch):
    force_factors(monkeypatch)
    mod = two_week_model()
    res = fl.run_realisations(mod, np.random.default_rng(1), 1)
    # year weeks of the time line: transitory week 0 is year week index (0 - 1) % 2 = 1; week 1 -> 0; week 2 -> 1.
    # steer: week 0: 20 + 7 * 12 = 104 >= 100 on day 7 (20 + 12 * 6 = 92, + 12 = 104): first failure week 0, day 6
    # week 1 (depot): no tire damage; the unit stays failed; week 2: replaced (state 0), 7 * 12 = 84 < 100
    assert (res.first_n[0, 0, fl.UNIT_CELL == fl.STEER] == 0).all()
    assert (res.first_day[0, 0, fl.UNIT_CELL == fl.STEER] == 6).all()
    assert res.counts[fl.STEER].tolist() == [2, 2, 0]
    assert res.counts[fl.BAT].tolist() == [0, 0, 0] and res.counts[fl.INV].tolist() == [0, 0, 0]
    # battery: week 0: 10 + 7 * 4 = 38; week 1: repair 19, depot week 7 * off(year week 0) = 3.5 -> 22.5;
    # week 2: 22.5 + 7 * 4 = 50.5
    bat = fl.UNIT_CELL == fl.BAT
    assert res.max_ratio[0, 0, bat, 0] == pytest.approx(0.38)
    assert res.max_ratio[0, 0, bat, 1] == pytest.approx(0.505)
    # steer: repetition 0: 1.04; repetition 1: week 1 keeps 104 (max 1.04), week 2 ends at 84
    st = fl.UNIT_CELL == fl.STEER
    assert res.max_ratio[0, 0, st, 0] == pytest.approx([1.04, 1.04])
    assert res.max_ratio[0, 0, st, 1] == pytest.approx([1.04, 1.04])
    assert res.ever.tolist() == [0, 0, 2, 0, 0]
    # the planned actions of the run, with the state over the limit before the action
    acts = sorted((n, a, round(v, 6)) for n, f, u, a, v in res.actions)
    assert acts == [(1, "repair", 0.38), (2, "replacement", 1.04), (2, "replacement", 1.04)]


def test_replaced_unit_fails_again_and_failed_mark_is_cleared(monkeypatch):
    force_factors(monkeypatch)
    mod = two_week_model()
    mod.tables[(0, "T")][0, 0, :, fl.STEER] = [1.0, 15.0]     # 84 -> 105 after the replacement: fails again, day 7
    res = fl.run_realisations(mod, np.random.default_rng(1), 1)
    # week 2: 0 + 7 * 15 = 105 >= 100 on day 7 (6 * 15 = 90)
    assert res.counts[fl.STEER].tolist() == [2, 2, 2]


def test_inverter_failure_when_d_reaches_strength(monkeypatch):
    force_factors(monkeypatch, strength=0.5)                   # S = 0.5 Miner units, limit 50 percent with inv_tau 1
    mod = make_model(valid_cells=(1,))
    mod.x[0, 1, :] = 1.0
    mod.conv[0, fl.INV] = 100.0                                 # percent per Miner unit
    tab = np.zeros((1, 1, 2, 6))
    tab[0, 0, :, fl.INV] = 0.25                                 # 25 percent a day
    mod.tables[(0, "T")] = tab
    res = fl.run_realisations(mod, np.random.default_rng(1), 1)
    # 25, 50 >= 50: the second day (index 1), in the first week
    assert res.first_n[0, 0, 1] == 0 and res.first_day[0, 0, 1] == 1
    assert res.counts[fl.INV].tolist() == [1, 1, 1]            # no replacement of the inverter: failed to the end


def test_initial_inverter_strength_is_conditional_on_start(monkeypatch):
    seen = {}

    def fake(rng, d0, k, size=None):
        seen["d0"], seen["k"] = np.array(d0), np.array(k)
        return np.full(size, 9.0)
    monkeypatch.setattr(fl, "draw_strength", fake)
    mod = make_model(valid_cells=(1,))
    mod.mu0[0, fl.INV] = 40.0
    mod.inv_tau[0] = 0.5
    mod.tables[(0, "T")] = np.zeros((1, 1, 2, 6))
    fl.run_realisations(mod, np.random.default_rng(1), 1)
    assert seen["d0"].ravel()[0] == pytest.approx(0.2)         # 40 percent of 0.5 Miner units
    assert seen["k"].ravel()[0] == 5.0


# ---------------------------------------------------------------------------
# r_cycles in later repetitions
# ---------------------------------------------------------------------------
def test_replacements_read_the_cycle_of_each_repetition():
    mod = make_model(H1=1, H2=1, C_max=3, cycles=2)
    mod.r[0, fl.BAT, 0] = 1.0                                   # transitory replacement
    mod.rc[0, fl.BAT, 0, 0] = 1.0                               # cycle 1 replaces in its week
    mod.rc[0, fl.BAT, 1, 0] = 0.0                               # cycle 2 does not
    got = []
    rep_of, wk_of, yk_of, _ = fl.timeline(mod)
    for n in range(mod.n_total):
        a, _ = fl._actions(mod, n, int(yk_of[n]), int(rep_of[n]), int(wk_of[n]))
        got.append(bool(a[0, fl.BAT]))
    # n = 0 transitory (r); n = 1, 2, 3 are repetitions 1, 2, 3 reading cycles 1, 2, 1
    assert got == [True, True, False, True]
    assert rep_of.tolist() == [0, 1, 2, 3]


def test_one_cycle_cell_repeats_its_year():
    mod = make_model(H1=1, H2=2, C_max=3, cycles=1)
    mod.r[0, fl.STEER, 1 + 1] = 1.0                             # operating week h = 1
    rep_of, wk_of, yk_of, _ = fl.timeline(mod)
    got = [bool(fl._actions(mod, n, int(yk_of[n]), int(rep_of[n]), int(wk_of[n]))[0][0, fl.STEER])
           for n in range(mod.n_total)]
    assert got == [False, False, True, False, True, False, True]


def test_timeline_weeks_of_the_year():
    mod = make_model(H1=2, H2=4, C_max=2)
    mod.off_day = np.zeros((1, 4))
    rep_of, wk_of, yk_of, yr_of = fl.timeline(mod)
    assert rep_of.tolist() == [0, 0] + [1] * 4 + [2] * 4
    assert yr_of.tolist() == [2, 3, 0, 1, 2, 3, 0, 1, 2, 3]       # the transitory weeks are the last of the year
    assert yk_of.tolist() == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Vectorised runs against the law of the factor
# ---------------------------------------------------------------------------
def test_battery_share_failed_matches_gamma_law():
    mod = make_model(valid_cells=(0,), H1=1, H2=1)
    mod.x[0, 1, :] = 1.0
    tab = np.zeros((1, 1, 1, 6))
    tab[0, 0, 0, fl.BAT] = 20.0                                 # 140 percent of the limit per week at factor 1
    mod.tables[(0, "T")] = tab
    mod.off_day = np.zeros((1, 1))
    res = fl.run_realisations(mod, np.random.default_rng(5), 20_000)
    # failed after the first week iff 140 xi >= 100, xi ~ Gamma(1/c^2, c^2), c = 0.29
    c2 = 0.29 ** 2
    want = stats.gamma.sf(100.0 / 140.0, 1.0 / c2, scale=c2)
    got = res.counts[fl.BAT, 0] / 20_000
    assert abs(got - want) < 0.012


def test_runs_are_independent_and_reproducible():
    mod = make_model(valid_cells=(0,), H1=1, H2=1)
    mod.x[0, 1, :] = 1.0
    tab = np.zeros((1, 1, 1, 6))
    tab[0, 0, 0, fl.BAT] = 20.0
    mod.tables[(0, "T")] = tab
    a = fl.run_realisations(mod, np.random.default_rng(7), 50)
    b = fl.run_realisations(mod, np.random.default_rng(7), 50)
    assert (a.first_n == b.first_n).all()
    assert len(np.unique(a.max_ratio[:, 0, 0, 0])) > 40         # the runs differ


# ---------------------------------------------------------------------------
# Bus-day: K = floor(k) + Bernoulli(k - floor(k)) parts, k = B / n_j; the calendar fade once
# ---------------------------------------------------------------------------
def bus_day_model(B, n_j, use, cal):
    """One bus on line 0 all three weeks; B identical parts with battery cycle fade `use` and calendar fade `cal`."""
    mod = make_model(valid_cells=(0,))
    mod.x[0, 1, :] = 1.0
    tab = np.zeros((B, 1, 2, 6))
    tab[..., fl.BAT], tab[..., fl.CAL] = use, cal
    mod.tables[(0, "T")] = tab
    mod.n_bus = {0: n_j}
    return mod


def week_battery(mod, n_runs, seed=1):
    """Battery state at the end of the transitory week (mu0 = 0, factor 1): (n_runs,) in percent of the limit."""
    res = fl.run_realisations(mod, np.random.default_rng(seed), n_runs)
    return res.max_ratio[:, 0, 0, 0] * 100.0


@pytest.mark.parametrize("B, n_j, k", [(5, 2, 2.5), (3, 3, 1.0), (4, 2, 2.0), (2, 5, 0.4)])
def test_bus_day_weekly_damage_mean_is_seven_cal_plus_k_use(monkeypatch, B, n_j, k):
    force_factors(monkeypatch)
    mod = bus_day_model(B, n_j, use=1.0, cal=0.1)
    got = week_battery(mod, 20_000)
    # E[week] = 7 (cal + k use); the std of one run is sqrt(7 f (1 - f)) use, at most 1.32; the std of the mean over
    # 20 000 runs is below 0.01: the tolerance 0.05 is five sigma
    assert abs(got.mean() - 7 * (0.1 + k)) < 0.05
    if k == int(k):
        assert got.std() < 1e-9                                   # K is not random: every run gives the same
    else:
        assert got.std() > 0.5                                    # K is random


def test_bus_day_with_no_part_adds_only_the_calendar_fade(monkeypatch):
    force_factors(monkeypatch)
    mod = bus_day_model(1, 1000, use=1.0, cal=0.1)                 # k = 0.001: K = 0 on almost every day
    got = week_battery(mod, 200)
    # a week of 7 days with K = 0: exactly 7 * 0.1 = 0.7, or 0.7 + 1.0 per day with a part (about 0.7 % of the runs)
    assert (got >= 0.7 - 1e-9).all() and np.mean(np.isclose(got, 0.7)) > 0.97


def test_bus_day_default_is_one_part_per_bus_day(monkeypatch):
    force_factors(monkeypatch)
    mod = bus_day_model(3, 3, use=2.0, cal=0.5)
    mod.n_bus = {}                                                # no n_j given: k = 1
    assert week_battery(mod, 5) == pytest.approx([7 * 2.5] * 5)


def test_bus_day_adds_the_use_of_each_part_and_masks_the_others(monkeypatch):
    force_factors(monkeypatch)
    # two parts with use 1 and 10, k = 2 (B = 2, n_j = 1): every day draws two parts independently;
    # the week is 7 cal + sum of 14 draws, each 1 or 10 with probability 1/2: mean 14 * 5.5 = 77
    mod = make_model(valid_cells=(0,))
    mod.x[0, 1, :] = 1.0
    tab = np.zeros((2, 1, 2, 6))
    tab[:, 0, :, fl.BAT] = np.array([[1.0], [10.0]])
    tab[..., fl.CAL] = 0.2
    mod.tables[(0, "T")] = tab
    mod.n_bus = {0: 1}
    got = week_battery(mod, 20_000)
    assert abs(got.mean() - (7 * 0.2 + 77.0)) < 0.2               # std of one run 4.5 * sqrt(14) = 16.8; of the mean 0.12


# ---------------------------------------------------------------------------
# Mapping of the cells and units of the instance
# ---------------------------------------------------------------------------
def fake_cfg(packs=(8, 4)):
    F = len(packs)
    rho = np.tile([0.0, 1.0, 0.2, 0.15, 0.15], (F, 1))
    rho[:, 0] = [1.0 / p for p in packs]
    return SimpleNamespace(F=F, L=5, M=1, H1=1, H2=2, vehicles_per_mission=np.array([[3, 7]]), cycles=np.ones((F, 5), dtype=int), rho=rho,
                           tau=np.full((F, 5), 100.0), mu_0=np.zeros((F, 5)), replacement_mu=np.zeros((F, 5)),
                           epsilon=np.full((F, 5), 0.001), eligible=np.ones((F, 1), dtype=bool),
                           repair_model=np.full((F, 5), "ardinf", dtype=object))


def test_conversion_to_percent_of_each_limit_and_units():
    from simulator import laws
    cfg = fake_cfg((8, 4))                                       # MAN 18 E (NMC, Si, drive tire R), HESS (LFP, SiC, N)
    sched = dict(H1=1, H2=2, x=np.zeros((2, 2, 3)), m=np.zeros((2, 5, 3)), r=np.zeros((2, 5, 3)),
                 r_cycles=np.zeros((2, 5, 1, 2)))
    mod = fl.model_from_instance(cfg, sched, {}, np.array([5.0, 25.0]), ["83"])
    assert mod.type_name == ["MAN_18_E", "HESS"]
    assert mod.conv[0] == pytest.approx([100 / 0.20, 100 / 0.573, 100 / 17.5, 100 / 17.0, 100 / 17.0])
    assert mod.conv[1, :5].tolist()[:2] == pytest.approx([100 / 0.20, 100 / 0.395])
    assert mod.conv[1, 2] == pytest.approx(100 / 17.5) and mod.conv[1, 3] == pytest.approx(100 / 18.4)
    # units: MAN 18 E has 1 + 1 + 2 + 4 + 4 valid slots; HESS has no drive-2 tires
    assert mod.unit_valid[0].sum() == 12 and mod.unit_valid[1].sum() == 8
    assert not mod.unit_valid[1, fl.UNIT_CELL == fl.DRIVE2].any()
    # Weibull shape by technology, off-mission law c_cal f_cal(max(T, 10 C)) per day (NMC at 5 C uses 10 C)
    assert mod.inv_shape.tolist() == [5.0, 3.0]
    assert mod.off_day[0] == pytest.approx([2.3e-5 * 0.375, 2.3e-5 * 1.0])
    assert mod.off_day[1] == pytest.approx([1.0e-5 * 0.37, 1.0e-5 * 1.0])
    assert mod.n_bus == {0: 7}                                   # the largest demand over the periods of mission 0


def test_damage_table_columns_and_default_seed():
    rows = []
    for block in ("a", "b"):
        for w in (1, 2):
            rows.append(dict(block=block, type="T", week=w, km=1.0, dmu_cyc=0.001 * w, dmu_cal=0.0001,
                             wear_steer_mm=0.1 * w, wear_drive1_mm=0.2, wear_drive2_mm=np.nan,
                             inv_D=1e-6 * w + (block == "b") * 1e-7))
    df = pd.DataFrame(rows)                                       # no seed column: seed 1
    tab = fl.damage_table(df, "T", 2)
    assert tab.shape == (2, 1, 2, 6)
    assert tab[0, 0, 1, fl.BAT] == pytest.approx(0.002) and tab[0, 0, 1, fl.CAL] == pytest.approx(0.0001)
    assert tab[1, 0, 0, fl.INV] == pytest.approx(1e-6 + 1e-7)
    assert tab[0, 0, 1, fl.STEER] == pytest.approx(0.2) and tab[0, 0, 0, fl.DRIVE2] == 0.0
    df2 = df.copy()
    df2["seed"] = 1
    df2 = pd.concat([df2, df2.assign(seed=2)])
    assert fl.damage_table(df2, "T", 2).shape == (2, 2, 2, 6)
    with pytest.raises(ValueError):
        fl.damage_table(df.iloc[:-1], "T", 2)


def test_levels():
    mod = make_model(valid_cells=(0, 1, 2))
    lev = mc.levels(mod)
    assert lev[fl.BAT] == pytest.approx(0.01) and lev[fl.INV] == pytest.approx(0.02)
    assert lev[fl.STEER] == pytest.approx(0.01)                   # the instance's epsilon for one steer tire, not epsilon / n_a


def test_levels_with_the_validators_own_epsilon():
    mod = make_model(valid_cells=(0, 1, 2, 3, 4))
    lev = mc.levels(mod, epsilon=0.03)
    assert lev[fl.BAT] == pytest.approx(0.03) and lev[fl.INV] == pytest.approx(0.04)     # delta + epsilon
    assert all(lev[c] == pytest.approx(0.03) for c in (fl.STEER, 3, 4))
    assert mc.levels(mod)[fl.STEER] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# End to end: an instance of line 83, a hand-built schedule, a synthetic damage.csv
# ---------------------------------------------------------------------------
def test_end_to_end_small_instance(tmp_path):
    pytest.importorskip("h5py")
    inst = tmp_path / "i83.h5"
    out = subprocess.run([sys.executable, BUILD, "--period", "week", "--lines", "83", "--out", str(inst),
                          "--no-check"], capture_output=True, text=True, cwd=REPO)
    if out.returncode != 0:
        pytest.skip("the instance generator did not run: " + out.stderr[-300:])
    from fleet_management.config import load_config, read_input
    icfg = load_config(read_input(str(inst)))
    F, T, H1, H2 = icfg.F, icfg.T, icfg.H1, icfg.H2
    x = np.zeros((F, 2, T))
    x[:, 1, :] = 1.0                                              # every bus on line 83 every week
    x[:4, 1, 5] = 0.0
    x[:4, 0, 5] = 1.0                                             # four buses in the depot in week 6
    m = np.zeros((F, 5, T))
    m[:4, 0, 5] = 1.0                                             # their battery repaired
    r = np.zeros((F, 5, T))
    rc = np.zeros((F, 5, int(icfg.cycles.max()), H2))
    r[:4, 2, 5] = 1.0                                             # and their steer tires replaced (one cycle)
    rc[:4, 2, 0, 5 - H1] = 0.0
    sched_path = tmp_path / "sched83.npz"
    np.savez(sched_path, H1=H1, H2=H2, x=x, m=m, r=r, r_cycles=rc)
    rows = []
    for block in ("b1", "b2", "b3"):
        for seed in (1, 2):
            for w in range(1, 53):
                rows.append(dict(block=block, type="MAN_18_E", seed=seed, week=w, km=150.0, dmu_cyc=1.2e-4,
                                 dmu_cal=2.3e-5, n_cycles=1.0, max_dod=0.5, wear_steer_mm=0.03,
                                 wear_drive1_mm=0.04, wear_drive2_mm=0.04, inv_D=1.0e-4, inv_dTmax=30.0))
    line_dir = tmp_path / "line83"
    line_dir.mkdir()
    pd.DataFrame(rows).to_csv(line_dir / "damage.csv", index=False)
    cfg = dict(line="83", out_dir=str(tmp_path), mc_seed=3)
    summ1 = mc.run(cfg, str(sched_path), str(inst), 5, str(tmp_path))
    folder = tmp_path / "validation" / "sched83"
    for name in ("failures.csv", "montecarlo.csv", "montecarlo.md", "report.md"):
        assert (folder / name).is_file()
    first = pd.read_csv(folder / "montecarlo.csv")
    assert list(first.columns) == ["kind", "repetition", "week", "p", "ci_low", "ci_high", "level"]
    assert set(first["kind"]) == set(fl.KINDS)
    assert ((first["p"] >= 0) & (first["p"] <= 1)).all()
    assert (first["ci_low"] <= first["p"]).all() and (first["p"] <= first["ci_high"]).all()
    assert len(first[first["kind"] == "battery"]) == H1 + int(icfg.cycles.max()) * H2
    assert first.loc[first["kind"] == "tire_steer", "level"].iloc[0] == pytest.approx(0.001)
    assert first.loc[first["kind"] == "inverter", "level"].iloc[0] == pytest.approx(0.011)
    fails = pd.read_csv(folder / "failures.csv")
    assert set(fails["record"]) <= {"first_failure", "action", "max_state"}
    acts = fails[fails["record"] == "action"]
    assert (acts["action"] == "repair").sum() == 4                # four batteries
    assert (acts["action"] == "replacement").sum() == 4 * 2       # four buses, two steer tires each
    assert set(acts["week"]) == {6} and set(acts["repetition"]) == {0}
    # same seed, same outputs
    first_text = (folder / "montecarlo.csv").read_text()
    mc.run(cfg, str(sched_path), str(inst), 5, str(tmp_path))
    assert (folder / "montecarlo.csv").read_text() == first_text
    assert "battery" in summ1 and "tire_steer" in summ1
    mc.run(dict(cfg, validation_name="named"), str(sched_path), str(inst), 2, str(tmp_path))
    assert (tmp_path / "validation" / "named" / "report.md").is_file()      # validation_name sets the folder
