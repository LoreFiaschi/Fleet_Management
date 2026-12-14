"""Tests of the consistency plot (plot.py). Synthetic data only; hand-computed values."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from simulator import failures as fl
from simulator import plot


def two_week_model():
    """One bus, H1 = 1, H2 = 2, C_max = 1 (three weeks). Week 0 (transitory): mission. Week 1: depot, battery
    repaired. Week 2: mission, steer tires replaced at its start."""
    F, H1, H2, M, L = 1, 1, 2, 1, 5
    valid = np.zeros((F, fl.U), dtype=bool)
    for c in (fl.BAT, fl.INV, fl.STEER):
        valid[:, fl.UNIT_CELL == c] = True
    mod = fl.Model(
        x=np.zeros((F, M + 1, 3)), m=np.zeros((F, L, 3)), r=np.zeros((F, L, 3)), rc=np.zeros((F, L, 1, H2)),
        cycles=np.ones((F, L), dtype=int), H1=H1, H2=H2, mu0=np.zeros((F, L)), new=np.zeros((F, L)),
        rho=np.full((F, L), 0.5), conv=np.ones((F, L)), unit_valid=valid, inv_tau=np.ones(F),
        inv_shape=np.full(F, 5.0), off_day=np.zeros((F, H2)), tables={}, type_name=["T"], epsilon=np.full((F, L), 0.01),
        lines=["L"])
    mod.x[0, 1, 0] = 1.0
    mod.x[0, 0, 1] = 1.0
    mod.x[0, 1, 2] = 1.0
    mod.mu0[0, fl.BAT], mod.mu0[0, fl.STEER] = 10.0, 20.0
    mod.m[0, fl.BAT, 1] = 1.0
    mod.r[0, fl.STEER, 2] = 1.0
    mod.rc[0, fl.STEER, 0, 1] = 1.0
    tab = np.zeros((1, 1, 2, 5))
    tab[0, 0, :, fl.BAT] = [3.0, 4.0]          # daily fade in the year weeks 0 and 1
    tab[0, 0, :, fl.STEER] = [1.0, 12.0]
    mod.tables[(0, "T")] = tab
    mod.off_day[0] = [0.5, 1.0]
    return mod


def sched_of(mod):
    return dict(H1=mod.H1, H2=mod.H2, x=mod.x, m=mod.m, r=mod.r, r_cycles=mod.rc)


@pytest.fixture
def lib(monkeypatch):
    """A stand-in for the library's config and quantities: the battery's mean grows by 2 in week 0 and 3 in week 2, a
    repair halves it, the row is mu <= 80."""
    cfg = SimpleNamespace(H1=1, H2=2, T=3, cycles=np.ones((1, 5), dtype=int), tau=np.full((1, 5), 100.0), pwl_points=4)
    inc = np.array([[2.0, 0.0, 3.0]])
    monkeypatch.setattr(plot, "_profiles", lambda c: {})
    monkeypatch.setattr(plot, "_cell_quantities", lambda c, i, l, p: [dict(
        q="mu", start=10.0, new=0.0, anchored=False, anchor=float("nan"), factor=0.5, increment=inc,
        off=np.zeros(3), range=100.0)])
    monkeypatch.setattr(plot, "_cell_rows", lambda c, i, l, p: {"kind": "cap", "q": "mu", "cap": 80.0})
    return cfg


def force_factors(monkeypatch):
    monkeypatch.setattr(fl, "draw_gamma_factor", lambda rng, size, cv: np.ones(size))
    monkeypatch.setattr(fl, "draw_ig_factor", lambda rng, size, cv: np.ones(size))


def test_csv_rows_and_columns(lib, monkeypatch, tmp_path):
    force_factors(monkeypatch)
    mod = two_week_model()
    df, meta = plot.build_series(mod, lib, sched_of(mod), 0, fl.BAT, n_runs=3)
    assert list(df.columns) == ["day", "week", "repetition", "sim_run1", "sim_p10", "sim_p50", "sim_p90",
                                "model_mean", "model_row", "cap"]
    assert len(df) == 7 * mod.n_total == 21
    assert df["day"].tolist() == list(range(1, 22))
    assert df["week"].tolist() == [1] * 7 + [1] * 7 + [2] * 7                  # week inside the phase, 1-based
    assert df["repetition"].tolist() == [0] * 7 + [1] * 14
    path = tmp_path / "t.csv"
    plot.write_csv(df, dict(schedule="s", **meta), str(path))
    back, entries = plot.read_csv(str(path))
    assert list(back.columns) == list(df.columns) and len(back) == 21
    assert np.allclose(back["sim_run1"], df["sim_run1"], rtol=1e-5)
    assert entries["bus"] == "1" and entries["row_quantity"] == "mu"


def test_model_mean_equals_hand_recursion(lib, monkeypatch):
    force_factors(monkeypatch)
    mod = two_week_model()
    df, meta = plot.build_series(mod, lib, sched_of(mod), 0, fl.BAT, n_runs=2)
    # transitory week: 10 + 2 = 12 (the loop value y); week 1: repair, 12 / 2 = 6; week 2: 6 + 3 = 9 <= y
    weekly = df["model_mean"].to_numpy().reshape(3, 7)
    assert (weekly == weekly[:, :1]).all()                                    # a step function over the days
    assert weekly[:, 0] == pytest.approx([12.0, 6.0, 9.0])
    assert df["cap"].to_numpy() == pytest.approx(80.0)                          # percent of tau = 100
    assert (df["model_row"] == df["model_mean"]).all() and meta["row_quantity"] == "mu"
    assert meta["converged"]


def test_model_with_a_scaled_tau(lib, monkeypatch):
    force_factors(monkeypatch)
    lib.tau[0, fl.BAT] = 200.0
    mod = two_week_model()
    df, _ = plot.build_series(mod, lib, sched_of(mod), 0, fl.BAT, n_runs=2)
    assert df["model_mean"].to_numpy().reshape(3, 7)[:, 0] == pytest.approx([6.0, 3.0, 4.5])   # percent of tau = 200
    assert df["cap"].iloc[0] == pytest.approx(40.0)


def test_first_run_equals_the_state_of_failures(lib, monkeypatch):
    force_factors(monkeypatch)
    mod = two_week_model()
    df, meta = plot.build_series(mod, lib, sched_of(mod), 0, fl.BAT, n_runs=3)
    want = np.concatenate([10 + 4 * np.arange(1, 8),                            # week 0: 4 a day
                           19 + 0.5 * np.arange(1, 8),                          # week 1: repair 38 -> 19, depot days 0.5
                           22.5 + 4 * np.arange(1, 8)])                         # week 2
    assert df["sim_run1"].to_numpy() == pytest.approx(want)
    assert df["sim_p10"].to_numpy() == pytest.approx(want) and df["sim_p90"].to_numpy() == pytest.approx(want)
    res = fl.run_realisations(mod, np.random.default_rng(1), 3)
    bat = np.nonzero(fl.UNIT_CELL == fl.BAT)[0][0]
    per_rep = df.groupby("repetition")["sim_run1"].max().to_numpy()
    assert per_rep == pytest.approx(res.max_ratio[0, 0, bat, :2] * 100.0)
    assert meta["repairs"] == "7" and meta["replacements"] == "" and meta["failures"] == ""


def test_marks_of_a_tire_cell(lib, monkeypatch):
    force_factors(monkeypatch)
    mod = two_week_model()
    df, meta = plot.build_series(mod, lib, sched_of(mod), 0, fl.STEER, n_runs=2)
    # week 0: 20 + 12 a day, 104 on day 7 (index 6): the failure; week 2: replaced, 12 a day
    assert df["sim_run1"].iloc[:7].tolist() == pytest.approx([32, 44, 56, 68, 80, 92, 104])
    assert meta["failures"] == "7" and meta["replacements"] == "14" and meta["repairs"] == ""
    assert df["sim_run1"].iloc[14:].tolist() == pytest.approx([12 * d for d in range(1, 8)])


def test_trace_changes_no_draw_and_no_result():
    mod = two_week_model()
    a = fl.run_realisations(mod, np.random.default_rng(11), 20)
    trace = fl.Trace(0, fl.BAT)
    b = fl.run_realisations(mod, np.random.default_rng(11), 20, trace=trace)
    assert (a.first_n == b.first_n).all() and (a.max_ratio == b.max_ratio).all() and (a.counts == b.counts).all()
    bat = np.nonzero(fl.UNIT_CELL == fl.BAT)[0][0]
    states = trace.states()
    assert states.shape == (20, 3, 7)
    for rep, weeks in ((0, [0]), (1, [1, 2])):                                  # largest state of each repetition
        assert states[:, weeks, :].max(axis=(1, 2)) == pytest.approx(a.max_ratio[:, 0, bat, rep] * 100.0)


def test_from_csv_draws(lib, monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    force_factors(monkeypatch)
    mod = two_week_model()
    df, meta = plot.build_series(mod, lib, sched_of(mod), 0, fl.STEER, n_runs=4)
    csv_path = tmp_path / "bus1_tires_steer.csv"
    plot.write_csv(df, dict(schedule="sched", **meta), str(csv_path))
    png = tmp_path / "from_csv.png"
    from simulator.__main__ import main
    assert main(["plot", "--from-csv", str(csv_path), "--out", str(png)]) == 0
    assert png.is_file() and png.stat().st_size > 2000
    assert os.path.isfile(plot.run_from_csv(str(csv_path)))                     # default: PNG beside the CSV
    assert (tmp_path / "bus1_tires_steer.png").is_file()


def test_other_row_quantity_is_drawn_in_its_units(tmp_path):
    pytest.importorskip("matplotlib")
    n = 21
    df = pd.DataFrame({c: np.linspace(0, 50, n) for c in plot.COLUMNS})
    df["day"], df["week"], df["repetition"] = np.arange(1, n + 1), np.repeat([1, 2, 1], 7), np.repeat([0, 1, 1], 7)
    df["model_row"], df["cap"] = np.linspace(0, 3, n), 4.0
    png = tmp_path / "k.png"
    plot.draw(df, dict(schedule="s", bus=1, type="T", component="inverter", row_quantity="K", weeks_per_year=52,
                       repairs="0;7", replacements="14", failures="5"), str(png))
    assert png.is_file()


def test_component_names():
    names = ["Battery", "Inverter", "Tires steer", "Tires drive 1", "Tires drive 2"]
    assert plot.find_component(names, "Tires steer") == 2 and plot.find_component(names, "tires_drive_1") == 3
    with pytest.raises(ValueError):
        plot.find_component(names, "Brakes")
