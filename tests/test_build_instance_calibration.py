"""The option --calibration DIR [--aggregation mean|quantile|max] of the instance generator
(case_study/scripts/instance/build_instance.py; spec/simulator_spec.tex, "Step 10: degradation calibration").

The calibration files are synthetic and written by the tests. No Gurobi is needed.
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "case_study" / "scripts" / "instance" / "build_instance.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the folder case_study is missing")

BAT, INV, STEER, DRIVE1, DRIVE2 = range(5)
HEADER = ["type", "line", "week", "component", "n", "m", "s2", "q", "dmax", "dmin", "mu_mean", "mu_quantile", "mu_max",
          "V", "beta_mean", "beta_quantile", "beta_max", "b"]
KEYS = {BAT: "battery", INV: "inverter", STEER: "tire_steer", DRIVE1: "tire_drive1", DRIVE2: "tire_drive2"}


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("build_instance_cal", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mu_of(comp, week, agg):
    """Synthetic mu^A of a component and week (the three aggregations differ)."""
    base = {BAT: 4e-3, INV: 2e-2, STEER: 0.8, DRIVE1: 1.1, DRIVE2: 1.3}[comp] * (1.0 + 0.01 * week)
    return base * {"mean": 1.0, "quantile": 1.5, "max": 2.0}[agg]


def beta_of(week, agg):
    return 30.0 + week + {"mean": 0.0, "quantile": 100.0, "max": 200.0}[agg]


def b_of(week):
    return 3e-2 * (1.0 + 0.02 * week)


def eta_of(axle, agg):
    return {"steer": 0.11, "drive1": 0.13, "drive2": 0.17}[axle] * {"mean": 1.0, "quantile": 1.2, "max": 1.5}[agg]


def write_calibration(folder, rows_for, with_eta=True):
    """rows_for: list of (type key, line, component index); every week 1..52 is written."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "calibration.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for tk, ln, c in rows_for:
            for wk in range(1, 53):
                vals = {a: mu_of(c, wk, a) for a in ("mean", "quantile", "max")}
                beta = [beta_of(wk, a) for a in ("mean", "quantile", "max")] if c == BAT else [""] * 3
                b = b_of(wk) if c == INV else ""
                w.writerow([tk, ln, wk, KEYS[c], 100, 0, 0, 0, 0, 0, vals["mean"], vals["quantile"], vals["max"], 0] + beta + [b])
    with open(folder / "eta.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "axle", "eta_mean", "eta_quantile", "eta_max"])
        for ax in (("steer", "drive1", "drive2") if with_eta else ()):
            w.writerow(["MAN_18_E", ax, *[eta_of(ax, a) for a in ("mean", "quantile", "max")]])
        for ax in (("steer", "drive1") if with_eta else ()):
            w.writerow(["MAN_12_E", ax, *[eta_of(ax, a) / 2 for a in ("mean", "quantile", "max")]])


CAL_ROWS = [("MAN_18_E", "70", c) for c in range(5)] + [("MAN_12_E", "89", BAT), ("MAN_12_E", "89", INV)]


def build_with(module, out, extra=()):
    args = module.parse_args(["--period", "week", "--H1", "13", "--out", str(out), "--no-check", *extra])
    args.fleet_rule = None
    return module.build(args)


@pytest.fixture(scope="module")
def default(module, tmp_path_factory):
    return build_with(module, tmp_path_factory.mktemp("d") / "w.h5")


@pytest.fixture(scope="module")
def cal_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cal")
    write_calibration(d, CAL_ROWS)
    return d


def calibrated(module, cal_dir, tmp_path_factory, agg="mean"):
    out = tmp_path_factory.mktemp("c") / "confidential" / "w.h5"
    extra = ["--calibration", str(cal_dir)] + ([] if agg == "mean" else ["--aggregation", agg])
    return build_with(module, out, extra)


def bus(module, short):
    """Index of the first bus of a type."""
    i = 0
    for t in module.TYPES:
        if t["short"] == short:
            return i
        i += t["n"]
    raise KeyError(short)


def test_calibrated_cells_take_mu_scaled_as_the_generators_own(module, cal_dir, default, tmp_path_factory):
    data0, ctx0 = default
    data, ctx = calibrated(module, cal_dir, tmp_path_factory)
    mu, mu0 = np.array(data["mu"], dtype=float), np.array(data0["mu"], dtype=float)
    i, j = bus(module, "MAN 18 E"), module.LINES.index("70")
    for c in (BAT, INV, STEER, DRIVE1, DRIVE2):
        f = 100.0 / ctx["orig"]["tau"][i, c]
        expected = np.array([mu_of(c, wk, "mean") for wk in range(1, 53)]) * f
        assert mu[i, c, j] == pytest.approx(expected, rel=1e-8)
        assert not np.allclose(mu[i, c, j], mu0[i, c, j])
    # the buses of the type have the same profile; the same type on another line keeps the generator's value
    i2 = i + 1
    assert (mu[i2, BAT, j] == mu[i, BAT, j]).all()
    j2 = module.LINES.index("89")
    assert np.allclose(mu[i, :, j2], mu0[i, :, j2])
    # the transitory profile uses the weeks 40..52 of the year
    mu_t = np.array(data["mu_trans"], dtype=float)
    f = 100.0 / ctx["orig"]["tau"][i, BAT]
    assert mu_t[i, BAT, j] == pytest.approx([mu_of(BAT, wk, "mean") * f for wk in range(40, 53)], rel=1e-8)


def test_pairs_without_a_row_and_other_types_keep_the_generators_values(module, cal_dir, default, tmp_path_factory):
    data0, _ = default
    data, _ = calibrated(module, cal_dir, tmp_path_factory)
    for key in ("mu_off", "mu_0", "replacement_mu", "tau", "C_R", "C_rep", "gamma_beta_off", "mu_off_trans", "cycles"):
        assert np.array_equal(np.array(data[key], dtype=float), np.array(data0[key], dtype=float), equal_nan=True), key
    hess = bus(module, "HESS")
    for key in ("mu", "cgf", "mu_trans", "cgf_trans"):
        a, a0 = np.array(data[key], dtype=float), np.array(data0[key], dtype=float)
        assert np.array_equal(a[hess], a0[hess], equal_nan=True), key
    # MAN 12 E: calibrated only on line 89, battery and inverter
    i, j89, j70 = bus(module, "MAN 12 E"), module.LINES.index("89"), module.LINES.index("70")
    mu, mu0 = np.array(data["mu"], dtype=float), np.array(data0["mu"], dtype=float)
    assert not np.allclose(mu[i, BAT, j89], mu0[i, BAT, j89])
    assert np.array_equal(mu[i, STEER, j89], mu0[i, STEER, j89])
    assert np.array_equal(mu[i, :, j70], mu0[i, :, j70])


def test_battery_gamma_beta_is_an_array_with_beta_and_the_generators_rate_elsewhere(module, cal_dir, default, tmp_path_factory):
    data0, _ = default
    data, ctx = calibrated(module, cal_dir, tmp_path_factory)
    gb, gbt = np.array(data["gamma_beta"], dtype=float), np.array(data["gamma_beta_trans"], dtype=float)
    F, M = data["F"], data["M"]
    assert gb.shape == (F, 5, M, 52) and gbt.shape == (F, 5, M, 13)
    i, j, j2 = bus(module, "MAN 18 E"), module.LINES.index("70"), module.LINES.index("89")
    f = 100.0 / ctx["orig"]["tau"][i, BAT]
    assert gb[i, BAT, j] == pytest.approx([beta_of(wk, "mean") / f for wk in range(1, 53)], rel=1e-8)
    assert gbt[i, BAT, j] == pytest.approx([beta_of(wk, "mean") / f for wk in range(40, 53)], rel=1e-8)
    assert gb[i, BAT, j2] == pytest.approx(module.GAMMA_BETA / f, rel=1e-8)
    assert np.isnan(gb[:, INV:]).all()                                        # only the battery cells apply
    assert np.array_equal(np.array(data["gamma_beta_off"], dtype=float), np.array(data0["gamma_beta_off"], dtype=float),
                          equal_nan=True)
    assert np.array(data0["gamma_beta"], dtype=float).shape == (F, 5)         # default: one rate per cell


def test_inverter_support_b_and_the_cgf_computed_from_it(module, cal_dir, default, tmp_path_factory):
    data0, ctx0 = default
    data, ctx = calibrated(module, cal_dir, tmp_path_factory)
    k = [t["short"] for t in module.TYPES].index("MAN 18 E")
    i, j = bus(module, "MAN 18 E"), module.LINES.index("70")
    f = 100.0 / ctx["orig"]["tau"][i, INV]
    mu = np.array(data["mu"], dtype=float)[i, INV, j]
    b = np.array([b_of(wk) for wk in range(1, 53)]) * f
    rho = ctx["lines"]["70"]["rho"]
    s_p = ctx["inv_info"][k]["s_pct"]
    assert np.array(data["cgf"], dtype=float)[i, INV, j] == pytest.approx(s_p * mu + s_p ** 2 * rho * b ** 2 / 8.0, rel=1e-7)
    assert s_p != pytest.approx(ctx0["inv_info"][k]["s_pct"])                 # s follows the calibrated mean and support
    # a line without a row: the generator's support (INV_SUPPORT times the generator's own mu) and its CGF
    j2 = module.LINES.index("89")
    mu0 = np.array(data0["mu"], dtype=float)[i, INV, j2]
    b0 = mu0 * module.INV_SUPPORT["Si"]
    rho2 = ctx["lines"]["89"]["rho"]
    assert np.array(data["cgf"], dtype=float)[i, INV, j2] == pytest.approx(s_p * mu0 + s_p ** 2 * rho2 * b0 ** 2 / 8.0, rel=1e-7)


def test_tire_eta_of_the_cell_is_eta_of_type_and_axle(module, cal_dir, default, tmp_path_factory):
    data0, _ = default
    data, _ = calibrated(module, cal_dir, tmp_path_factory)
    eta, eta0 = np.array(data["eta"], dtype=float), np.array(data0["eta"], dtype=float)
    i18, i12, ih = bus(module, "MAN 18 E"), bus(module, "MAN 12 E"), bus(module, "HESS")
    for ax, c in (("steer", STEER), ("drive1", DRIVE1), ("drive2", DRIVE2)):
        assert (eta[i18:i18 + 28, c] == pytest.approx(eta_of(ax, "mean"), rel=1e-8))
    assert (eta[i12:i12 + 22, STEER] == pytest.approx(eta_of("steer", "mean") / 2, rel=1e-8))
    assert (eta[i12:i12 + 22, DRIVE2] == eta0[i12:i12 + 22, DRIVE2]).all()    # inert cell: the generator's value
    assert (eta[ih:ih + 15] == eta0[ih:ih + 15])[~np.isnan(eta0[ih:ih + 15])].all()
    assert np.array_equal(eta[:, BAT], eta0[:, BAT], equal_nan=True)


@pytest.mark.parametrize("agg", ["mean", "quantile", "max"])
def test_aggregation_selects_the_columns(module, cal_dir, default, tmp_path_factory, agg):
    data, ctx = calibrated(module, cal_dir, tmp_path_factory, agg)
    assert ctx["calib"]["aggregation"] == agg
    i, j = bus(module, "MAN 18 E"), module.LINES.index("70")
    f = 100.0 / ctx["orig"]["tau"][i, BAT]
    assert np.array(data["mu"], dtype=float)[i, BAT, j, 4] == pytest.approx(mu_of(BAT, 5, agg) * f, rel=1e-8)
    assert np.array(data["gamma_beta"], dtype=float)[i, BAT, j, 4] == pytest.approx(beta_of(5, agg) / f, rel=1e-8)
    assert np.array(data["eta"], dtype=float)[i, STEER] == pytest.approx(eta_of("steer", agg), rel=1e-8)


def test_the_path_guard_stops_before_writing(module, cal_dir, tmp_path, capsys):
    out = tmp_path / "public" / "w.h5"
    assert module.main(["--period", "week", "--out", str(out), "--no-check", "--calibration", str(cal_dir)]) == 2
    assert "confidential" in capsys.readouterr().out
    assert not out.parent.exists()
    out_ok = tmp_path / "confidential" / "w.h5"
    assert module.main(["--period", "week", "--out", str(out_ok), "--no-check", "--calibration", str(cal_dir)]) == 0
    text = (out_ok.parent / "w_report.md").read_text(encoding="utf-8")
    assert str(cal_dir) in text and "Aggregation: mean" in text
    assert "calibration (52/52)" in text and "generator" in text
    with pytest.raises(SystemExit):                                           # the daily mode has no calibration
        module.parse_args(["--H1", "7", "--H2", "7", "--out", str(out_ok), "--calibration", str(cal_dir)])


def test_the_default_build_is_unchanged(module, default, tmp_path_factory):
    """No option: the file has the old gamma_beta shape; an empty calibration folder gives the default arrays."""
    data0, _ = default
    assert np.array(data0["gamma_beta"], dtype=float).shape == (data0["F"], 5)
    assert "gamma_beta_trans" not in data0
    empty = tmp_path_factory.mktemp("empty")
    write_calibration(empty, [], with_eta=False)
    data, _ = calibrated(module, empty, tmp_path_factory)
    for key, v in data0.items():
        if key == "gamma_beta":
            continue
        assert data[key] == v, key
    # the calibrated file holds a gamma_beta array whose entries equal the generator's rate at every battery cell
    gb = np.array(data["gamma_beta"], dtype=float)
    g0 = np.array(data0["gamma_beta"], dtype=float)
    assert np.allclose(gb[:, BAT], g0[:, BAT][:, None, None], rtol=1e-8)
