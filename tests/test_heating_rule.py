"""The heating rule of the MAN types (case_study/instance_design.md, section 8; source B9 of bus_types_vbz.md): below
7 C the electric HVAC energy is 0.84 / 44 kWh/km, at 7 C and above and for the HESS type the old function holds.

Synthetic lines and series only. No Gurobi is needed.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "case_study" / "scripts" / "instance" / "build_instance.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the folder case_study is missing")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LINE = dict(theta=1.0, theta_up=1.0, v=18.0, s=2.0, L=[200.0, 150.0, 100.0], n=[5, 3, 2], peak=20.0, K=1200.0,
            rho=0.2, x=0.5, G={"Si": 1.0, "SiC": 1.0})


@pytest.fixture(scope="module")
def bi():
    spec = importlib.util.spec_from_file_location("build_instance_heating", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def old_p_hvac(bi, temp):
    return 4.8 + 0.48 * max(0.0, 10.0 - temp)


def test_constants(bi):
    assert bi.HP_KWH_PER_KM == pytest.approx(0.84 / 44.0) and bi.HP_KWH_PER_KM == pytest.approx(0.0191, abs=5e-5)
    assert bi.HP_T_DIESEL == 7.0
    assert set(bi.HP_TYPES) == {t["name"] for t in bi.TYPES if t["short"].startswith("MAN")}


@pytest.mark.parametrize("name", ["MAN Lion's City 12 E", "MAN Lion's City 18 E"])
@pytest.mark.parametrize("temp", [-10.0, 0.0, 6.99])
def test_man_below_7_degrees_uses_the_heat_pump(bi, name, temp):
    v = 18.0
    assert bi.p_hvac(temp, name, v) == pytest.approx(0.84 / 44.0 * v)
    assert bi.p_hvac(temp, name, v) / v == pytest.approx(0.84 / 44.0)       # kWh/km


@pytest.mark.parametrize("name", ["MAN Lion's City 12 E", "MAN Lion's City 18 E"])
@pytest.mark.parametrize("temp", [7.0, 8.5, 10.0, 25.0])
def test_man_at_7_degrees_and_above_is_unchanged(bi, name, temp):
    assert bi.p_hvac(temp, name, 18.0) == pytest.approx(old_p_hvac(bi, temp))


@pytest.mark.parametrize("temp", [-10.0, 0.0, 6.99, 7.0, 10.0, 25.0])
def test_hess_and_the_call_without_type_are_unchanged(bi, temp):
    assert bi.p_hvac(temp, "HESS lighTram 10 Plug", 18.0) == pytest.approx(old_p_hvac(bi, temp))
    assert bi.p_hvac(temp) == pytest.approx(old_p_hvac(bi, temp))


def test_energy_per_km_week_follows_the_rule(bi):
    man = next(t for t in bi.TYPES if t["short"] == "MAN 12 E")
    hess = next(t for t in bi.TYPES if t["short"] == "HESS")
    for t in (man, hess):
        w = bi.PAX_MASS * (bi.LOAD_SHARE * LINE["peak"]) / t["mass"]
        base = t["mass"] / bi.MAN12_MASS * (bi.E0 + bi.K_THETA * LINE["theta"]) * (1.0 + w)
        for temp in (-5.0, 6.9, 7.0, 12.0):
            hp = t is man and temp < 7.0
            hv = 0.84 / 44.0 if hp else old_p_hvac(bi, temp) / LINE["v"]
            assert bi.energy_per_km_week(t, LINE, temp) == pytest.approx(base + hv)


def test_the_simulator_uses_the_same_function(bi):
    from simulator import config, energy, laws
    assert laws.p_hvac(0.0, "MAN Lion's City 18 E", 18.0) == pytest.approx(0.84 / 44.0 * 18.0)
    lines = laws.read_lines()
    v = lines["83"]["v"]
    # one standing row of one hour with Ptr = 0 and a bus with no auxiliary power: P^b is the HVAC power
    t_man = {"name": "MAN Lion's City 18 E", "short": "MAN 18 E", "mass": 10000.0, "e_nom": 1000.0}
    t_hess = {"name": "HESS lighTram 10 Plug", "short": "HESS", "mass": 10000.0, "e_nom": 1000.0}
    vp = {"aux_kw": 0.0}
    cfg = {"line": "83", "hvac_standing": True, "depot_xy": [0.0, 0.0], "deadhead_detour": 1.0, "soc_start": 1.0,
           "soc_min": 0.2, "depot_charge_kw": 100.0, "charge_eff": 0.9, "terminus_charge_kw": None,
           "fcd_period_s": 3600.0, "deadhead_speed_kmh": 36.0}
    s = pd.DataFrame({"t": [0.0], "Ptr": [0.0], "x": [0.0], "y": [0.0], "dist_m": [1000.0], "terminus": [0]})
    for temp, name_t, want in ((0.0, t_man, 0.84 / 44.0 * v), (7.0, t_man, old_p_hvac(bi, 7.0)),
                               (0.0, t_hess, old_p_hvac(bi, 0.0))):
        r = energy.block_energy(s, vp, temp, cfg, name_t)
        assert r["pb"][0] == pytest.approx(want)
    assert np.isclose(energy.block_energy(s, vp, 0.0, cfg, t_man)["e_hvac_moving_kwh"], 0.84 / 44.0 * v)
