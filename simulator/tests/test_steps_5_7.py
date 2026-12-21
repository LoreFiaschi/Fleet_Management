"""End-to-end test of steps 5 to 7 on a tiny synthetic line folder: two blocks of one type, 400 s of synthetic
floating car data each, synthetic vehicle parameters. energy.run, then damage.run (which also writes check57.*)."""
import gzip
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import config, damage, energy  # noqa: E402

VP = {"frontal_area_m2": 7.0, "cd": 0.6, "crr": 0.008, "rot_mass_factor": 0.05, "eta_drive": 0.9,
      "eta_regen": 0.8, "regen_max_kw": 150.0, "traction_max_kw": 1000.0, "aux_kw": 5.0, "capacity_pax": 100, "driven_axles": None,
      "motors": [{"p_max_kw": 160.0, "t_max_nm": 1400.0, "share": 0.4}, {"p_max_kw": 240.0, "t_max_nm": 2100.0, "share": 0.6}],
      "gear_ratio": 8.17, "wheel_radius_m": 0.465, "eta_gear": 0.95, "eta_motor": 0.92,
      "v_dc": 600.0, "cos_phi": 0.9, "f_sw_hz": 4000.0, "vce0": 1.0,
      "rce": 0.005, "vf0": 1.0, "rf": 0.004, "e_sw_j": 0.05, "e_rr_j": 0.02, "i_ref": 400.0, "v_ref": 600.0,
      "kv": 1.3, "foster_igbt": [[0.05, 0.1], [0.1, 1.0]], "foster_diode": [[0.06, 0.1], [0.12, 1.0]],
      "dT_cool": 5.0, "min_turn_radius_m": 10.0}
CFG = {"line": "83", "load_spread_sigma": 0.0, "pax_mass_kg": 68.0, "rho_air": 1.2, "g": 9.81, "hvac_standing": True,
       "depot_xy": [0.0, 0.0], "deadhead_detour": 1.3, "deadhead_speed_kmh": 25.0, "soc_start": 1.0, "soc_min": 0.0,
       "depot_charge_kw": 150.0, "charge_eff": 0.9, "terminus_charge_kw": None, "fcd_period_s": 1,
       "curvature_window_m": 10.0, "dTj_min": 1.0, "vehicles": {"MAN_18_E": VP}}


def position(t):
    """Distance (m) of a bus with v = 4 + 4 sin(2 pi t / 80): 1600 m in 400 s."""
    w = 2 * math.pi / 80
    return 4 * t - (4 / w) * (math.cos(w * t) - 1)


def fcd_text(trips):
    rows = ['<fcd-export>']
    for vid, t0 in trips:
        w = 2 * math.pi / 80
        for k in range(401):
            s = position(k)
            v = 4 + 4 * math.sin(w * k)
            a = 4 * w * math.cos(w * k)
            lane, pos = ("L1_0", s) if s < 1000 else ("L2_0", s - 1000)
            rows.append('<timestep time="%.2f"><vehicle id="%s" x="%.2f" y="%.2f" z="0" speed="%.4f" '
                        'acceleration="%.4f" slope="1.0" lane="%s" pos="%.3f"/></timestep>'
                        % (t0 + k, vid, 100 + s, 30 * math.sin(s / 150), v, a, lane, pos))
    rows.append('</fcd-export>')
    return "\n".join(rows)


def build_line_folder(out_dir):
    d = out_dir / "line83"
    (d / "sumo" / "seed1").mkdir(parents=True)
    pd.DataFrame({"bus": [1, 2], "order": [0, 0], "departure_id": ["d1", "d2"], "route_id": ["RA", "RA"],
                  "dep_s": [3600, 3700], "arr_s": [4000, 4100], "from_terminus": "T1", "to_terminus": "T2",
                  "layover_before_s": [np.nan, np.nan]}).to_csv(d / "blocks.csv", index=False)
    pd.DataFrame({"departure_id": ["d1", "d2"], "route_id": "RA", "first_stop": "S1", "last_stop": "S3",
                  "dep_s": [3600, 3700], "arr_s": [4000, 4100], "dep_source": "events",
                  "arr_source": "events"}).to_csv(d / "trips.csv", index=False)
    pd.DataFrame({"route_id": "RA", "order": [0, 1], "link_id": ["L1", "L2"], "length_m": 1000.0,
                  "freespeed_mps": 13.9, "speed_factor": 1.0, "traffic_light": False, "lanes": 1,
                  "from_node": ["n0", "n1"], "to_node": ["n1", "n2"], "x_from": 0.0, "y_from": 0.0, "z_from": 0.0,
                  "x_to": 0.0, "y_to": 0.0, "z_to": 0.0, "grade": 0.0, "z_missing": 0}).to_csv(
        d / "segments.csv", index=False)
    pd.DataFrame({"route_id": "RA", "order": [0, 1], "stop_id": ["S1", "S2"], "link_id": ["L1", "L2"],
                  "dist_m": [1000.0, 2000.0], "arr_offset_s": 0, "dep_offset_s": 0}).to_csv(
        d / "stops.csv", index=False)
    pd.DataFrame({"route": ["RA", "RA"], "stop": ["S1", "S2"], "hour": 1, "departures": 2, "mean": [20.0, 30.0],
                  "maximum": [25.0, 30.0], "stop_order": [0, 1]}).to_csv(d / "loads.csv", index=False)
    with gzip.open(d / "sumo" / "seed1" / "fcd.xml.gz", "wt", encoding="utf-8") as f:
        f.write(fcd_text([("d1", 3600), ("d2", 3700)]))
    return d


def test_steps_5_to_7_end_to_end(tmp_path):
    d = build_line_folder(tmp_path)
    cfg = dict(CFG, line_dir=str(d), out_dir=str(tmp_path))
    en = energy.run(cfg)
    assert len(en) == 2 * 1 * 52
    assert (d / "energy.csv").is_file() and (d / "blocks_km.csv").is_file()
    assert len(list((d / "blockseries").glob("*.csv.gz"))) == 2
    assert np.isfinite(en[["km", "E_kwh", "e_kwh_per_km", "soc_min", "soc_end", "charge_h"]].to_numpy()).all()
    assert (en["E_kwh"] > 0).all()

    damage.run(cfg, cfg["line"], os.path.dirname(cfg["line_dir"]))
    for name in ("damage.csv", "check57.csv", "check57.md"):
        assert (d / name).is_file(), name
    dm = pd.read_csv(d / "damage.csv")
    assert len(dm) == 2 * 1 * 52
    num = dm.select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert len(pd.read_csv(d / "check57.csv")) > 0
    assert (d / "series").is_dir() and len(list((d / "series").glob("*.csv.gz"))) > 0
