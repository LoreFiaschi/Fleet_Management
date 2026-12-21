"""Tests of the SUMO seeds (spec 0.8): steps 4 to 7 over n_seeds runs, and the step validate.

Synthetic files only. Steps 5 to 7 run on the tiny line folder of test_steps_5_7 with two seeds; the step
validate runs against a stub of simulator.montecarlo."""
import gzip
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import __main__ as cli  # noqa: E402
from simulator import config, damage, energy  # noqa: E402
from simulator.tests.test_steps_5_7 import CFG, build_line_folder, fcd_text  # noqa: E402


def two_seed_line(tmp_path):
    d = build_line_folder(tmp_path)
    (d / "sumo" / "seed2").mkdir()
    with gzip.open(d / "sumo" / "seed2" / "fcd.xml.gz", "wt", encoding="utf-8") as f:
        f.write(fcd_text([("d1", 3610), ("d2", 3710)]))     # the same drive cycles, 10 s later
    return d


def test_seed_helpers():
    assert config.seeds({"n_seeds": 3}) == [1, 2, 3] and config.seeds({}) == [1]
    assert config.seed_folder(7) == "seed7"
    cfg = {"line_dir": os.path.join("x", "line83")}
    assert config.fcd_path(cfg, 2) == os.path.join("x", "line83", "sumo", "seed2", "fcd.xml.gz")
    with open(config.SIM_YAML, encoding="utf-8") as f:
        import yaml
        sim = yaml.safe_load(f)
    assert (sim["n_seeds"], sim["n_runs"], sim["mc_seed"]) == (10, 1000, 1)
    assert (sim["battery_factor_cv"], sim["tire_factor_cv"]) == (0.29, 0.30)
    assert sim["inverter_weibull_shape"] == {"Si": 5, "SiC": 3}
    config.check_montecarlo_keys(sim)


@pytest.mark.parametrize("key,value", [("n_seeds", 0), ("n_runs", 1.5), ("mc_seed", "a"), ("battery_factor_cv", -1),
                                       ("tire_factor_cv", 0), ("inverter_weibull_shape", {"Si": 5})])
def test_wrong_montecarlo_keys_are_errors(key, value):
    with pytest.raises(ValueError, match=key):
        config.check_montecarlo_keys({key: value})


def test_two_seeds_give_two_sets_of_series_and_rows(tmp_path):
    d = two_seed_line(tmp_path)
    cfg = dict(CFG, line_dir=str(d), out_dir=str(tmp_path), n_seeds=2)
    en = energy.run(cfg)
    names = sorted(p.name for p in (d / "blockseries").glob("*.csv.gz"))
    assert names == ["1_MAN_18_E_s1.csv.gz", "1_MAN_18_E_s2.csv.gz", "2_MAN_18_E_s1.csv.gz", "2_MAN_18_E_s2.csv.gz"]
    assert list(en.columns)[:3] == ["block", "type", "seed"] and sorted(en["seed"].unique()) == [1, 2]
    assert len(en) == 2 * 1 * 2 * 52
    km = pd.read_csv(d / "blocks_km.csv")
    assert len(km) == 4 and sorted(km["seed"]) == [1, 1, 2, 2]
    assert "seeds: 2" in (d / "report.md").read_text(encoding="utf-8")


def test_damage_has_a_seed_column_and_pools_the_seeds(tmp_path, monkeypatch):
    d = two_seed_line(tmp_path)
    cfg = dict(CFG, line_dir=str(d), out_dir=str(tmp_path), n_seeds=2)
    energy.run(cfg)
    calls = []
    real = damage.scale_k
    monkeypatch.setattr(damage, "scale_k", lambda raw, rate, km=None: calls.append(len(raw)) or real(raw, rate, km))
    damage.run(cfg, cfg["line"], str(tmp_path))
    assert calls == [4]                                   # k_a once per type, over 2 blocks x 2 seeds
    dm = pd.read_csv(d / "damage.csv")
    assert list(dm.columns)[:4] == ["block", "type", "seed", "week"]
    assert len(dm) == 2 * 1 * 2 * 52                      # blocks x types x seeds x weeks
    assert set(dm["seed"]) == {1, 2} and set(dm["week"]) == set(range(1, 53))
    assert np.isfinite(dm.select_dtypes("number").to_numpy()).all()
    # equal drive cycles: the two seeds give equal rows
    a = dm[dm["seed"] == 1].drop(columns="seed").reset_index(drop=True)
    b = dm[dm["seed"] == 2].drop(columns="seed").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # the samples of series/ come from the first block of seed 1 only
    files = sorted(p.name for p in (d / "series").glob("*.csv.gz"))
    assert files and all(f.startswith("1_MAN_18_E_w") for f in files)
    # check57: rows per seed and pooled
    c = pd.read_csv(d / "check57.csv", dtype={"seed": str})
    assert set(c["seed"]) == {"1", "2", "all"}
    one = c[(c["seed"] == "1") & (c["week"] == 1) & (c["quantity"] == "flagged_blocks")]["median"].iloc[0]
    pooled = c[(c["seed"] == "all") & (c["week"] == 1) & (c["quantity"] == "flagged_blocks")]["median"].iloc[0]
    assert pooled == 2 * one                              # the pooled count runs over block-seeds
    md = (d / "check57.md").read_text(encoding="utf-8")
    assert "blocks and the seeds" in md and "## MAN_18_E, week" in md


def test_damage_reads_a_blocks_km_without_the_seed_column(tmp_path):
    d = build_line_folder(tmp_path)
    cfg = dict(CFG, line_dir=str(d), out_dir=str(tmp_path), n_seeds=1)
    energy.run(cfg)
    km = pd.read_csv(d / "blocks_km.csv").drop(columns="seed")
    km.to_csv(d / "blocks_km.csv", index=False)
    damage.run(cfg, cfg["line"], str(tmp_path))
    assert set(pd.read_csv(d / "damage.csv")["seed"]) == {1}


# ---- the step validate ----------------------------------------------------------------------

@pytest.fixture
def stub(tmp_path, monkeypatch):
    paths = tmp_path / "paths.yaml"
    out = tmp_path / "out"
    paths.write_text("twin_data: '%s'\nout_dir: '%s'\n" % (tmp_path.as_posix(), out.as_posix()), encoding="utf-8")
    monkeypatch.setattr(config, "PATHS_YAML", str(paths))
    calls = []
    mod = types.ModuleType("simulator.montecarlo")
    mod.run = lambda *a, **k: calls.append((a, k)) or {"ok": True}
    monkeypatch.setitem(sys.modules, "simulator.montecarlo", mod)
    import simulator
    monkeypatch.setattr(simulator, "montecarlo", mod, raising=False)    # `from . import montecarlo` reads the attribute
    (tmp_path / "plan_a.npz").write_bytes(b"x")
    (tmp_path / "inst.h5").write_bytes(b"x")
    return tmp_path, out, calls


def test_validate_defaults(stub):
    tmp, out, calls = stub
    rc = cli.main(["validate", "--line", "-", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5")])
    assert rc == 0 and len(calls) == 1
    (cfg, sched, inst, n_runs, out_dir), _ = calls[0]
    assert sched == str(tmp / "plan_a.npz") and inst == str(tmp / "inst.h5")
    assert n_runs == cfg["n_runs"] == 1000
    assert os.path.normpath(out_dir) == os.path.normpath(str(out)) and cfg["validation_name"] == "plan_a"
    assert "schedule_lines" not in cfg
    assert not out.exists() or not any(p.name.startswith("line") for p in out.iterdir())      # no line folder for validate


def test_validate_options(stub):
    tmp, out, calls = stub
    cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"),
              "--runs", "7", "--name", "second", "--lines", "83, 31", "--set", "mc_seed=5"])
    (cfg, _, _, n_runs, out_dir), _ = calls[0]
    assert n_runs == 7 and cfg["mc_seed"] == 5 and cfg["validation_name"] == "second"
    assert cfg["schedule_lines"] == ["83", "31"] and os.path.normpath(out_dir) == os.path.normpath(str(out))


def test_validate_epsilon_option(stub):
    tmp, out, calls = stub
    base = ["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5")]
    cli.main(base)
    assert calls[-1][1]["epsilon"] is None
    cli.main(base + ["--epsilon", "0.02"])
    assert calls[-1][1]["epsilon"] == 0.02
    with pytest.raises(SystemExit):
        cli.main(base + ["--epsilon", "0"])


def test_nested_set_of_a_number_and_of_a_list(stub):
    tmp, out, calls = stub
    cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"),
              "--set", "vehicles.MAN_18_E.cd=0.55", "--set", "vehicles.MAN_18_E.driven_axles=[[0.011, 0.002], [0.07, 0.13]]"])
    cfg = calls[0][0][0]
    assert cfg["vehicles"]["MAN_18_E"]["cd"] == 0.55
    assert cfg["vehicles"]["MAN_18_E"]["driven_axles"] == [[0.011, 0.002], [0.07, 0.13]]
    assert cfg["overrides"]["vehicles.MAN_18_E.cd"] == 0.55
    with pytest.raises(KeyError, match="vehicles.MAN_18_E.no_such"):
        cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"),
                  "--set", "vehicles.MAN_18_E.no_such=1"])
    with pytest.raises(KeyError, match="vehicles.NO_BUS.cd"):
        cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"),
                  "--set", "vehicles.NO_BUS.cd=1"])
    with pytest.raises(KeyError, match="nokey.x"):
        config.load("83", overrides={"nokey.x": 1})


def test_validate_tag_reads_the_tagged_damage_csv(stub):
    """The real montecarlo.run, up to the point where it reads damage.csv (it then fails on the stub instance)."""
    tmp, out, calls = stub
    cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"), "--tag", "t1"])
    cfg = calls[0][0][0]
    assert cfg["tag"] == "t1" and cfg["validation_name"] == "plan_a_t1"
    cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"), "--tag", "t1",
              "--name", "mine"])
    assert calls[1][0][0]["validation_name"] == "mine"


def test_montecarlo_locates_the_tagged_damage_csv(tmp_path, monkeypatch):
    import types as _t
    from simulator import montecarlo
    out = tmp_path / "out"
    for sub in ("line83", "line83_t1", "line31"):
        (out / sub).mkdir(parents=True)
    (out / "line83" / "damage.csv").write_text("block,type\nb,T\n", encoding="utf-8")
    (out / "line83_t1" / "damage.csv").write_text("block,type\nbt,T\n", encoding="utf-8")
    (out / "line31" / "damage.csv").write_text("block,type\nb31,T\n", encoding="utf-8")
    seen = {}

    class Stop(Exception):
        pass

    def fake_model(icfg, sched, dfs, *a, **k):
        seen.update(dfs)
        raise Stop

    monkeypatch.setattr(montecarlo.fl, "model_from_instance", fake_model)
    monkeypatch.setattr(montecarlo, "pd", pd)
    import fleet_management.config as fc
    monkeypatch.setattr(fc, "load_config", lambda raw: _t.SimpleNamespace(H1=1, H2=1, M=2))
    monkeypatch.setattr(fc, "read_input", lambda p: None)
    monkeypatch.setattr(montecarlo.np, "load", lambda *a, **k: _FakeNpz())
    from simulator import laws
    monkeypatch.setattr(laws, "read_weekly_temperature", lambda: None)
    for tag, want83 in ((None, "b"), ("t1", "bt")):
        seen.clear()
        cfg = {"out_dir": str(out), "schedule_lines": ["83", "31"], "tag": tag, "validation_name": "v"}
        with pytest.raises(Stop):
            montecarlo.run(cfg, "s.npz", "i.h5", 1, str(out))
        assert seen["83"]["block"].iloc[0] == want83 and seen["31"]["block"].iloc[0] == "b31"


class _FakeNpz(dict):
    def __init__(self):
        super().__init__(H1=np.array(1), H2=np.array(1), x=np.ones((1, 3, 1)), m=0, r=0, r_cycles=0)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_validate_errors(stub):
    tmp, out, calls = stub
    with pytest.raises(SystemExit, match="--schedule"):
        cli.main(["validate", "--instance", str(tmp / "inst.h5")])
    with pytest.raises(SystemExit, match="--instance"):
        cli.main(["validate", "--schedule", str(tmp / "plan_a.npz")])
    with pytest.raises(SystemExit, match="does not exist"):
        cli.main(["validate", "--schedule", str(tmp / "no.npz"), "--instance", str(tmp / "inst.h5")])
    with pytest.raises(SystemExit, match="at least 1"):
        cli.main(["validate", "--schedule", str(tmp / "plan_a.npz"), "--instance", str(tmp / "inst.h5"),
                  "--runs", "0"])
    assert calls == []


def test_the_other_steps_do_not_need_montecarlo():
    import importlib
    src = open(cli.__file__, encoding="utf-8").read()
    assert "from . import montecarlo" in src and src.index("def run_validate") < src.index("from . import montecarlo")
    assert importlib.import_module("simulator.__main__") is cli
