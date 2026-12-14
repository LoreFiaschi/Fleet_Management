"""Tests of the per-departure load factor (simulator specification 0.10, step 5). Synthetic data only."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulator import config, energy, loads  # noqa: E402

N = 20000


def draws(nbar, sigma=0.25, seed=1):
    return np.array([loads.load_factor(seed, "dep%d" % i, nbar, sigma) for i in range(N)])


@pytest.mark.parametrize("nbar, cv", [(5.0, 0.51), (40.0, 0.30)])
def test_mean_one_and_cv(nbar, cv):
    # cv^2 = 0.25^2 + 1/nbar: 0.2625 (cv 0.512) and 0.0875 (cv 0.296); standard error of the mean about cv / sqrt(N)
    f = draws(nbar)
    assert f.mean() == pytest.approx(1.0, abs=0.02)
    assert f.std() / f.mean() == pytest.approx(cv, abs=0.02)


def test_factor_is_one_without_load_or_spread():
    assert loads.load_factor(3, "d", 0.0, 0.25) == 1.0
    assert loads.load_factor(3, "d", 12.0, 0.0) == 1.0


def test_same_seed_and_departure_same_factor_and_other_seeds_differ():
    assert loads.load_factor(2, "d7", 10.0, 0.25) == loads.load_factor(2, "d7", 10.0, 0.25)
    vals = {loads.load_factor(s, "d7", 10.0, 0.25) for s in range(1, 11)}
    assert len(vals) == 10
    assert loads.load_factor(1, "d7", 10.0, 0.25) != loads.load_factor(1, "d8", 10.0, 0.25)


def test_factor_is_stable_across_python_runs():
    # fixed by the SHA-256 seeding: the value must not depend on the process (no hash() of a str)
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); from simulator import loads; "
            "print(repr(loads.load_factor(4, 'dep9', 8.0, 0.25)))" % ROOT)
    out = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONHASHSEED=str(h))).stdout.strip() for h in (1, 2)]
    assert out[0] == out[1] == repr(loads.load_factor(4, "dep9", 8.0, 0.25))


def test_config_default_and_check():
    assert config.load_spread_sigma({}) == 0.25
    assert config.load_spread_sigma({"load_spread_sigma": 0}) == 0.0
    with pytest.raises(ValueError):
        config.load_spread_sigma({"load_spread_sigma": -1})


def test_summary_line():
    df = pd.DataFrame({"departure": ["a", "b"], "seed": [1, 1], "nbar": [1.0, 1.0], "factor": [0.5, 1.5]})
    line = energy.factor_summary(df)
    assert "mean 1.000" in line and "coefficient of variation 0.707" in line
