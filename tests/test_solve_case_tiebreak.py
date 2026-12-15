"""The pure parts of --tie-break and of the start filling of solve_case.py (no Gurobi)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance" / "solve_case.py"
spec = importlib.util.spec_from_file_location("solve_case_tiebreak", SCRIPT)
solve_case = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve_case)


def test_factors_range_and_reproducibility():
    f = solve_case.tiebreak_factors(1000, 1e-3, 5)
    assert f.shape == (1000,)
    assert f.min() >= 1.0 and f.max() < 1.0 + 1e-3
    assert len(set(f.tolist())) > 990
    assert np.array_equal(f, solve_case.tiebreak_factors(1000, 1e-3, 5))
    assert not np.array_equal(f, solve_case.tiebreak_factors(1000, 1e-3, 6))


def test_parse_tie_break():
    assert solve_case.parse_tie_break("1e-4") == (1e-4, 0)
    assert solve_case.parse_tie_break("0.001,7") == (0.001, 7)
    with pytest.raises(SystemExit):
        solve_case.parse_tie_break("0")
    with pytest.raises(SystemExit):
        solve_case.parse_tie_break("a,b")


def test_true_bound_formula():
    # K = 10, EPS = 0.01, perturbed bound 111 -> 10 + 101 / 1.01 = 110
    assert solve_case.true_bound(111.0, 10.0, 0.01) == pytest.approx(110.0)
    assert solve_case.true_bound(5.0, 0.0, 0.5) == pytest.approx(10.0 / 3.0)
    for b in (10.0, 50.0, 1e4):                     # B_pert >= K: the true bound is not above it
        assert solve_case.true_bound(b, 10.0, 0.01) <= b
    assert solve_case.true_bound(float("inf"), 1.0, 0.1) == float("inf")


def test_true_bound_is_valid_on_random_instances():
    rng = np.random.default_rng(1)
    c = rng.random(50) * 10
    eps = 1e-2
    f = solve_case.tiebreak_factors(50, eps, 3)
    k = 2.0
    for _ in range(20):
        x = rng.integers(0, 2, 50).astype(float)
        true = solve_case.true_cost(c, x, k)
        pert = k + float(np.dot(c * f, x))
        assert true <= pert <= k + (1 + eps) * (true - k) + 1e-9
        assert solve_case.true_bound(pert, k, eps) <= true + 1e-9


def test_prepare_start_fills_h_and_filters_keys():
    source = {"x": np.zeros((2, 3, 5)), "m": np.zeros((2, 1, 5)), "K": np.zeros((2, 1, 5)),
              "step_costs": np.zeros(5), "r": np.zeros((2, 1, 5)), "mu": np.zeros((2, 1, 5))}
    out, dropped, filled = solve_case.prepare_start(source, 2, 3)
    assert out["H1"] == 2 and out["H2"] == 3
    assert filled == ["H1", "H2"]
    assert dropped == ["K", "mu", "step_costs"]
    assert sorted(out) == ["H1", "H2", "m", "r", "x"]
    assert "complete_binary_start" not in out
    assert "H1" not in source                       # the input is not changed


def test_prepare_start_keeps_present_h_and_flags():
    source = {"x": np.zeros((1, 2, 4)), "H1": 1, "H2": 3, "complete_binary_start": True, "completion_time_limit": 5.0}
    out, dropped, filled = solve_case.prepare_start(source, 7, 28)
    assert out["H1"] == 1 and out["H2"] == 3
    assert dropped == [] and filled == []
    assert out["complete_binary_start"] is True and out["completion_time_limit"] == 5.0
