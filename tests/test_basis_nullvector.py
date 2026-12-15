"""Tests of the linear algebra of basis_nullvector.py with synthetic matrices (no gurobipy)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"))
from basis_nullvector import smallest_singular, mass_summary      # noqa: E402


def test_two_close_columns_give_the_null_vector():
    n = 60
    rng = np.random.default_rng(3)
    A = sp.random(n, n, density=0.08, random_state=3, format="lil") + sp.identity(n) * 3.0
    A = sp.lil_matrix(A)
    A[:, 11] = A[:, 7].toarray() + 1e-8 * rng.standard_normal((n, 1))
    res = smallest_singular(sp.csc_matrix(A), k=2)
    v = res["V"][:, 0]
    assert not res["singular"]
    assert v[7] ** 2 + v[11] ** 2 > 0.99 * np.sum(v ** 2)
    assert v[7] * v[11] < 0
    assert res["sigma"][0] < 1e-6 < res["sigma"][1]
    order, n90 = mass_summary(v)
    assert n90 <= 2


def test_diagonal_matrix():
    d = np.array([5.0, 2.0, 0.25, 7.0, 3.0, 1.0, 4.0, 6.0])
    res = smallest_singular(sp.diags(d).tocsc(), k=1)
    assert abs(res["sigma"][0] - 0.25) < 1e-9
    assert abs(res["sigma_max"] - 7.0) < 1e-6
    assert abs(res["V"][2, 0]) > 0.999


def test_ascending_singular_values():
    d = np.array([1.0, 10.0, 0.1, 100.0, 0.5, 20.0, 3.0, 50.0, 0.01, 7.0])
    res = smallest_singular(sp.diags(d).tocsc(), k=3)
    sigma = res["sigma"]
    assert len(sigma) == 3
    assert np.all(np.diff(sigma) > 0)
    assert np.allclose(sigma, [0.01, 0.1, 0.5], rtol=1e-6)


def test_exactly_singular_is_reported():
    B = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    res = smallest_singular(B, k=1)
    assert res["singular"]
