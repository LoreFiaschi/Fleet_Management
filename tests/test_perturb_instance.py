"""Tests of perturb_instance.py on a tiny synthetic instance with identical vehicles (no gurobipy)."""
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance"))
import perturb_instance as pi                                           # noqa: E402
from fleet_management.config import load_config, read_input             # noqa: E402

F, L, M, H1, H2 = 5, 2, 1, 2, 3


def make_instance(path):
    """Five vehicles, two components: vehicles 0, 1, 2 identical, vehicles 3, 4 identical, all per-vehicle arrays."""
    mu = np.full((F, L, M, H2), 0.05)
    mu[3:] = 0.07
    mu_trans = np.full((F, L, M, H1), 0.06)
    mu_trans[3:] = 0.08
    mu_off = np.full((F, L, H2), 0.01)
    mu_off_trans = np.full((F, L, H1), 0.01)
    with h5py.File(path, "w") as f:
        f.attrs["F"], f.attrs["M"], f.attrs["L"] = F, M, L
        f.attrs["H"] = np.array([H1, H2], dtype=np.int64)
        f.attrs["tau"], f.attrs["epsilon"], f.attrs["rho"] = 1.0, 0.1, 0.5
        f.attrs["C_M"], f.attrs["C_D"] = 1.0, 2.0
        f.attrs["model"] = "gamma"
        f.create_dataset("mu_0", data=np.full((F, L), 0.1))
        f.create_dataset("gamma_beta", data=np.full((F, L, M, H2), 20.0))
        f.create_dataset("mu", data=mu)
        f.create_dataset("mu_trans", data=mu_trans)
        f.create_dataset("gamma_beta_trans", data=np.full((F, L, M, H1), 20.0))
        f.create_dataset("mu_off", data=mu_off)
        f.create_dataset("mu_off_trans", data=mu_off_trans)
        f.attrs["gamma_beta_off"] = 20.0
        C_R = np.full((F, L), 1.0)
        C_R[3:] = 1.5
        C_rep = np.full((F, L), 10.0)
        C_rep[3:] = 12.0
        f.create_dataset("C_R", data=C_R)
        f.create_dataset("C_rep", data=C_rep)
        f.create_dataset("vehicles_per_mission", data=np.full((M, H2), 2))
        f.create_dataset("vehicles_per_mission_trans", data=np.full((M, H1), 2))


@pytest.fixture()
def instance(tmp_path):
    path = tmp_path / "in.h5"
    make_instance(path)
    cfg = load_config(read_input(path))
    assert [len(c) for c in cfg.symmetry_classes] == [3, 2]
    return path


@pytest.mark.parametrize("target", ["increments", "costs"])
def test_perturb_passes_the_checks(instance, tmp_path, target):
    out = tmp_path / f"out_{target}.h5"
    scaled = pi.perturb(instance, out, target, 1e-3)          # the checks run inside and raise on failure
    assert {k for k, _ in scaled} == set(pi.TARGETS[target])
    a, b = load_config(read_input(instance)), load_config(read_input(out))
    r = np.array([0, 1 / 3, 2 / 3, 0, 1 / 2])
    key = "mu" if target == "increments" else "C_rep"
    ratio = (getattr(b, key) / getattr(a, key)).reshape(F, -1)[:, 0]
    assert np.allclose(ratio, 1.0 + 1e-3 * r, rtol=1e-12)
    assert b.C_D == a.C_D
    assert b.symmetry_classes == []


@pytest.mark.parametrize("target", ["increments", "costs"])
def test_rank_global(instance, tmp_path, target):
    out = tmp_path / f"outg_{target}.h5"
    pi.perturb(instance, out, target, 1e-3, rank="global")    # check 3 (whole fleet) runs inside
    a, b = load_config(read_input(instance)), load_config(read_input(out))
    key = "mu" if target == "increments" else "C_rep"
    ratio = (getattr(b, key) / getattr(a, key)).reshape(F, -1)[:, 0]
    assert np.allclose(ratio, 1.0 + 1e-3 * np.arange(F) / F, rtol=1e-12)


def test_other_arrays_untouched(instance, tmp_path):
    out = tmp_path / "out.h5"
    pi.perturb(instance, out, "costs", 1e-3)
    a, b = read_input(instance), read_input(out)
    for key in a:
        if key not in ("C_R", "C_rep"):
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


def test_check_detects_a_wrong_scaling(instance, tmp_path):
    out = tmp_path / "bad.h5"
    pi.perturb(instance, out, "costs", 1e-3)
    with h5py.File(out, "r+") as f:
        f["C_R"][0] *= 1.5
    with pytest.raises(AssertionError):
        pi.check(instance, out, "costs", 1e-3)
