"""Break the identity of identical buses of an HDF5 case-study instance by a tiny amount.

Usage:
    python perturb_instance.py IN.h5 OUT.h5 --target increments|costs [--eps 1e-3] [--rank class|global]

The classes of identical buses are those of the model (cfg.symmetry_classes of load_config, the classes that
add_symmetry_rows and --vehicle-groups-by-class of solve_case.py use). With --rank class (default), bus i of a
class of size n, at rank k (0-based, in index order), gets the factor 1 + eps * k / n; a bus alone in its class
gets the factor 1. The classes also separate buses that differ only in a start state, whose matrix rows stay
identical. With --rank global, bus i of F gets the factor 1 + eps * i / F, so every bus has its own factor.

  --target increments (T1, a change of the matrix): the mean increments per mission, mu and mu_trans, and per
      off-mission period, mu_off and mu_off_trans, of every component of bus i are multiplied by its factor.
  --target costs (T2, a change of the objective only): the repair costs C_R and the replacement costs C_rep of
      bus i are multiplied by its factor. C_D is a scalar of the input and is left unchanged.

Every other key of the file is copied unchanged (attributes included). The checks of the end run on the arrays
that load_config returns for IN and OUT, and fail with an AssertionError.
"""
import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from fleet_management.config import load_config, read_input        # noqa: E402

TARGETS = {
    "increments": ("mu", "mu_trans", "mu_off", "mu_off_trans"),
    "costs": ("C_R", "C_rep"),
}
# Arrays of the loaded config that are computed from the scaled ones (not compared in check 2).
DERIVED = {"increments": {"range_mu"}, "costs": set()}


def factors_of(cfg, eps, rank="class"):
    """Per-bus factors 1 + eps r_i and the list of the classes (size >= 2) of the model.

    rank "class": r_i = (rank of i in its class) / (size of its class), 0 for a bus alone in its class.
    rank "global": r_i = i / F for every bus i (0-based).
    """
    r = np.zeros(cfg.F)
    if rank == "global":
        r = np.arange(cfg.F) / cfg.F
    else:
        for members in cfg.symmetry_classes:
            for k, i in enumerate(members):
                r[i] = k / len(members)
    return 1.0 + eps * r, [list(c) for c in cfg.symmetry_classes]


def perturb(path_in, path_out, target, eps, rank="class"):
    keys = TARGETS[target]
    data = read_input(path_in)
    cfg = load_config(dict(data))
    factor, classes = factors_of(cfg, eps, rank)
    sizes = sorted((len(c) for c in classes), reverse=True)
    print(f"classes of identical buses (size >= 2): {len(classes)}; sizes {sizes}; "
          f"buses in a class {sum(sizes)} of F = {cfg.F}")
    shutil.copyfile(path_in, path_out)
    scaled = []
    with h5py.File(path_out, "r+") as f:
        for key in keys:
            if key not in f:
                print(f"key {key}: absent in the file, not scaled")
                continue
            if not isinstance(f[key], h5py.Dataset) or f[key].ndim < 2 or f[key].shape[0] != cfg.F:
                raise ValueError(f"key {key} is not a per-bus array (first axis F = {cfg.F}); shape "
                                 f"{getattr(f[key], 'shape', None)}")
            old = f[key][()]
            f[key][...] = old * factor.reshape((cfg.F,) + (1,) * (old.ndim - 1))
            scaled.append((key, old.shape))
    for key, shape in scaled:
        print(f"scaled key {key} {shape} by 1 + {eps:g} r_i")
    if target == "costs":
        print("C_D is a scalar of the input: left unchanged")
    check(path_in, path_out, target, eps, rank)
    return scaled


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind == "f")


def check(path_in, path_out, target, eps, rank="class"):
    keys = TARGETS[target]
    data_in, data_out = read_input(path_in), read_input(path_out)
    cfg_in, cfg_out = load_config(dict(data_in)), load_config(dict(data_out))
    factor, classes = factors_of(cfg_in, eps, rank)
    F = cfg_in.F
    # raw file: only the scaled keys differ
    assert set(data_in) == set(data_out), "the keys of the file changed"
    for key in data_in:
        if key not in keys:
            assert same(data_in[key], data_out[key]), f"check 2 (file): key {key} changed"
    # (1) the scaled arrays of the loaded config equal IN times the factor
    for key in keys:
        a, b = getattr(cfg_in, key), getattr(cfg_out, key)
        if a is None:
            assert b is None, f"check 1: {key} appears in OUT only"
            continue
        want = a * factor.reshape((F,) + (1,) * (a.ndim - 1))
        assert a.shape == b.shape, f"check 1: shape of {key} changed"
        ok = np.allclose(b, want, rtol=1e-12, atol=0.0, equal_nan=True)
        assert ok, f"check 1: {key} of OUT differs from IN * (1 + eps r_i)"
    print(f"check 1 passed: {', '.join(keys)} of OUT = IN * (1 + eps r_i) to 1e-12 relative")
    # (2) every other bus-indexed or global array of the loaded config is identical
    skip = set(keys) | DERIVED[target] | {"symmetry_classes"}
    n = 0
    for name, v in sorted(vars(cfg_in).items()):
        if name in skip:
            continue
        w = getattr(cfg_out, name)
        if isinstance(v, np.ndarray):
            assert isinstance(w, np.ndarray) and v.shape == w.shape and same(v, w), f"check 2: {name} changed"
            n += 1
        elif not isinstance(v, (list, dict)) and v is not None:
            assert v == w or (v != v and w != w), f"check 2: {name} changed"
            n += 1
    print(f"check 2 passed: {n} other arrays and scalars of the loaded config are identical "
          f"(derived arrays not compared: {sorted(DERIVED[target]) or 'none'})")
    # (3) within each class of IN, no two buses are identical any more in the scaled arrays
    def row(cfg, i):
        parts = [np.nan_to_num(np.asarray(getattr(cfg, k)[i], dtype=float), nan=-9.99e99).ravel()
                 for k in keys if getattr(cfg, k) is not None]
        return np.concatenate(parts).tobytes()
    for members in classes:
        rows = [row(cfg_in, i) for i in members]
        assert len(set(rows)) == 1, f"class {members} was not identical in IN on the scaled arrays"
        rows_out = [row(cfg_out, i) for i in members]
        assert len(set(rows_out)) == len(members), f"check 3: two buses of class {members} are still identical"
    if rank == "global":
        rows_all = [row(cfg_out, i) for i in range(F)]
        assert len(set(rows_all)) == F, "check 3: two buses of the fleet are still identical (rank global)"
        print(f"check 3 (global) passed: all {F} buses of the fleet are pairwise different in "
              f"{', '.join(keys)}")
    print(f"check 3 passed: in each of the {len(classes)} classes no two buses are identical in "
          f"{', '.join(keys)}; model classes of OUT: {len(cfg_out.symmetry_classes)} "
          f"(sizes {sorted((len(c) for c in cfg_out.symmetry_classes), reverse=True)})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--target", required=True, choices=sorted(TARGETS))
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--rank", choices=("class", "global"), default="class",
                   help="class: r_i = rank in the model class / class size; global: r_i = i / F")
    a = p.parse_args()
    if a.eps <= 0:
        raise SystemExit("--eps must be > 0")
    for path in (a.input, a.output):
        if Path(path).suffix.lower() not in (".h5", ".hdf5"):
            raise SystemExit(f"{path}: only HDF5 files are supported")
    if Path(a.input).resolve() == Path(a.output).resolve():
        raise SystemExit("the output must differ from the input")
    perturb(a.input, a.output, a.target, a.eps, a.rank)


if __name__ == "__main__":
    main()
