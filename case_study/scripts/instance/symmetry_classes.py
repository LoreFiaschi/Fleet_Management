"""Classes of identical buses of a case-study input: buses whose data are equal in every bus-indexed array.

Two such buses can swap their whole schedules without changing any row or the cost, so every class of
size n gives a symmetric group S_n. Prints the classes, their sizes, and log10 of the group order.
Usage: python case_study/scripts/instance/symmetry_classes.py <input>

The function classes_ignoring_initial_states is also used by solve_case.py (option --vehicle-groups-by-type).
"""
import collections
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from fleet_management.config import load_config, read_input        # noqa: E402

INITIAL_STATE_NAMES = ("mu_0", "v_0", "R_0", "cgf_0", "K_0", "anchor_mu_0", "anchor_v_0", "anchor_R_0", "anchor_K_0")


def per_bus_arrays(cfg):
    """Names of the bus-indexed arrays of cfg (first axis of length F), except d."""
    return [name for name, value in sorted(vars(cfg).items())
            if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == cfg.F and name != "d"]


def signature(cfg, per_bus, i, skip=()):
    h = hashlib.sha1()
    for name in per_bus:
        if name in skip:
            continue
        a = np.asarray(getattr(cfg, name)[i])
        h.update(name.encode())
        h.update(np.ascontiguousarray(a.astype(str) if a.dtype.kind in "OUS" else np.nan_to_num(a.astype(float), nan=-9.99e99)).tobytes())
    return h.hexdigest()


def classes_of(cfg, skip=()):
    """Classes (lists of bus indices, ordered by first member) of buses equal in every bus-indexed array not in skip."""
    per_bus = per_bus_arrays(cfg)
    classes = collections.defaultdict(list)
    for i in range(cfg.F):
        classes[signature(cfg, per_bus, i, skip)].append(i)
    return sorted(classes.values(), key=lambda v: v[0])


def classes_ignoring_initial_states(cfg):
    """Classes of buses equal in every bus-indexed array except the initial states and their anchors."""
    return classes_of(cfg, skip=INITIAL_STATE_NAMES)


def report(cfg, title, skip=()):
    classes = classes_of(cfg, skip)
    sizes = sorted((len(v) for v in classes), reverse=True)
    log_order = sum(math.log10(math.factorial(n)) for n in sizes)
    print(f"\n{title}: {len(classes)} classes; sizes {sizes}; group order 10^{log_order:.1f}")
    for v in classes:
        if len(v) > 1:
            print("   ", v)


if __name__ == "__main__":
    cfg = load_config(read_input(sys.argv[1]))
    print("bus-indexed arrays compared:", len(per_bus_arrays(cfg)))
    report(cfg, "Exact classes (all data)")
    init = [n for n in per_bus_arrays(cfg) if n in INITIAL_STATE_NAMES]
    report(cfg, f"Classes if the initial states were equal within a type (ignoring {init})", skip=INITIAL_STATE_NAMES)
