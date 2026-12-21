"""The degradation laws and bus types of the instance generator, imported and not copied.

`case_study/scripts/instance/build_instance.py` is loaded by its path relative to the repository.
This module exposes its names (TYPES, USABLE_SHARE, RESTRICTED_LINES, PAX_MASS, G_ACC, SAMPLE_WEEKS,
p_hvac (with the heat-pump rule of the MAN types: HP_TYPES, HP_T_DIESEL, HP_KWH_PER_KM), read_weekly_temperature, read_lines, eligibility, energy_per_km_week, battery_increment_week,
inverter_increment_week, k_efc, f_cal, nf, axle_q, tire_kind, C_CAL, K_THICKNESS, TIRE_R, F_BEB, ...),
plus `types_for_line` and `type_key`.
"""
import importlib.util
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_INSTANCE = os.path.join(REPO, "case_study", "scripts", "instance", "build_instance.py")
_MODULE = "fleet_build_instance"


def _load():
    if _MODULE in sys.modules:
        return sys.modules[_MODULE]
    spec = importlib.util.spec_from_file_location(_MODULE, BUILD_INSTANCE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = mod          # dataclass-like code in the module may look itself up
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(_MODULE, None)
        raise
    return mod


_bi = _load()

NAMES = ("TYPES", "USABLE_SHARE", "RESTRICTED_LINES", "PAX_MASS", "G_ACC", "SAMPLE_WEEKS", "p_hvac",
         "read_weekly_temperature", "read_lines", "eligibility", "energy_per_km_week", "battery_increment_week",
         "inverter_increment_week", "k_efc", "f_cal", "nf", "axle_q", "tire_kind", "C_CAL", "K_THICKNESS",
         "TIRE_R", "F_BEB", "STEER", "DRIVE1", "DRIVE2", "T_ANN", "WEEKS", "LINES",
         "GAMMA_BETA", "TIRE_ETA", "TIRE_TAU", "tire_increment_week", "HP_TYPES", "HP_T_DIESEL", "HP_KWH_PER_KM")
for _n in NAMES:
    globals()[_n] = getattr(_bi, _n)


def type_key(t):
    """Short name of a bus type used in file names and in sim.yaml: 'MAN 18 E' -> 'MAN_18_E'."""
    return t["short"].replace(" ", "_")


def types_for_line(line):
    """The TYPES dicts that may serve the line: only the MAN 18 E (two driven axles) on a restricted line."""
    if str(line) in RESTRICTED_LINES:
        return [t for t in TYPES if t["axles"] != 1]
    return list(TYPES)
