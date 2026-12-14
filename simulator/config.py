"""Configuration of the simulator: sim.yaml (committed) and paths.local.yaml (git-ignored)."""
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SIM_YAML = os.path.join(HERE, "sim.yaml")
PATHS_YAML = os.path.join(HERE, "paths.local.yaml")
TEMPLATE = "simulator/paths.local.yaml.example"
PATH_KEYS = ("twin_data", "out_dir")


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def parse_overrides(items):
    """Dict from a list of 'KEY=VALUE' strings; each value is parsed as a YAML scalar (or flow collection)."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("Option --set needs KEY=VALUE, got '%s'." % item)
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("Option --set needs a key before '=': '%s'." % item)
        out[key] = yaml.safe_load(val)
    return out


def load(line=None, sim_yaml=None, paths_yaml=None, overrides=None, tag=None, make_dirs=True):
    """Return the configuration dict.

    Keys of sim.yaml, plus twin_data, out_dir, line_dir (<out_dir>/line<L>, created; with a tag
    <out_dir>/line<L>_<tag>), base_line_dir (<out_dir>/line<L>) and max_events (None: read all events; an integer:
    stop the events reader after that many events). With make_dirs=False the line folder is not created (the step
    validate needs no line). `overrides`: dict of keys of sim.yaml to replace; a key is a dotted path into nested
    mappings, e.g. vehicles.MAN_18_E.gear_ratio (an unknown path is an error); they are kept in cfg["overrides"], the tag in cfg["tag"].
    """
    sim_yaml = sim_yaml or SIM_YAML
    paths_yaml = paths_yaml or PATHS_YAML
    cfg = _read_yaml(sim_yaml)
    overrides = dict(overrides or {})
    for key, val in overrides.items():
        parts = key.split(".")
        if parts[0] not in cfg:
            raise KeyError("Option --set: '%s' is not a key of sim.yaml (top-level keys: %s)."
                           % (key, ", ".join(sorted(cfg))))
        node = cfg
        for i, part in enumerate(parts[:-1]):
            if not isinstance(node, dict) or part not in node:
                raise KeyError("Option --set: '%s' is not a path of sim.yaml (no key '%s')."
                               % (key, ".".join(parts[:i + 1])))
            node = node[part]
            if not isinstance(node, dict):
                raise KeyError("Option --set: '%s' is not a path of sim.yaml ('%s' is not a mapping)."
                               % (key, ".".join(parts[:i + 1])))
        if parts[-1] not in node:
            raise KeyError("Option --set: '%s' is not a path of sim.yaml (no key '%s' under '%s')."
                           % (key, parts[-1], ".".join(parts[:-1])))
        node[parts[-1]] = val
    cfg["overrides"] = overrides
    cfg["tag"] = tag
    check_montecarlo_keys(cfg)
    if not os.path.isfile(paths_yaml):
        raise FileNotFoundError(
            "Missing %s. Copy the template %s to that name and fill in the two keys %s."
            % (paths_yaml, TEMPLATE, ", ".join(PATH_KEYS)))
    paths = _read_yaml(paths_yaml)
    for key in PATH_KEYS:
        if not paths.get(key):
            raise KeyError("Key '%s' is missing in %s. See the template %s." % (key, paths_yaml, TEMPLATE))
    cfg["twin_data"] = str(paths["twin_data"])
    cfg["out_dir"] = str(paths["out_dir"])
    cfg["max_events"] = paths.get("max_events")
    if line is not None:
        cfg["line"] = line
    cfg["line"] = str(cfg["line"])
    cfg["base_line_dir"] = os.path.join(cfg["out_dir"], "line" + cfg["line"])
    cfg["line_dir"] = cfg["base_line_dir"] + ("_" + str(tag) if tag else "")
    if make_dirs:
        os.makedirs(cfg["line_dir"], exist_ok=True)
    return cfg


def check_montecarlo_keys(cfg):
    """Errors for a wrong value of the keys of the seeds, the Monte Carlo runs and the factor laws (spec, Parameters).

    n_seeds, n_runs: integers of at least 1; mc_seed: an integer; the two coefficients of variation: positive
    numbers; inverter_weibull_shape: a mapping with a positive shape for each of Si and SiC. A key that is absent
    is not an error here (sim.yaml holds the defaults)."""
    for key in ("n_seeds", "n_runs"):
        if key in cfg and (isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 1):
            raise ValueError("Key '%s' of sim.yaml must be an integer of at least 1, got %r." % (key, cfg[key]))
    if "mc_seed" in cfg and (isinstance(cfg["mc_seed"], bool) or not isinstance(cfg["mc_seed"], int)):
        raise ValueError("Key 'mc_seed' of sim.yaml must be an integer, got %r." % (cfg["mc_seed"],))
    for key in ("battery_factor_cv", "tire_factor_cv"):
        if key in cfg and (isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or cfg[key] <= 0):
            raise ValueError("Key '%s' of sim.yaml must be a positive number, got %r." % (key, cfg[key]))
    if "inverter_weibull_shape" in cfg:
        w = cfg["inverter_weibull_shape"]
        if not isinstance(w, dict) or not all(
                k in w and isinstance(w[k], (int, float)) and not isinstance(w[k], bool) and w[k] > 0
                for k in ("Si", "SiC")):
            raise ValueError("Key 'inverter_weibull_shape' of sim.yaml must map Si and SiC to positive numbers, "
                             "got %r." % (w,))


def seeds(cfg):
    """The SUMO seeds of the line: 1, ..., n_seeds (1 when the key is absent)."""
    return list(range(1, int(cfg.get("n_seeds", 1)) + 1))


def load_spread_sigma(cfg):
    """sigma_n of the load factor of a departure (spec 0.10, Parameters): key load_spread_sigma, default 0.25."""
    s = float(cfg.get("load_spread_sigma", 0.25))
    if s < 0:
        raise ValueError("Key 'load_spread_sigma' of sim.yaml must be >= 0, got %r." % (s,))
    return s


def seed_folder(seed):
    """Name of the folder of the SUMO run with this seed, inside sumo/."""
    return "seed%d" % int(seed)


def seed_dir(cfg, seed):
    """Folder of the SUMO run of a seed in the line folder: <line folder>/sumo/seed<s>."""
    return os.path.join(cfg["line_dir"], "sumo", seed_folder(seed))


def fcd_path(cfg, seed):
    """Floating car data of a seed (the untagged line folder's when a tagged run lacks it)."""
    return in_path(cfg, os.path.join("sumo", seed_folder(seed), "fcd.xml.gz"))


def out_path(cfg, name):
    """Path of a file in the line folder."""
    return os.path.join(cfg["line_dir"], name)


def in_path(cfg, name):
    """Path to read an earlier output: the line folder's file, or the untagged line folder's when a tagged run
    lacks it (the line folder's path if neither exists)."""
    p = os.path.join(cfg["line_dir"], name)
    base = cfg.get("base_line_dir")
    if not os.path.exists(p) and base and base != cfg["line_dir"]:
        q = os.path.join(base, name)
        if os.path.exists(q):
            return q
    return p


def append_report(cfg, title, lines):
    """Write the section '## title' of report.md in the line folder.

    A section with the same title is replaced, the others stay. `lines` is a list of strings.
    """
    path = out_path(cfg, "report.md")
    sections = []
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for part in text.split("\n## ")[0:]:
            part = part.strip("\n")
            if not part:
                continue
            if part.startswith("## "):
                part = part[3:]
            if part.startswith("# "):
                continue
            sections.append(part)
    body = title + "\n" + "\n".join("- " + s for s in lines)
    replaced = False
    for i, part in enumerate(sections):
        if part.split("\n", 1)[0] == title:
            sections[i] = body
            replaced = True
    if not replaced:
        sections.append(body)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Report of line %s\n\n" % cfg["line"])
        f.write("\n\n".join("## " + s for s in sections) + "\n")


SOURCE_NOTE = "case_study/vehicle_parameters.md"


def need(d, key, where="sim.yaml"):
    """d[key], or a clear error when the key is missing or null (a value to fill in from the vehicle parameters)."""
    if key not in d or d[key] is None:
        raise ValueError("Key '%s' of %s is missing or null; fill it in from %s." % (key, where, SOURCE_NOTE))
    return d[key]


def vehicle(cfg, type_key):
    """The vehicle parameters of a bus type (a dict; its null values are caught by `need` when used)."""
    vs = cfg.get("vehicles") or {}
    if type_key not in vs or vs[type_key] is None:
        raise ValueError("No entry '%s' under 'vehicles' in sim.yaml; fill it in from %s." % (type_key, SOURCE_NOTE))
    return vs[type_key]
