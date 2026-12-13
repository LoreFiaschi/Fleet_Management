"""Configuration of the simulator: sim.yaml (committed) and paths.local.yaml (git-ignored)."""
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_YAML = os.path.join(HERE, "sim.yaml")
PATHS_YAML = os.path.join(HERE, "paths.local.yaml")
TEMPLATE = "simulator/paths.local.yaml.example"
PATH_KEYS = ("twin_data", "out_dir")


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def load(line=None, sim_yaml=None, paths_yaml=None):
    """Return the configuration dict.

    Keys of sim.yaml, plus twin_data, out_dir, line_dir (<out_dir>/line<L>, created) and
    max_events (None: read all events; an integer: stop the events reader after that many events).
    """
    sim_yaml = sim_yaml or SIM_YAML
    paths_yaml = paths_yaml or PATHS_YAML
    cfg = _read_yaml(sim_yaml)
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
    cfg["line_dir"] = os.path.join(cfg["out_dir"], "line" + cfg["line"])
    os.makedirs(cfg["line_dir"], exist_ok=True)
    return cfg


def out_path(cfg, name):
    """Path of a file in the line folder."""
    return os.path.join(cfg["line_dir"], name)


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
