"""The per-component table of the LP-only summary of solve_case.py, on a tiny synthetic case (no Gurobi)."""
import importlib.util
import math
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance" / "solve_case.py"
spec = importlib.util.spec_from_file_location("solve_case_lp_table", SCRIPT)
solve_case = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve_case)


def test_component_table_small_case():
    # one bus, two components, three days
    r_val = {(0, 0, 0): 0.0, (0, 0, 1): 0.5, (0, 0, 2): 1.0, (0, 1, 1): 1e-9}
    r_obj = {key: 100.0 for key in r_val}
    m_val = {(0, 0, 1): 0.25, (0, 0, 2): 0.0}
    z_val = {(0, 0, 1): 2.0, (0, 0, 2): 1.0}
    z_obj = {key: 10.0 for key in z_val}
    mu = {(0, 0, 0): 5.0, (0, 0, 1): 3.0, (0, 0, 2): 1.0, (0, 1, 0): 1.0, (0, 1, 1): 1.0}
    caps = {(0, 0): ("mu", 10.0)}
    state = {"mu": mu}
    rows = solve_case.component_table(["battery", "tire"], r_val, r_obj, m_val, z_val, z_obj, mu, caps, state)
    bat, tire = rows
    assert math.isclose(bat["repl_cost"], 150.0)
    assert math.isclose(bat["repair_cost"], 30.0)
    assert bat["repl"][:3] == (3, 1, 1) and math.isclose(bat["repl"][3], 1.5) and math.isclose(bat["repl"][4], 0.5)
    assert bat["rep"][:3] == (2, 1, 0) and math.isclose(bat["rep"][4], 0.25)
    assert math.isclose(bat["z_sum"], 3.0)
    assert math.isclose(bat["drop_repl"], 2.0 + 2.0)       # days 1 and 2: drops 2 and 2
    assert math.isclose(bat["peak_ratio"], 0.5)
    assert tire["repl"][:3] == (1, 0, 0) and math.isnan(tire["repl"][4])
    assert tire["drop_repl"] == 0.0 and math.isnan(tire["peak_ratio"])
    lines = solve_case.format_component_table(rows)
    assert len(lines) == 4 and "battery" in lines[2]
