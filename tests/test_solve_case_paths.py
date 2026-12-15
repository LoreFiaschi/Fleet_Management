"""The names of the result files of solve_case.py: one name per run (no Gurobi)."""
import importlib.util
import re
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "case_study" / "scripts" / "instance" / "solve_case.py"
spec = importlib.util.spec_from_file_location("solve_case_paths", SCRIPT)
solve_case = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve_case)


def test_tag_given_wins_over_slurm():
    result, report = solve_case.run_paths(Path("d") / "week.h5", "A1", {"SLURM_JOB_ID": "77"})
    assert result == Path("d") / "week_A1_result.h5"
    assert report == Path("d") / "week_A1_validation.yaml"


def test_slurm_job_id():
    result, report = solve_case.run_paths(Path("d") / "week.h5", None, {"SLURM_JOB_ID": "24916361"})
    assert result.name == "week_24916361_result.h5"
    assert report.name == "week_24916361_validation.yaml"


def test_time_stamp():
    result, report = solve_case.run_paths(Path("d") / "week.h5", None, {})
    assert re.fullmatch(r"week_\d{8}-\d{6}_result\.h5", result.name)
    assert re.fullmatch(r"week_\d{8}-\d{6}_validation\.yaml", report.name)
    assert result.parent == Path("d")
