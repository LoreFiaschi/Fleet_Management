"""Solve one case-study input with fleet_management and check the result.

Usage: python solve_case.py INPUT [--time-limit SECONDS] [--threads N]

The result file is written beside the input, with the suffix _result.h5. The script runs
the structural validator on it and prints the summary. It needs Gurobi to solve.
"""
import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Solve one case-study input and validate the result.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--time-limit", type=float, default=3600.0, help="Gurobi time limit in seconds")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    args = parser.parse_args()

    from fleet_management.config import read_input
    from fleet_management.solver import solve_mapping
    from fleet_management.validation.validator import validate

    input_path = Path(args.input).resolve()
    result_path = input_path.with_name(input_path.stem + "_result.h5")
    report_path = input_path.with_name(input_path.stem + "_validation.yaml")
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    data = read_input(input_path)
    data["time_limit"] = float(args.time_limit)
    data["mip_gap"] = 0.05
    data["verbose"] = 1
    data["gurobi_params"] = {"Threads": threads}

    print(f"input={input_path} time_limit={args.time_limit} threads={threads}", flush=True)
    start = time.perf_counter()
    result = solve_mapping(data, result_path)
    elapsed = time.perf_counter() - start

    performance = result.get("performance") or {}
    print("---- summary ----")
    print(f"status       : {result.get('status')}")
    print(f"objective    : {result.get('objective')}")
    print(f"mip_gap      : {result.get('mip_gap')}")
    print(f"bound        : {result.get('bound')}")
    print(f"solve time   : {elapsed:.1f} s (wall, with model construction); "
          f"Gurobi runtime {performance.get('gurobi_runtime_seconds')} s")
    for key in ("variables", "binary_variables", "linear_constraints", "quadratic_constraints",
                "indicator_constraints", "nonzeros", "solutions_found", "branch_and_bound_nodes"):
        print(f"{key:24s}: {performance.get(key)}")
    print(f"result file  : {result_path}")

    report = validate(str(input_path), str(result_path), str(report_path))
    failing = [c for c in report["checks"] if not c["passed"]]
    print("---- validation ----")
    print(f"passed       : {report['passed']}")
    print(f"max_violation: {report['max_violation']}")
    for c in failing:
        print(f"FAILED {c['name']}: violation {c['violation']} > tolerance {c['tolerance']}")
    print(f"report file  : {report_path}")


if __name__ == "__main__":
    main()
