#!/bin/bash
# Solve one case-study input on Euler.
# Run from /cluster/scratch/lfiaschi/fleet_management (it has src/ and logs/):
#   sbatch --time=<limit+30 min> run_case.sbatch case_runs/week65.h5 [TIME_LIMIT_SECONDS] [EXTRA_OPTIONS, e.g. --iis]
# The --time below fits the default limit of 3600 s plus 30 minutes; for another limit, pass --time on the command line.
#SBATCH --job-name=fm-case
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:30:00
#SBATCH --output=logs/case_%j.out
#SBATCH --error=logs/case_%j.err

set -euo pipefail

VENV=/cluster/home/lfiaschi/fleet_management/venv

INPUT=${1:?usage: sbatch run_case.sbatch INPUT [TIME_LIMIT_SECONDS]}
TIME_LIMIT=${2:-3600}
EXTRA=${3:-}                     # extra options of solve_case.py, for example "--iis" (one word or quoted)

echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME pwd=$PWD input=$INPUT time_limit=$TIME_LIMIT"

module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
module load stack/2024-06 gurobi/13.0.0

if [ ! -f "$VENV/bin/activate" ]; then
    echo "Environment $VENV is missing: run env_install.sh first"
    echo "END $(date) exit=2"
    exit 2
fi
source "$VENV/bin/activate"

# the code of the run folder is the one used
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c "import fleet_management, sys; print(fleet_management.__file__)"

if ! python -c "import gurobipy as gp; print(gp.gurobi.version()); m = gp.Model(); m.dispose()"; then
    echo "Gurobi licence check failed"
    echo "END $(date) exit=2"
    exit 2
fi

rc=0
python solve_case.py "$INPUT" --time-limit "$TIME_LIMIT" --threads "${SLURM_CPUS_PER_TASK:-32}" $EXTRA || rc=$?

echo "END $(date) exit=$rc"
exit "$rc"
