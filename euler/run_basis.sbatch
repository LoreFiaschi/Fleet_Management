#!/bin/bash
# Find the columns and rows that make the optimal LP basis nearly singular (basis_nullvector.py).
# Run from /cluster/scratch/lfiaschi/fleet_management (it has src/, solve_case.py and logs/):
#   sbatch euler/run_basis.sbatch case_runs/week65e_c1.h5 --relaxation-rows [--v3-form drop] [--k 5] [--top 40] [--out-csv PATH]
# Every argument is passed to basis_nullvector.py.
#SBATCH --job-name=fm-basis
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/basis_%j.out
#SBATCH --error=logs/basis_%j.err

set -euo pipefail

VENV=/cluster/home/lfiaschi/fleet_management/venv

echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME pwd=$PWD args=$*"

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

# scipy is needed for the linear algebra
python -c "import scipy, numpy; print('scipy', scipy.__version__, 'numpy', numpy.__version__)"

rc=0
python case_study/scripts/instance/basis_nullvector.py "$@" --threads "${SLURM_CPUS_PER_TASK:-8}" || rc=$?

echo "END $(date) exit=$rc"
exit "$rc"
