#!/bin/bash
# Column generation and price-and-branch by vehicle (case_study/scripts/instance/colgen.py): the master LP over the
# columns of the vehicle schedules, the pricing problems solved in parallel, then the master IP. Run from
# /cluster/scratch/lfiaschi/fleet_management (it has src/, colgen.py, dw_core.py, gap_split.py, lagrange_bound.py,
# solve_case.py and window_rows.py at its root, and logs/). The time limit of the job is set by the caller:
#   sbatch --time=HH:MM:SS euler/colgen.sbatch INPUT OUT.md "[OPTIONS, e.g. --relaxation-rows --start RESULT.h5 --time-limit 3600 --workers 32 --best-cost 15006676.43]"
#SBATCH --job-name=fm-colgen
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/colgen_%j.out
#SBATCH --error=logs/colgen_%j.err
set -uo pipefail
VENV=/cluster/home/lfiaschi/fleet_management/venv
INPUT=${1:?usage: sbatch --time=HH:MM:SS colgen.sbatch INPUT OUT [OPTIONS]}
OUT=${2:?}
OPTS=${3:-}
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME input=$INPUT options=$OPTS"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
module load stack/2024-06 gurobi/13.0.0
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
rc=0
python colgen.py "$INPUT" $OPTS --threads "${SLURM_CPUS_PER_TASK:-32}" --out "$OUT" || rc=$?
echo "END $(date) exit=$rc"
exit "$rc"
