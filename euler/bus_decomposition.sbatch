#!/bin/bash
# Lagrangian decomposition of the problem of one vehicle by groups of components, by column generation
# (case_study/scripts/instance/bus_decomposition.py): the LP relaxation and its duals, then the column generation over
# the groups. Run from /cluster/scratch/lfiaschi/fleet_management (it has src/, bus_decomposition.py, dw_core.py,
# lagrange_bound.py, gap_split.py, solve_case.py and window_rows.py at its root, and logs/). The time limit of the job
# is set by the caller:
#   sbatch --time=HH:MM:SS euler/bus_decomposition.sbatch INPUT OUT.md "[OPTIONS, e.g. --relaxation-rows --vehicle 44 --groups 'tire;battery;inverter' --time-limit 3600]"
#SBATCH --job-name=fm-busdec
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/busdec_%j.out
#SBATCH --error=logs/busdec_%j.err
set -uo pipefail
VENV=/cluster/home/lfiaschi/fleet_management/venv
INPUT=${1:?usage: sbatch --time=HH:MM:SS bus_decomposition.sbatch INPUT OUT [OPTIONS]}
OUT=${2:?}
OPTS=${3:-}
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME input=$INPUT options=$OPTS"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
module load stack/2024-06 gurobi/13.0.0
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
rc=0
eval "python bus_decomposition.py \"\$INPUT\" $OPTS --threads \"\${SLURM_CPUS_PER_TASK:-32}\" --out \"\$OUT\"" || rc=$?
echo "END $(date) exit=$rc"
exit "$rc"
