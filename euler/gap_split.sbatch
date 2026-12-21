#!/bin/bash
# Split the gap of a solve by cost term (case_study/scripts/instance/gap_split.py): the LP relaxation and a fixed
# schedule, both with the original cost coefficients. Run from /cluster/scratch/lfiaschi/fleet_management (it has
# src/, gap_split.py and solve_case.py at its root, and logs/):
#   sbatch euler/gap_split.sbatch INPUT RESULT.h5 EXPECTED_COST OUT.md "[MODEL OPTIONS, e.g. --relaxation-rows --symmetry-breaking]"
#SBATCH --job-name=fm-gapsplit
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:30:00
#SBATCH --output=logs/gapsplit_%j.out
#SBATCH --error=logs/gapsplit_%j.err
set -uo pipefail
VENV=/cluster/home/lfiaschi/fleet_management/venv
INPUT=${1:?usage: sbatch gap_split.sbatch INPUT RESULT EXPECTED_COST OUT [OPTIONS]}
RESULT=${2:?}
EXPECTED=${3:?}
OUT=${4:?}
OPTS=${5:-}
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME input=$INPUT result=$RESULT options=$OPTS"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
module load stack/2024-06 gurobi/13.0.0
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
rc=0
python gap_split.py "$INPUT" --schedule "$RESULT" $OPTS --expected-cost "$EXPECTED" \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --time-limit 3600 --out "$OUT" || rc=$?
echo "END $(date) exit=$rc"
exit "$rc"
