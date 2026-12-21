#!/bin/bash
#SBATCH --job-name=fm-valbd
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/valbd_%j.out
#SBATCH --error=logs/valbd_%j.err
# usage: sbatch validate_busday.sbatch INSTANCE.h5 START.npz NAME
# Builds the depot-rotation start of the instance (policy repairs-as-needed, improvement step, no exact Gamma tail),
# then validates it with the simulator (spec 0.17: a bus-day does the work of k = parts / n_j block parts) on the
# damage of the tag calib3, 1,000 runs, into <out_dir>/validation/NAME (confidential folder, mode 700).
set -uo pipefail
umask 077
INST="$1"; START="$2"; NAME="$3"
VENV=/cluster/home/lfiaschi/fleet_management/venv
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME instance=$INST start=$START name=$NAME"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
rc=0
python case_study/scripts/instance/rotation_start.py "$INST" --out "$START" --report "${START%.npz}_report.md" \
    --no-gamma-tail --policy repairs-as-needed --improve || rc=$?
echo "rotation start exit=$rc"
if [ -f "$START" ]; then
    python -m simulator validate --line - --schedule "$START" --instance "$INST" --runs 1000 --name "$NAME" --tag calib3 || rc=$?
fi
echo "END $(date) exit=$rc"
exit "$rc"
