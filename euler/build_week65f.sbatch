#!/bin/bash
#SBATCH --job-name=fm-build65f
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/build65f_%j.out
#SBATCH --error=logs/build65f_%j.err
# Builds the base weekly instance week65f (same generator options as week65e; heating rule of the MAN types below
# 7 C, 21 Dec 2026) into case_runs/. week65e.h5 is not touched.
set -uo pipefail
VENV=/cluster/home/lfiaschi/fleet_management/venv
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
rc=0
python case_study/scripts/instance/build_instance.py --period week --out case_runs/week65f.h5 || rc=$?
ls -l case_runs/week65f*
echo "END $(date) exit=$rc"
exit "$rc"
