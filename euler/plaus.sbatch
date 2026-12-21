#!/bin/bash
#SBATCH --job-name=fm-plaus
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/plaus_%j.out
#SBATCH --error=logs/plaus_%j.err
# Plausibility report (B): energy per km by part, per line, type and season (aggregates only). Argument: the tag.
set -uo pipefail
umask 077
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
source /cluster/home/lfiaschi/fleet_management/venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python case_study/scripts/plausibility/energy_split_report.py "${1:-calib2}"
echo "END $(date) exit=$?"
