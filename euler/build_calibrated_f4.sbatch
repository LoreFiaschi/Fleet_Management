#!/bin/bash
#SBATCH --job-name=fm-calbuild4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/calbuild4_%j.out
#SBATCH --error=logs/calbuild4_%j.err
# Builds the three calibrated weekly instances (mean, quantile 0.9, worst case) from the degradation calibration
# of the eight lines with the bus-day rule of simulator spec 0.17 (one bus-day does the work of k = parts / n_j
# block parts; damage of the tag calib3), into the confidential folder (mode 700). Same generator options as week65f.
set -uo pipefail
umask 077
VENV=/cluster/home/lfiaschi/fleet_management/venv
CAL=/cluster/scratch/lfiaschi/fleet_confidential/sim/calibration/31-89-70-67-83-99-76-42_calib3_busday
OUT=/cluster/scratch/lfiaschi/fleet_confidential/instances
echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
module load stack/2024-06 gcc/12.2.0
module load python/3.12.8
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"; chmod 700 "$OUT"
ls -l "$CAL"
rc=0
for a in mean quantile max; do
    echo "=== aggregation $a"
    python case_study/scripts/instance/build_instance.py --period week --out "$OUT/week65f_cal_$a.h5" \
        --calibration "$CAL" --aggregation "$a" || rc=$?
done
ls -l "$OUT"
echo "END $(date) exit=$rc"
exit "$rc"
