#!/bin/bash
# Chain of 21 Dec 2026 (second run): steps 5-6 and 7 per line, step 10, calibrated instances, energy report (tag calib3).
# The blocks are split at the most expensive week of each bus type (simulator spec 0.16).
set -euo pipefail
cd /cluster/scratch/lfiaschi/fleet_management
LINES="31 89 70 67 83 99 76 42"
dam=""
en=""
for L in $LINES; do
    e=$(sbatch --parsable --cpus-per-task=2 --time=01:30:00 simulator/euler/run_sim.sbatch energy "$L" --tag calib3)
    d=$(sbatch --parsable --cpus-per-task=2 --time=01:30:00 --dependency=afterok:$e simulator/euler/run_sim.sbatch damage "$L" --tag calib3)
    echo "line $L energy $e damage $d"
    dam="$dam:$d"
    en="$en:$e"
done
c=$(sbatch --parsable --cpus-per-task=2 --time=00:30:00 --dependency=afterok$dam simulator/euler/run_sim.sbatch calibrate - --lines 31,89,70,67,83,99,76,42 --tag calib3)
echo "calibrate $c"
k=$(sbatch --parsable --dependency=afterok:$c build_calibrated_f3.sbatch)
echo "calbuild $k"
p=$(sbatch --parsable --dependency=afterok$en plaus.sbatch calib3)
echo "plausibility $p"
