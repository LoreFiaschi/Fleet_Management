#!/bin/bash
# Chain of 21 Dec 2026 (third run): step 10 with the bus-day rule (simulator spec 0.17) on the damage of the tag
# calib3, into calibration/31-89-70-67-83-99-76-42_calib3_busday (the per-part calibration stays), then the three
# calibrated instances week65f_cal_{mean,quantile,max}.h5 again.
set -euo pipefail
cd /cluster/scratch/lfiaschi/fleet_management
c=$(sbatch --parsable --cpus-per-task=2 --time=00:30:00 simulator/euler/run_sim.sbatch calibrate - --lines 31,89,70,67,83,99,76,42 --tag calib3 --name 31-89-70-67-83-99-76-42_calib3_busday)
echo "calibrate $c"
k=$(sbatch --parsable --dependency=afterok:$c build_calibrated_f4.sbatch)
echo "calbuild $k"
