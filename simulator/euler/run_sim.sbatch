#!/bin/bash
#SBATCH --job-name=fm-sim
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sim_%j.out
#SBATCH --error=logs/sim_%j.err

# usage: sbatch simulator/euler/run_sim.sbatch [step] [line]   (default: all 83)
# step is one of blocks, segments, times, sumo, all. The paths of the twin's data and of the
# output folder are in simulator/paths.local.yaml (git-ignored) in the scratch copy.

set -euo pipefail
umask 077   # every file written below is readable by its owner only

VENV=/cluster/home/lfiaschi/fleet_management/venv
REPO=/cluster/scratch/lfiaschi/fleet_management

echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME pwd=$PWD"

module load stack/2024-06 gcc/12.2.0
module load sumo/1.22.0
module load python/3.12.8

# some SUMO modules set SUMO_HOME to the installation root; SUMO needs the folder of its data files
if [ -d "${SUMO_HOME:-}/share/sumo/data" ]; then
    export SUMO_HOME="$SUMO_HOME/share/sumo"
fi

if [ ! -f "$VENV/bin/activate" ]; then
    echo "Environment $VENV is missing: run env_install.sh first"
    echo "END $(date) exit=2"
    exit 2
fi
source "$VENV/bin/activate"

cd "$REPO"
mkdir -p logs
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -f simulator/paths.local.yaml ]; then
    echo "simulator/paths.local.yaml is missing (copy simulator/paths.local.yaml.example and fill it in)"
    echo "END $(date) exit=2"
    exit 2
fi

command -v sumo
command -v netconvert
sumo --version | head -n 1

rc=0
python -m simulator "${1:-all}" --line "${2:-83}" || rc=$?

echo "END $(date) exit=$rc"
exit "$rc"
