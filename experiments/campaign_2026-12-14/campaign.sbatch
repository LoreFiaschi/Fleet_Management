#!/bin/bash
# Master of the overnight campaign of 14 Dec 2026: submits the solver and simulator jobs, applies the decision rules,
# writes campaign_log.md, results.csv and results.md in experiments/campaign_2026-12-14/.
# Run from /cluster/scratch/lfiaschi/fleet_management:
#   sbatch experiments/campaign_2026-12-14/campaign.sbatch
# Arguments after the script name go to campaign.sh. Smoke test (tiny limits, outputs in the folder smoke/); the wrapper
# job then needs only 2 hours, so give it on the command line, because #SBATCH below says 14 hours:
#   sbatch --time=02:00:00 experiments/campaign_2026-12-14/campaign.sbatch --smoke --smoke-force-pass
# The master itself needs one core; the jobs it submits are the ones of the campaign.
# Robustness (15 Dec 2026): on 14-15 Dec 2026 a write to campaign_log.md on /cluster/scratch (Lustre) blocked for five hours
# and the master printed nothing. The master now runs every command that touches the scratch disk or Slurm with a deadline
# (see campaign.sh), keeps its log node-locally and copies it, and its own Slurm output and error go to the home file system,
# /cluster/home/lfiaschi/fleet_logs/ (create it once with mkdir -p; Slurm does not create the folder of --output).
#SBATCH --job-name=fm-campaign
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=14:00:00
#SBATCH --output=/cluster/home/lfiaschi/fleet_logs/campaign_%j.out
#SBATCH --error=/cluster/home/lfiaschi/fleet_logs/campaign_%j.err

set -euo pipefail
umask 077

echo "START $(date) job=$SLURM_JOB_ID node=$SLURMD_NODENAME pwd=$PWD"
mkdir -p logs

rc=0
bash experiments/campaign_2026-12-14/campaign.sh "$@" || rc=$?

echo "END $(date) exit=$rc"
exit "$rc"
