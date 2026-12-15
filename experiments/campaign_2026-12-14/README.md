# Overnight campaign of solver and simulator runs, 14-15 December 2026

This folder holds the master script of one overnight campaign on Euler. The campaign runs screens and long runs of the
weekly instance with different formulations and search settings, and checks the simulator on the eight lines. The
campaign holds no confidential data: it uses the instance of the case study, and the simulator jobs read the twin's
data in place, as in `simulator/README.md`.

The master submits the solver and simulator jobs, applies fixed decision rules (the screens of stage 1, the runs of
stage 2, a watchdog at minute 10, a root check at hour 4) and writes its evidence to `campaign_log.md`, `results.csv`
and `results.md` in `--out` (default: this folder). The rules are in the header comment of `campaign.sh`.

## Run on Euler

From `/cluster/scratch/lfiaschi/fleet_management` (the folder `/cluster/home/lfiaschi/fleet_logs/` must exist; create it
once with `mkdir -p`):

```bash
sbatch experiments/campaign_2026-12-14/campaign.sbatch                                   # the campaign (14 h job)
sbatch --time=02:00:00 experiments/campaign_2026-12-14/campaign.sbatch --smoke --smoke-force-pass   # tiny smoke test
```

The smoke test writes its outputs to the folder `smoke/` beside the script, never to the real campaign folder.
Arguments after the script name go to `campaign.sh`.

## Test on the workstation

No Slurm and no Gurobi are needed: the commands `sbatch`, `squeue`, `sacct` and `scancel` are replaced by stubs, and the
logs are read from a folder.

```bash
bash experiments/campaign_2026-12-14/test_campaign.sh [WORKDIR]
```

## Files

| File | Purpose |
|---|---|
| `campaign.sh` | The master script: stage 1 screens S1-S5, stage 2 runs L1-L5 with limit 28800 s, the watchdog, the root check, the simulator jobs chained by Slurm dependencies, and the commands bounded by a deadline against a hanging scratch disk. |
| `campaign.sbatch` | The Slurm job that runs `campaign.sh` (one core, 14 hours); its output goes to `/cluster/home/lfiaschi/fleet_logs/`. |
| `test_campaign.sh` | The test of `campaign.sh` in its dry-run mode, twelve cases (T1-T12), on the logs in `testdata/`. |
| `testdata/case_24495769.out` | A real Gurobi log of a run that left the root and explored 2465 nodes; the base of the synthetic logs of the test. |
| `testdata/case_24866828.out` | A real Gurobi log of a run that stopped in the root crossover (`Root relaxation: time limit`). |
| `campaign_plan.tex`, `campaign_plan.pdf` | The report of the campaign: purpose, main findings, the settings of every run, the follow-up runs of 15 December. |
