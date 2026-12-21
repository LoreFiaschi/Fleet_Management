# Input generator of the case study

`build_instance.py` writes one input file of the library `fleet_management` (spec version 1.1; version 1.2 in the
weekly mode) for the case study
of the VBZ garage Hardau. The values and their sources are in `case_study/instance_design.md` (the specification of
this script). Each value that is our estimate is a constant at the top of the script or an argument.

## What it does

1. Reads the line table `case_study/zurich_city_line_features.csv` (eight lines: 31, 89, 70, 67, 83, 99, 76, 42).
2. Builds the input: 5 components per bus (battery, inverter, tires steer, drive 1, drive 2), the increment
   profiles in the canonical shapes of the spec (`mu`, `support`: `(F, L, M, H2)`; `mu_off`: `(F, L)`), the day
   types (day 1 is a Monday), the demand per day type, the eligibility and the costs.
   Transitory profiles (`*_trans`) are written only when `H1` is not a multiple of 7, because then the day type
   of the first day of the operating phase is not a Monday.
3. Writes the file (YAML, JSON or HDF5, by the extension of `--out`) and the report beside it
   (`<name>_report.md`): the parameters with their basis, the weekday increments per type, component and line,
   the eligible buses per line, the demand per day type and the readings of the design.
4. Checks the file (none needs Gurobi): `load_config(read_input(path))`; the greedy warm start; the structural
   validator on the greedy schedule. The validator needs a result dictionary; the script builds a minimal one
   (`x`, `m`, `r`, `mu`, `R`, `z`, `u`, `objective`) from the reference trajectory of the greedy schedule.
   The check results are appended to the report. The exit code is 1 if a check fails.

The package has no writer for inputs, so the script writes the three formats itself, in the layout of the spec
section "Input File Schema". The functions of the inverter model are copied from `scripts/inverter/sic_params.py`
and the line grade from `scripts/depot_choice/assess.py` (both scripts run on import, so they cannot be imported).

## Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--period` | `day` | `day`: the daily design (spec 1.1); `week`: the weekly design (spec 1.2, below) |
| `--H1`, `--H2` | required (day) | days of the transitory and the operating phase; `H2` must be a multiple of 7. With `--period week`: `H1` is 1 to 52 (default 13) and `H2` is 52 |
| `--cycles-long` | 10 | week mode only: `cycles` of the battery and inverter cells (tires 1) |
| `--out` | required | output path, `.yaml`, `.json` or `.h5` |
| `--allow-battery-replacement` / `--no-allow-battery-replacement` | true | flag `allow_replacement` of the battery cells |
| `--C_M` | 600 | EUR per depot day of one bus |
| `--tire-price` | 700 | P, EUR per new tire |
| `--battery-price-nmc`, `--battery-price-lfp` | 230, 140 | EUR per kWh |
| `--inverter-price-si`, `--inverter-price-sic` | 6600, 11800 | EUR per inverter |
| `--epsilon` | 1e-3 | reliability level of every component |
| `--spare-buses` | 0 | optional extra MAN 18 E buses, for experiments |
| `--no-check` | off | skip the checks after writing |

The fleet is the VBZ battery-bus fleet of 65 buses: HESS i = 1..15, MAN 12 E i = 16..37, MAN 18 E i = 38..65. The
weekday demand is 61 buses, so `F = 65 > max_k sum_j d_jk` and the input check of the library passes without a spare.

## Units and the inverter row (both modes)

- **Units.** Every damage is written in percent of the limit of its own cell: `tau = 100` at every cell (the inert
  cell too). With `c = 100 / tau` (`tau` in the original units of the cell): `tau`, the mean increments (`mu`,
  `mu_trans`, `mu_off`, `mu_off_trans`), `mu_0` and `replacement_mu` are multiplied by `c`; `gamma_beta` and its
  variants and `C_R` (a cost per unit of damage) are divided by `c`; `eta` (a squared coefficient of variation),
  `epsilon`, `rho`, `C_rep`, `C_M`, the flags and the cycles are kept. Every cap ratio (cap / tau) and every probability
  is unchanged. The constants at the top of the script are still in the original units (mm for the tires).
- **Inverter row.** `bound_method` is `chernoff` at the inverter cells (the rainflow Chernoff row, linear in the
  mean and the CGF state), with a fixed `s` per bus type. In the original units: `m_w` and `b_w` are the mean
  increment and the support width (`1.725 m_w` for Si, `1.74 m_w` for SiC) over the eligible missions and the
  operating periods; `a = mean(B_w) / mean(m_w)` (`B_w = b_w^2` in the daily mode; in the weekly mode the days of a
  week are independent terms, so the Hoeffding budget of a week is the sum of the squared daily widths,
  `B_w = rho_j b_w^2`, `rho_j = (5 km_wd^2 + km_sa^2 + km_su^2) / (5 km_wd + km_sa + km_su)^2`, in the line table);
  `kappa = ln(1/epsilon)`; `mu_star` is the smaller root of
  `(2/kappa) (tau - mu)^2 = a mu`; `s = 2 kappa / (tau - mu_star)`; in percent units `s' = s tau / 100`. The Chernoff
  row with the Hoeffding-lemma CGF is the tangent of the exact Hoeffding row at `mu_r = tau - 2 kappa / s = mu_star`, so
  the linear row is exact where the exact row binds along a typical trajectory.
- **Keys written at the inverter cells** (percent units): `cgf = s' m' + s'^2 B'_w / 8` per mission and period
  (`cgf_trans` likewise); `s_chernoff = s'`; `cgf_0 = s' mu_0'` (rounded up at the 9th digit, so that the library's check
  `cgf_0 >= s mu_0` holds after the writer's rounding); `cgf_new = s' replacement_mu' = 0`. `cgf_off` is not written: it
  is 0 (the default of the library), since the inverter has no off-mission increment. The keys `support`,
  `support_trans`, `R_0`, `support_0`, `R_new` and `support_new` are no longer written: no cell uses `hoeffding` or
  `bernstein`, and `load_config` does not require them.
- **Report.** The section "Units and the inverter row" has, per bus type, `a`, `mu_star / tau`, `s`, `s'`,
  `(tau - kappa/s) / tau` (the cap on the mean at small `R`, in units of `tau`) and the range of the `cgf` increments;
  the checks `s' > kappa/100` and `cgf_new <= 100 s' - kappa`; and the smallest and largest absolute nonzero values of the
  increment and `cgf` profiles, of `tau`, `mu_0` and the costs. The tables of increments in the report are in percent.

## Weekly mode (`--period week`, design section 8.1, spec version 1.2)

- The period is one week; `H2 = 52`; operating week `h` is week `h` of the year and transitory week `t` is week
  `52 - H1 + t` of the year before. A bus serves one line for the whole week; demand is `n_j_wd` every week.
- Weekly air temperature `T_w`: `case_study/data/zurich_weekly_temperature.csv` (column `mean_c`); annual mean 10.70 C.
- Increments per bus-week (`K_j` = km per bus-week, `(5 veh_km_wd + veh_km_sa + veh_km_su) / n_j_wd`):
  - battery, mission week: `7 c_cal + k_EFC(DOD) K_j e(T_w) / E_nom`, with the heating power `P_HVAC(T)` in `e` (4.8 kW
    from 10 C up, `4.8 + 0.48 (10 - T)` kW below) and no calendar temperature factor;
  - battery, off-mission week (`mu_off`, `(F, L, 52)`, `mu_off_trans`, `(F, L, H1)`): `7 c_cal f_cal(max(T_w, 10 C))`,
    `gamma_beta_off` 60; zero at every other component;
  - inverter: `delta_stop G_j s_j K_j F(T_w)`, with `F(T) = N_f(dT_ref, 60) / N_f(dT_ref, 60 + T - T_ann)`;
  - tires: no season.
- `cycles`: 10 at the battery and inverter cells, 1 at the tire cells (the inert cell too).
- Profiles: operating `(F, L, M, 52)`, transitory `(F, L, M, H1)` (always written); `C_M` is paid per depot week (600).
- Initial states: 3.75 years x 52 x the mean weekly increment over the eligible lines and the 52 weeks (battery at
  most 0.15, inverter at most 0.5 tau).
- Tire `mu_0` (both modes): `(((i - 1) mod 5) / 5) cap`, `i` from 1, with `cap = ig_mean_cap(eta, tau, epsilon)` of the
  cell (0, 0.2, 0.4, 0.6 and 0.8 of the cap), so that no tire cell starts above its reliability cap; the inert cell has 0.
- The report has the section "Depot capacity" (both modes): the free bus-periods per period and per year, the depot
  periods that the tires need per year (the cells of a bus synchronised) and, for w = 1, 2, 4, 8, 13 periods, the buses
  whose first tire intervention is due within w against the free slots. After writing, the script prints and appends to
  the report a cap check: the number of cells whose `mu_0` exceeds the reliability cap that it can compute (inverse
  Gaussian tires; Gamma battery, `sharp_cap(beta tau, epsilon) / beta`; must be 0) and the buses due in the first period
  against the free slots. With `--no-check` the exit code ignores the checks.
- The report lists the parameters with their basis, the increments of line 70 in weeks 3, 15, 33 and 45 and the
  eligible buses per line.
- The checks use the cycles: the greedy warm start returns `r_cycles`; the minimal result for the structural validator
  adds `mu_cycles`, `R_cycles`, `z_cycles` and `r_cycles`, built from the reference trajectory of the greedy schedule
  (chained through the cycles, as in the spec section "Cycles of a Cell"). The result has no `v`, `K`, anchors or `y`.
  The greedy schedule need not be repeatable (the report counts the failures); then the validator reports the loop
  checks as failed, which is the correct answer for that schedule.

## Example

```bash
PYTHONPATH=src python case_study/scripts/instance/build_instance.py --H1 7 --H2 28 --out instance.yaml
PYTHONPATH=src python case_study/scripts/instance/build_instance.py --period week --H1 13 --out week.h5
```

`solve_case.py INPUT [--time-limit S] [--threads N] [--iis] [--greedy-start] [--rotation-start] [--start PATH]` solves an input (Gurobi
needed). With `--iis`, an infeasible status is followed by an irreducible infeasible subsystem, written to
`<input stem>_iis.ilp` beside the input, with a summary by row-name prefix, cell and day. With `--start PATH` the
script loads a warm-start source (`.npz` or `.h5`; keys `H1`, `H2`, `x`, `m`, `r`, `r_cycles`, ...) and passes it as a
start (`warm_start_mode "start"`); it cannot be combined with `--greedy-start` or `--rotation-start`. The result and the validation report are
written beside the input as `<input stem>_<tag>_result.h5` and `<input stem>_<tag>_validation.yaml`; the tag is
`--tag NAME`, else the Slurm job id, else a time stamp `YYYYmmdd-HHMMSS`, so parallel runs never overwrite each other.

- `--rotation-start`: builds the depot-rotation start from the input (`fleet_management.rotation_warm_start`, with the
  improvement step, no file needed) and passes it as a start; not with `--start` or `--greedy-start`. The log prints the
  interventions, whether the start passes every check, its objective and the gain of the improvement step.
- `--start PATH`: warm-start source (`.npz` or `.h5`), passed as a start; not with `--greedy-start` or `--rotation-start`. The source can be the
  result file of an earlier run. Only the keys of the warm-start spec are kept (`x`, `m`, `r`, `r_cycles`, `H1`, `H2`,
  `complete_binary_start`, `completion_time_limit`); the dropped keys (`K`, `R`, `mu`, `step_costs`, ...) are printed. A
  source without `H1` or `H2` (a result file stores them as attributes) gets them from the instance, with the line
  "start: H1 and H2 taken from the instance". `complete_binary_start` is not set, so no completion runs.
- `--tie-break EPS[,SEED]` (SEED default 0): every nonzero objective coefficient `c_j` of the built model becomes
  `c_j (1 + EPS u_j)`, `u_j` uniform in [0, 1) from `numpy.random.default_rng(SEED)` in the order of `model.getVars()`. The
  input and the matrix do not change. It requires a minimisation, `c_j >= 0` with lower bound `>= 0`, and an objective
  constant `K >= 0`; then `c(S) <= c_pert(S) <= (1 + EPS) c(S)`. The log ends with `true cost of the best schedule`
  (`K + sum c_j X_j`, original `c_j`), `bound (perturbed)`, `valid true bound` (`K + (B_pert - K) / (1 + EPS)`) and
  `true gap`. The result file keeps the perturbed objective and bound. Not with `--lp-only`.
- `--symmetry-breaking`: run option `symmetry_breaking = true`: one ordering row per consecutive pair of identical vehicles;
  a warm-start source is relabelled inside each class, with `f` computed on the depot binaries mapped to the days of the model.
- `--gurobi-symmetry N`: Gurobi parameter `Symmetry` (-1 automatic, 0 off, 1 conservative, 2 aggressive).
- `--relaxation-set v1,v2,v3`: run option `relaxation_row_set`, a comma-separated subset of `v1`, `v2`, `v3` (default: all three).
  It needs `--relaxation-rows`; for example `--relaxation-rows --relaxation-set v3` adds only the V3 rows.

`run_case.sbatch` is the Slurm job that runs `solve_case.py` on one input on Euler: `sbatch --time=<limit+30 min>
run_case.sbatch INPUT [TIME_LIMIT_SECONDS] [EXTRA_OPTIONS]` (32 cores, 2 GB per core, default limit 3600 s, log in
`logs/case_<jobid>.out`). It is run from `/cluster/scratch/lfiaschi/fleet_management`, which holds `src/` and `logs/`.

## Tools for the symmetries and the numerics of an input

| Script | What it does |
|---|---|
| `symmetry_classes.py` | `python symmetry_classes.py INPUT`: prints the classes of identical buses of an input, their sizes and the base-10 logarithm of the order of their symmetry group; `solve_case.py` uses its function `classes_ignoring_initial_states` |
| `perturb_instance.py` | `python perturb_instance.py IN.h5 OUT.h5 --target increments\|costs [--eps 1e-3] [--rank class\|global]`: writes a copy of an HDF5 input in which the identical buses differ by a factor `1 + eps k / n`; `increments` changes the mean increments (the matrix), `costs` changes the repair and replacement costs (the objective only) |
| `basis_nullvector.py` | `python basis_nullvector.py INPUT.h5 [--relaxation-rows] [--v3-form plus\|drop] [--k 5] [--top 40]`: solves the LP relaxation (Gurobi), takes the optimal basis, and prints the columns and rows where the `k` smallest singular vectors of the basis matrix have their mass |
| `gap_split.py` | `python gap_split.py INPUT --schedule RESULT.h5 [model options of solve_case.py] [--expected-cost C] [--threads N] [--time-limit S] [--out REPORT.md]`: builds the model with the original cost coefficients, solves its LP relaxation, fixes the binaries of the schedule and solves the rest, and reports the objective of both split by term and component, with each term's share of the gap; `--trace BUS,COMP` (repeatable) and `--trace-auto N` add week-by-week tables of chosen tire cells (assignment, depot, repair and replacement values, states, cap, tight rows) for the LP and the schedule; `--expected-cost` gives the schedule's true cost when the result file comes from a run with the cost tie-break. On Euler: `euler/gap_split.sbatch` |

## Depot-rotation start (`rotation_start.py`)

The construction is in the library, `fleet_management.rotation_warm_start` (`build_rotation_warm_start(cfg, policy)`
returns `(source, report)` like the greedy heuristic). `rotation_start.py` is its command-line wrapper for the weekly
instance: `python rotation_start.py INPUT [--out SOURCE.npz] [--report REPORT.md] [--no-gamma-tail] [--policy default|repairs-as-needed]
[--visits equal|by-need] [--improve] [--improve-time-limit S] [--mission-weight W] [--tire-share S]` builds a periodic schedule and writes it as a
warm-start source, with a report. It needs numpy and scipy only (no Gurobi). It shows that a feasible schedule exists
(checked on the reference trajectory of the library) and gives Gurobi a start. Every quantity below is computed from the
input; the numbers in brackets are those of the weekly case study.

1. Lanes: the free slots of a week (`F` minus the largest demand; 4) are lanes of `H2` weeks (52); the bus at place `b` of a
   lane visits at the weeks `b`, `b + s`, ..., `b + (n - 1) s`, with `n` the largest visit count that fits the lanes and
   `s = H2 // n` (3 visits, `s = 17`), so every cyclic gap is 17 or 18 weeks. The buses are ranked by time to cap (the most
   urgent first); a week whose buses away cannot cover the demand (too many articulated buses) is repaired by swapping two
   places.
   With `--visits by-need` the visits are shared by need instead (default `equal`, the construction above): the need of a
   bus is the visits per year that its binding cell (the steer tire, the battery) needs, from the weekly increment averaged
   over the lines it may serve, weighted by demand; the 208 depot weeks of a year are shared in proportion to the needs (at least 1 visit per bus: from one visit each, every
   further visit goes to the bus with the largest need per visit), spread evenly over the weeks, one bus per lane and week.
   The report and the printout give, per class of buses, the need, the visits, the shortfall and the largest gap.
2. Missions: a minimum-cost assignment per week (`scipy.optimize.linear_sum_assignment`): 0 to keep the line, 1 to
   change, plus a penalty on the projected state at the next visit of the cells that are renewed at every visit.
3. Interventions: a cell with one cycle that may be replaced is replaced at every visit (the tires); another cell that may
   be repaired is repaired at every visit (the battery); a cell with several cycles that may be replaced gets its
   replacements at the last visit before the cap, found by simulating the chained cycles (the inverter and the battery).
   The policy `repairs-as-needed` searches the actions of the renewed cells and the repairable cells with cycles instead.
4. Improvement step (`--improve`; always on in `solve_case.py --rotation-start`): one pass over the interventions of every
   cell; each is removed, or moved to a later visit of the same bus, if the cell still settles, its reliability row holds and
   its cost in the objective decreases. On the weekly instance with the default policy it lowers the objective from
   18,123,495 to 16,654,932 (8.1 %) in about 5 s; the missions do not change.
5. Checks: the library's `_reference_trajectory` (the operating phase is run from the start `y` of the repetitions,
   the fixed point `y >= s_H1`, `s_T <= y` of the spec's Loop Constraint), the largest state / cap per component, the
   structural validator `check_result` (with `y_mu`, `y_K`) and the Gamma replay validator (the exact tail validator
   runs unless `--no-gamma-tail`).

Without `--improve` and with `--policy default` the schedule is that of the first version of the script (sha-256 prefix
`a16f2536d1db0ec6` of `x`, `m`, `r`, `rc`; 247, 649 and 605 interventions; objective 18,123,494.70). The experimental policies of
that version (visit counts per bus, priced transitory phase, battery replacement at the transitory visit) are not in the
library; the two policies above are.

Then `python solve_case.py INPUT --start SOURCE.npz`, or `--rotation-start` to build the start inside the run. The tests
`tests/test_rotation_warm_start.py` and `tests/test_case_study_instance.py` run the construction on the weekly instance of the
generator (the schedule of the first version, demand met every week, at most 4 buses in the depot, gaps, caps, validator,
the improvement step) and on a small synthetic fleet.

The test `tests/test_case_study_instance.py` runs the generator with `--H1 7 --H2 7` and with `--period week --H1 13`; it
also checks `tau = 100`, the Chernoff row of the inverter (tight at `mu_star`) and the unchanged cap ratios.
