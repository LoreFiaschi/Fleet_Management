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

`solve_case.py INPUT [--time-limit S] [--threads N] [--iis]` solves an input (Gurobi needed). With `--iis`, an
infeasible status is followed by an irreducible infeasible subsystem, written to `<input stem>_iis.ilp` beside the
input, with a summary by row-name prefix, cell and day.

The test `tests/test_case_study_instance.py` runs the generator with `--H1 7 --H2 7` and with `--period week --H1 13`.
