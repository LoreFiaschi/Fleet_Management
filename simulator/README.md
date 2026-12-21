# simulator (steps 1 to 10)

Authority: `spec/simulator_spec.tex`. Confidentiality: the twin's files and everything derived from them stay out of git (project `CLAUDE.md`, rule "Confidential data of the Zurich digital twin").

## Set up

1. Copy `paths.local.yaml.example` to `paths.local.yaml` (git-ignored) and fill in `twin_data` and `out_dir`. An optional key `max_events` stops the events reader after that many events (checks only).
2. Python 3.10 or later with `numpy`, `pandas`, `pyyaml`, `scipy` (step 7), `matplotlib` (`plot`) and `h5py`, and the package `fleet_management` installed (`pip install -e .` in the repository root; `validate` and `plot` read the instance and the schedule through it). For `.xml.zst`, the module `zstandard` or the command `zstd` is needed.

## Run

```
python -m simulator {blocks,segments,times,sumo,loads,energy,damage,all} [--line L] [--max-events N] [--set KEY=VALUE]... [--tag NAME]
python -m simulator validate --schedule S.npz --instance I.h5 [--runs N] [--epsilon E] [--name NAME] [--lines L1,L2,...] [--set KEY=VALUE]...
python -m simulator calibrate --lines L1,L2,... [--tag NAME] [--quantile Q] [--name NAME]
```

- `loads` writes `loads.csv` (step 5, passenger loads); `energy` runs steps 5 and 6 (series, forces, power, energy, state of charge; it runs `loads` first if `loads.csv` is missing); `damage` runs step 7 and the comparison with the instance. `all` runs steps 1 to 7.
- `validate` runs steps 8 and 9 (failures of a schedule, Monte Carlo). It needs the step 7 outputs (`damage.csv`) of every line of the schedule. `--schedule` is the warm-start `.npz`, `--instance` its `.h5`; `--runs` sets the repetitions (default `n_runs` of `sim.yaml`); `--name` names the folder `validation/<NAME>` (default: the schedule's file name without extension); `--lines` gives the line names of the schedule's missions, in order, separated by commas (default: the choice of `montecarlo.py`). `--line` is not used. With `--tag NAME`, `validate` reads each line's `damage.csv` from `line<L>_<NAME>` (else from `line<L>`) and writes `validation/<name>_<NAME>` unless `--name` is given.
- `calibrate` runs step 10 (degradation calibration, `calibrate.py`). It needs `damage.csv` and `tire_scale.csv` (step 7) of every line of `--lines` (with `--tag NAME`, from `line<L>_<NAME>`, else from `line<L>`); `--line` is not used. It leaves out the rows with `flagged` = 1 and counts them. It sets the tire constant on the fleet (`k_{v,a} = r_{v,a} sum L / sum R` over the lines, and the wear of each line is multiplied by `k_{v,a}/k^(j)_{v,a}`), takes per type, line, week and component the sample statistics of the daily damage (`n`, mean, unbiased variance, quantile at `--quantile`, default 0.9, largest, smallest), and writes into `<out_dir>/calibration/<name>/` (`--name`; default the lines joined by `-`, then `_` and the tag): `calibration.csv` (the statistics, the weekly means `mu_mean`, `mu_quantile`, `mu_max` = 7 times the statistic, `V` = 7 `s2`, the battery rates `beta_*`, the inverter support `b`), `eta.csv` (tires: `eta_mean`, `eta_quantile`, `eta_max` per type and axle), `tire_fleet_scale.csv` (`k` and the factor of each line) and `report.md` (sample sizes, rows left out, ratio of `mu_mean` to the generator's own increment). The component names are `battery`, `inverter`, `tire_steer`, `tire_drive1`, `tire_drive2`; a type without the second drive axle has no `tire_drive2`. The outputs are derived from the twin: keep them in the confidential output folder.
- `plot` draws the consistency plot of one bus and one component (spec, "Consistency plot"): `python -m simulator plot --schedule S.npz --instance I.h5 --bus i --component C [--runs N] [--tag NAME] [--out FILE.png]`. `--bus` is 1-based; `--component` is the instance's name (`Battery`, `Inverter`, `"Tires steer"`, ...); `--runs` defaults to 200, with the draws of `validate` (`mc_seed`). It needs the same `damage.csv` files as `validate`. It writes `bus<i>_<component>.png` and `.csv` into `<out_dir>/validation/<name>[_<TAG>]/plots/` (`--out` ending in `.png` names the file, otherwise a folder). Figure: simulated first run, median and 10 to 90 % band (percent of tau), the model's weekly mean (`rotation_start.run_cell`: transitory phase from the initial state, operating phase from the loop value y, cycles chained), the cap of the reliability row (with the row's quantity on a second axis when it is not the mean), the limit 100, marks for planned repairs, replacements and the first run's failures. The CSV has the columns `day, week, repetition, sim_run1, sim_p10, sim_p50, sim_p90, model_mean, model_row, cap`, after comment lines `# key: value` (bus, type, component, row quantity, marks). `python -m simulator plot --from-csv FILE.csv [--out FILE.png]` draws again from that CSV (matplotlib only). Plots of real runs stay in the confidential output folder.
- `--set KEY=VALUE` (repeatable) overrides a key of `sim.yaml`, also a dotted path into nested mappings (`--set vehicles.MAN_18_E.cd=0.55`; an unknown path is an error); the value is read as YAML, so lists work. `--tag NAME` writes the run into `line<L>_<NAME>` and reads the outputs of earlier steps from `line<L>` when the tagged folder lacks them. The report names the overrides.
- `--max-events 0` skips the events (schedule-only step 1). `sumo` imports `simulator.sumo_run` only when it is called. Each step writes its counts to `<out_dir>/line<L>/report.md`; running a step again replaces its section.
- Seeds: step 4 runs SUMO once per seed `1, ..., n_seeds` (folders `sumo/seed<s>/`); steps 5 to 7 run for every seed, and their tables have a column for it.

## Outputs (all under `<out_dir>/line<L>/`)

| File | Columns |
|---|---|
| `trips.csv` | departure_id, route_id, first_stop, last_stop, dep_s, arr_s, dep_source, arr_source |
| `blocks.csv` | bus, order, departure_id, route_id, dep_s, arr_s, from_terminus, to_terminus, layover_before_s |
| `segments.csv` | route_id, order, link_id, length_m, freespeed_mps, speed_factor, traffic_light, lanes, from_node, to_node, x_from, y_from, z_from, x_to, y_to, z_to, grade, z_missing |
| `stops.csv` | route_id, order, stop_id, link_id, dist_m, arr_offset_s, dep_offset_s |
| `link_times.csv` | departure_id, route_id, order, link_id, t_enter_s, t_leave_s, dwell_s |
| `dwell_times.csv` | departure_id, stop_id, t_arrive_s, t_depart_s |
| `link_hour_times.csv` | link_id, hour, n, median_drive_s, median_link_s, freeflow_s |
| `loads.csv` | route, stop, hour, departures, mean, maximum, stop_order, source (`twin` or `vbz`); persons on board after the stop, scaled by 1/sigma, uncapped |
| `blockseries/<part>_<type>_s<seed>.csv.gz` | t, v, a, theta (rad), x, y, n, F (N), Fx (N), Pw, Ptr, regen_kw (kW), dist_m, stand, terminus (0/1), depot (0/1, stay in the depot), dh_km (km of the deadhead run in the row), above_cap (0/1, Ptr above the traction cap) |
| `blocks_split.csv` | type, part, block, trips (departure ids in order, `;`-separated), flag |
| `blocks_km.csv` | block (a part), type, seed, trip_km, deadhead_km, depot_returns, s_above_cap (seconds above the traction cap) |
| `load_factors.csv` | departure, seed, nbar, factor (the Gamma load factor of each departure and seed) |
| `energy.csv` | block, type, seed, week, km, E_kwh, e_kwh_per_km, soc_min, soc_end, charge_h, flags (`;`-separated: `soc_min`, `depot_time`), and the parts e_drive_kwh, e_regen_kwh, e_aux_kwh, e_hvac_moving_kwh, e_hvac_standing_kwh, h_moving, h_standing (spec 0.15; they add up to E_kwh) |
| `damage.csv` | block, type, seed, week, km, dmu_cyc, dmu_cal (battery cycle and calendar fade), n_cycles, max_dod, wear_steer_mm, wear_drive1_mm, wear_drive2_mm, inv_D, inv_dTmax, e_kwh_per_km, max_load (largest load on board), depot_returns, s_above_cap, soc_min, flagged (1 if the block has a flag of step 6) (step 7; one row per seed) |
| `tire_scale.csv` | type, axle, k (the constant `k_a` used), R (sum over the blocks of all seeds, those of `k_a`, of the raw wear per km times the km), L (sum of their km); for step 10, so that for one line the factor `k_{v,a}/k^(j)_{v,a}` is exactly 1 |
| `series/<block>_<type>_w<week>.csv.gz` | t, v, a, theta, n, Pw, Pb, SOC, Tj (the first block, the weeks `SAMPLE_WEEKS`) |
| `check57.csv`, `check57.md` | comparison of steps 5 to 7 with the instance: per type and week, median and 10 % / 90 % quantiles over the blocks beside the instance's value |
| `sumo/seed<s>/` | `fcd.xml.gz` and the other outputs of each SUMO run (step 4); `sumo/` itself holds the network and the extra files shared by the runs |
| `events_line.pkl` | cache of the events of the line's vehicles (read once by step 1 or 3, reused by the other) |

Outputs of steps 8 and 9, under `<out_dir>/validation/<name>/`:

| File | Content |
|---|---|
| `failures.csv` | bus, cell, repetition, week, day of the first failure of each unit, its state over tau at the planned actions, the largest state over tau of each cell and repetition (step 8) |
| `montecarlo.csv` | kind, repetition, week, share failed p_k, 95 % Wilson interval, level (step 9) |
| `montecarlo.md` | per kind: the largest p_k and its week, the level, whether p_k exceeds it, the share failed over the time line |
| `report.md` | counts of the run, with the overrides |

Outputs of step 10, under `<out_dir>/calibration/<name>/`: `calibration.csv` (type, line, week, component, n, m, s2, q, dmax, dmin, mu_mean, mu_quantile, mu_max, V, beta_mean, beta_quantile, beta_max, b), `eta.csv` (type, axle, eta_mean, eta_quantile, eta_max), `tire_fleet_scale.csv` (type, axle, k, factor_line<L> per line), `report.md`.

Conventions: `order` counts from 0 (position in the route, or in the block); `bus` counts from 1; `layover_before_s` is empty for the first trip of a bus; terminus labels are `T1`, `T2`, ... (by smallest facility id); `z_missing` is 1 when an end node of the link has an interpolated height (0 otherwise); `z_from`, `z_to` and `grade` use the interpolated heights; `lanes` is `max(1, round(permlanes))`; `freespeed_mps` is the twin's effective free speed, the link attribute `freespeed` times the link attribute `speedFactor` (1 if absent); `traffic_light` is the link attribute of that name (false if absent). Step 3's `freeflow_s` uses `freespeed_mps`.

## Behaviour to know

- `link_times.csv` holds complete traversals only (an `entered link` followed by the `left link` of the same link). The first and the last link of a trip have no such pair and are absent. The time on the link includes the dwell time at the stops on that link; `dwell_s` is that dwell, and the driving time is `t_leave_s - t_enter_s - dwell_s`. `link_hour_times.csv` gives the median driving time (`median_drive_s`) and the median time on the link (`median_link_s`); step 4 reads it for the congested link-hours.
- A node without a height takes the height interpolated linearly along the distance of the route between the nearest nodes of the route with a height (the nearest one if there is none on one side). `report.md` (step 2) gives the share of the route length with an interpolated height (links with an interpolated end node) and the longest interpolated stretch (consecutive such links of one route).
- Step 4 (one run, no calibration): the extra delay `delta` of a link is the mean twin driving time minus the free-flow time (at least 0). A fixed-time light stands only at the end node of every link with `traffic_light` true (one light per node, the largest R of its links, random offset from `seed`); its program is green, yellow (`signal_yellow_s`), red `R = min(sqrt(2 C delta), signal_red_max_s)`; a light link without traversals takes `signal_red_default_s`. Edges have the free speed, at least `MIN_EDGE_SPEED_MPS` = 1.0 m/s (`sumo_build.py`: the twin has links with a lower speed). A link-hour is congested when the link has no light, is at least `congestion_min_length_m` long, has at least `congestion_min_traversals` traversals in that hour, and its median driving time exceeds both `(1 + congestion_rel)` times the free-flow time and the free-flow time plus `congestion_abs_s`; a variable speed sign (`sumo/speeds.add.xml`) then sets `max(length/median, min_speed_mps)` for that hour. Each stop has `duration=min_dwell_s` and `until` the twin's departure time from the stop, except the last stop of a trip, which has no `until` (the twin's departure from it is the layover). Connections run from every lane `i` of a link to lane `min(i, n-1)` of the next link (`n` its lanes). SUMO runs with `--time-to-teleport time_to_teleport_s` (default 900); the check reports the teleports (SUMO's statistics line `Teleports: N`), the skipped stops (SUMO warnings) and the mean departure delay (`departDelay` of `tripinfo.xml`). The speed-dependent acceleration (`accel_profile`) is written only if SUMO is 1.23 or later (SUMO's ChangeLog: 1.23.0 added `speedTable` and `desAccelProfile` for all car-following models); with SUMO 1.22 (Euler) the vehicle type has the constant `accel`. A signal stop is a halt (speed below 0.1 m/s for at least 2 s) within 30 m before the end of an edge with a light, outside the time of the bus's stops at bus stops. Extra files in `sumo/`: `tls.tll.xml` (the light programs), `speeds.add.xml` (the variable speed signs), `stops_out.xml`, `tripinfo.xml` (SUMO outputs read by the check).
- `order` in `link_times.csv` is the forward match of the traversal to the route's links (-1 if none).
- The dwell of a departure at its first stop includes the wait for the scheduled departure.
- A stop whose link occurs more than once in the route takes the first occurrence at or after the previous stop (forward search).
- Only `transportMode` bus routes of the line are used.

## Steps 5 and 6

- Laws: `laws.py` loads `case_study/scripts/instance/build_instance.py` by its path and exposes its names; `type_key(t)` is the short name with underscores (`MAN_18_E`), `types_for_line(line)` the eligible types.
- Parameters: the global keys of the spec's Parameters table and `vehicles: {<type_key>: {...}}` are in `sim.yaml`. `sim.yaml` holds the values (`depot_xy`, `charge_eff` and the vehicle values included); their sources are in `case_study/vehicle_parameters.md`. A key set to `null` makes the step that needs it stop with an error that names the key (`config.need`). Optional keys: `vbz_loads_csv` (path of the VBZ load table, default `case_study/data/vbz_stop_hour_loads.csv`) and `sumo_bin` (folder of the SUMO binaries, before `SUMO_HOME` and the PATH).
- Blocks longer than the range (spec 0.12, Step 6): before the series are written, each block is split per bus type at the weekly temperature of its largest HVAC power (`energy.split_temperature`; the coldest on a tie), with the trips of seed 1 (`energy.compute_splits`). The walk uses the energy model of step 6 (depot returns and charging) with the mean kWh per km of the block being walked; the block is cut before the first trip after which the state of charge, less the run back to the depot, is below `soc_min`; the rest starts from the depot with `soc_start` and may be cut again. Parts are named `<block>.1`, `<block>.2`, ...; an uncut block keeps its name; a first trip that the range cannot cover is a part of its own with the flag `single_trip_over_range`. `blocks_split.csv` (type, part, block, trips in order separated by `;`, flag) is written first; blockseries, `blocks_km.csv`, `energy.csv`, `damage.csv`, `check57.*` and the block draws of steps 8 and 9 use the parts as blocks, per type. The cuts hold for every week and seed; `report.md` gives the temperature and the cuts per type.
- `block` = the bus number of `blocks.csv`. A block's series runs from the first row of the first trip's floating car data to the last row of its last trip; between trips the bus stands (`terminus` = 1, v = a = 0, n = 0). `stand` is 1 when v = 0 or at a terminus. HVAC is left out only on `terminus` rows, and only if `hvac_standing` is false.
- Load: n after the last stop passed along the route (distance from the link and the position in the link; a junction row continues with speed times period), 0 before the first stop and after the last, capped at `capacity_pax`. A departure without load data takes the mean of its route over all hours, or 0. The same holds for the twin source: a departure without a row for its route and hour takes the route mean over all hours (0 without data).
- Deadhead: detour times the straight line from `depot_xy` to the first and to the last point of the series; energy d times the mean energy per km of the trip rows; the deadhead runs last distance over `deadhead_speed_kmh`. A gap between trips longer than `depot_return_gap_min` and than the two runs becomes a depot return (run to the depot, stay with charging at `depot_charge_kw` and no auxiliary or HVAC power, run to the next terminus); the rows of the runs carry `dh_km`. At the start and the end of a block the runs add their energy and km. The depot time flag compares the charging time with the time from the return to the depot to the next start at the depot: `(t_first + 86400 - 3600 d_start / v_dh) - (t_last + 3600 d_end / v_dh)` seconds, `v_dh` = `deadhead_speed_kmh`.
- `terminus_charge_kw` is `null` (none), a number, or a mapping line -> kW. The terminus charge is capped at SOC 1.
- `read_line_events` also returns the person events per departure (`persons`); the cache of the events has a version, so an older `events_line.pkl` is read again.

## Steps 7 to 9

- Step 7 (`damage.py`, `rainflow.py`): battery cycle and calendar fade from the rainflow count of the SOC series of the block-day, `[soc_start, soc0, SOC rows, soc_end, soc_start]`: the drops of the deadhead runs (times: distance over `deadhead_speed_kmh`) and the closing depot charge are included; tire wear per axle, with the constant `k_a` set so that the mean over the blocks and seeds of the line equals the instance's rate; inverter damage as the Miner sum of the rainflow count of the junction temperature (cycles of range at least `dTj_min`). The tire curvature uses the arc length of the positions and is capped at 1 / `min_turn_radius_m` (a required key per type in `vehicles`, no default; spec 0.15). The laws are those of `build_instance.py` (via `laws.py`). `compare.py` writes `check57.*`.
- Step 8 (`failures.py`): only the proportional repair law (`ardinf`) is supported; an instance with the anchored law `ard1` is rejected. It follows each bus of a schedule day by day: the `H_1` transitory weeks once, then the operating year for the largest number of cycles `C`; a mission week draws, for each day, a block of the line for the bus's type and a seed, uniformly. Each unit has random factors drawn once for its life (battery fade rate, one wear rate per tire, inverter module strength); a replacement draws new ones. The parameters are `battery_factor_cv`, `tire_factor_cv` and `inverter_weibull_shape`.
- Step 9 (`montecarlo.py`): repeats step 8 `n_runs` times (generator seeded by `mc_seed`) and compares the share of failed units in each week with the risk level: epsilon for the battery and each tire, delta + epsilon (delta = 0.01) for the inverter. Epsilon is the instance's value of each cell by default, or the validator's own value from `--epsilon E` (key `epsilon` of sim.yaml).
- Parameters added since step 4: `n_seeds`, `n_runs`, `mc_seed`, `battery_factor_cv`, `tire_factor_cv`, `inverter_weibull_shape`, `time_to_teleport_s`, `depot_return_gap_min`, `curvature_window_m`, `dTj_min`; the per-type keys of the torque-based inverter current (`motors`: per motor `p_max_kw`, `t_max_nm`, `share`, one inverter each; `gear_ratio`, `wheel_radius_m`, `eta_gear`, `eta_motor`, `v_dc`, `cos_phi`; the keys `n_inverters` and `modulation` no longer exist) and of the Foster networks (`foster_igbt`, `foster_diode`, `dT_cool`, `traction_max_kw`, ...). Values and sources: `case_study/vehicle_parameters.md`.
- Load factor (step 5, spec 0.10): each departure and seed multiplies its loads by a Gamma factor of mean 1 and squared coefficient of variation `load_spread_sigma`^2 + 1/nbar (`loads.load_factor`, generator seeded by a hash of seed and departure); the factors are in `load_factors.csv` (departure, seed, nbar, factor), their mean and coefficient of variation in `report.md`.
- Passenger loads: if the twin has no passenger events for the line, `loads.csv` takes the VBZ counts of `case_study/data/vbz_stop_hour_loads.csv` (public data; column `source` of `loads.csv` names the origin).

## Tests

```
python -m pytest simulator/tests -q -p no:cacheprovider
```

Synthetic fixtures in `tests/fixtures/` and `tests/fixtures_step56/` (written by hand; no data of the twin). Steps 8 and 9 are in `tests/test_steps_8_9.py`. The test of the `zstd -dc` fallback is skipped where the command is missing.

## Files

| File | Content |
|---|---|
| `__init__.py` | the package; one line of description |
| `__main__.py` | the command line: the steps, `validate`, `calibrate` and `plot` |
| `config.py` | reads `sim.yaml` and `paths.local.yaml`; the paths of the repository |
| `twin.py` | streaming readers of the twin's network, transit schedule and events |
| `blocks.py` | step 1: trips, termini and the chaining of trips into blocks |
| `segments.py` | step 2: segments of the routes with grades, and the stops with their distances |
| `times.py` | step 3: travel and dwell times from the events of the line's vehicles |
| `sumo_build.py` | step 4, build part: the SUMO plain XML, traffic lights, routes and bus stops |
| `sumo_run.py` | step 4, run part: one SUMO run per seed, the check and the report |
| `loads.py` | step 5: the passenger loads from the twin's boarding events |
| `energy.py` | steps 5 and 6: the series of a block, forces, power, energy and its parts, state of charge; the HVAC power of a MAN type below 7 C comes from the generator's `p_hvac` |
| `calibrate.py` | step 10: the degradation calibration (`calibration.csv`, `eta.csv`, `tire_fleet_scale.csv`) |
| `plot.py` | the consistency plot of one bus and one component |
| `euler/run_sim.sbatch` | the Slurm job that runs one step of `python -m simulator` on Euler |
| `tests/test_steps_1_3.py` | tests of steps 1 to 3 on `tests/fixtures/` |
| `tests/test_step_4.py` | tests of step 4 (SUMO), on `tests/fixtures_step4/` and a toy network |
| `tests/test_step_5_6.py` | tests of steps 5 and 6 on `tests/fixtures_step56/` |
| `tests/test_step_7.py` | tests of step 7 (rainflow, battery, tires, inverter) |
| `tests/test_steps_5_7.py` | end-to-end test of steps 5 to 7 on a tiny synthetic line folder |
| `tests/test_v07.py` | tests of the changes of the specification 0.7 (grade, traction cap, VBZ loads, depot returns, `--set`, `--tag`) |
| `tests/test_seeds.py` | tests of the SUMO seeds (steps 4 to 7 over `n_seeds` runs) and of the step `validate` |
| `tests/test_split.py` | tests of the splitting of blocks longer than the range (step 6) |
| `tests/test_load_factor.py` | tests of the per-departure load factor (step 5) |
| `tests/test_plot.py` | tests of the consistency plot |
| `tests/test_calibrate.py` | tests of step 10 and of `tire_scale.csv` of step 7, on synthetic damage tables |
| `tests/fixtures/events.xml`, `network.xml`, `schedule.xml` | hand-written twin files for the tests of steps 1 to 3 |
| `tests/fixtures_step56/events.xml`, `output_config.xml` | hand-written events and configuration (`sampleSize`) for the tests of steps 5 and 6 |
