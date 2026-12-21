Status: the generator (`scripts/instance/build_instance.py`) builds daily instances (sections 1-7) and weekly
instances (`--period week`, section 8: a one-year operating phase, seasonal increments, cycles for the long-lived
cells, user's choice of 11 Dec 2026), and calibrated weekly instances (`--calibration`, section 8.3).

# Design of the input generator of the case study

The generator writes one input file of the library `fleet_management` (spec version 1.1) for the case study of the
VBZ garage Hardau. Every value below is either a source (the dossier named in the column "Basis") or our estimate.
The decisions of the user are in `zurich_depot_and_lines.md`, sections 8 and 9.

Terms: bus-day = one bus on one line for one day; day type = weekday, Saturday or Sunday; k = day index;
EFC = equivalent full cycle; DOD = depth of discharge; NMC and LFP = the two battery chemistries; Si and SiC =
silicon IGBT and silicon-carbide inverters; N and R = new and retreaded tires.

## 1. Sizes, missions and days

| Item | Value | Basis |
|---|---|---|
| Missions M | 8: lines 31, 89, 70, 67, 83, 99, 76, 42, in this order | `zurich_depot_and_lines.md` s. 8 |
| Buses F | 65: 15 HESS (i = 1..15), 22 MAN 12 E (16..37), 28 MAN 18 E (38..65) | s. 9 (the VBZ battery-bus fleet, unscaled; user, 11 Dec 2026) |
| Components L | 5: battery, inverter, tires steer, tires drive 1, tires drive 2 | our design: the MAN 18 E has two driven axles; on the other types the cell "tires drive 2" is inert (below) |
| Period | one day | to discuss (Status line) |
| Day type of day k | (k - 1) mod 7: 0-4 weekday, 5 Saturday, 6 Sunday; day 1 is a Monday | our design |
| H1, H2 | arguments; H2 a multiple of 7 (the generator refuses another value) | our design |
| Demand d_jk | buses of line j on the day type of day k: columns `n_j_wd`, `n_j_sa`, `n_j_su` of `zurich_city_line_features.csv` | source (our timetable estimate, s. 7) |
| km per bus-day L_jk | columns `km_per_vehicle_wd`, `_sa`, `_su` of the same file; 0 where the line does not run | source (same) |
| Eligibility | MAN 18 E: every line; HESS and MAN 12 E: every line except 31 and 83 | s. 9 (VBZ places against the 95th percentile of the weekday peak load) |

## 2. Bus types

| Item | HESS lighTram 10 Plug | MAN Lion's City 12 E | MAN Lion's City 18 E | Basis |
|---|---|---|---|---|
| Empty mass m (kg) | 12,450 | 14,900 | 22,600 | `bus_types_vbz.md` s. 4 |
| Mass ratio to the MAN 12 E | 0.84 | 1.00 | 1.52 | our computation |
| Nominal battery energy E_nom (kWh) | 333 | 480 | 640 | `bus_types_vbz.md` s. 4 (HESS: our estimate) |
| Usable energy (kWh) | 0.65 E_nom = 216 | 312 | 416 | MAN 12 E source; others our estimate (65 %) |
| Battery packs n | 4 | 6 | 8 | HESS: our estimate; MAN source / our estimate |
| Battery chemistry | LFP | NMC | NMC | s. 9 (HESS: our assumption) |
| Inverter | SiC | Si | Si | s. 9 (our assumption) |
| Drive tires | N | N | R on both driven axles | s. 9 |
| Driven axles | 1 | 1 | 2 | `bus_types_vbz.md` s. 4 |

## 3. Battery (Gamma model)

- Mean increment of a bus-day: mu = c_cal + k_EFC(DOD) * L_jk * e_j / E_nom (scoping, Eq. cs_battery, with t_k = 1).
- Energy per km of bus type b on line j: e_j = r_b * (e_0 + k_theta * theta_j) * (1 + w_j) + P_HVAC / v_j, with
  e_0 = 0.66 kWh/km, k_theta = 0.065 kWh/km per %, P_HVAC = 4.8 kW (scoping, Table tab:cs_parameters), theta_j
  the mean absolute grade and v_j the mean speed (line table), r_b the mass ratio of section 2, and
  w_j = 68 kg * (0.5 * mean weekday peak load of line j) / m_b the passenger mass share (our estimate: the mean
  load on board is half the mean peak; `line_loads.md`, weekday mean).
- DOD of a bus-day = L_jk * e_j / usable energy, at most 1. k_EFC(DOD): NMC by linear interpolation of 2.5e-5
  (DOD 0.4), 3.6e-5 (0.6), 5.1e-5 (0.8), constant outside; LFP 4.0e-5 (`types_battery.md`, Parameters).
- c_cal per day: NMC 2.3e-5, LFP 1.0e-5 (`types_battery.md`).
- Off-mission increment (depot and idle days): `mu_off` = c_cal; `gamma_beta_off` = 60.
- tau 0.20; epsilon 1e-3; `gamma_beta` 60 for every mission; repair ARD-infinity with rho = 1/n (one pack);
  C_rep = price * E_nom with 230 EUR/kWh (NMC) and 140 EUR/kWh (LFP); C_R = C_rep / 0.15 per unit of fade
  (one pack removes 1/n of the fade at D = 0.15, at the price C_rep / n); allow_repair true; allow_replacement an
  argument, default true (to discuss with the period length).
- Initial state mu_0 = 3.75 years * 365 * the mean over the eligible lines of the weekday mean increment of the
  bus type, at most 0.15 (our estimate: the VBZ buses were delivered from 2022).

## 4. Inverter (rainflow model, Hoeffding bound)

- Mean increment of a bus-day: mu = delta_stop * G_j * s_j * L_jk (scoping, Eq. cs_inverter, F_k = 1).
- Si: delta_stop = 3.58e-7, G_j from the grade of the line at Delta T_ref = 40 K, tau = 0.573.
  SiC: delta_stop = 1.05e-8, G_j at Delta T_ref = 22.6 K with the factor 0.33 of the sintered set, tau = 0.395.
  The functions of `scripts/inverter/sic_params.py` and `scripts/depot_choice/assess.py` give delta_stop and G_j;
  the generator imports or copies them (`types_inverter.md`, Parameters).
- Support of the increment (`support`) = 1.725 mu (Si), 1.74 mu (SiC); `bound_method` hoeffding.
- No off-mission increment. allow_repair false (rho is irrelevant; set 1); allow_replacement true;
  C_rep 6,600 EUR (Si) and 11,800 EUR (SiC) (our conversion of the middle of the US$ ranges at 0.92 EUR per US$);
  C_R 0.
- Initial state mu_0 = 3.75 years * 365 * the mean weekday increment of the type over its eligible lines, at most
  0.5 tau.

## 5. Tires (inverse Gaussian model)

- Mean increment of a bus-day for axle set a: mu = r_a * f_BEB * L_jk * q_b,a (scoping, Eq. cs_tire, q_j = 1), with
  f_BEB = 1.35 and r_a = 0.15e-3 mm/km (steer N), 0.16e-3 (drive N), 0.19e-3 (drive R) (`types_tires.md`).
- Axle-load factor q_b,a (our estimate): the empty mass of the axle over that of the same axle of the MAN 12 E,
  with the shares steer 1/3, drive 2/3 for the two-axle buses and steer 0.30, drive 1 0.35, drive 2 0.35 for the
  MAN 18 E. So q = 0.84 (HESS, both axles), 1 (MAN 12 E), 1.37 (MAN 18 E steer) and 0.80 (MAN 18 E each drive
  axle).
- tau: steer N 17.5 mm, drive N 18.4 mm, drive R 17.0 mm; eta 0.09; epsilon 1e-3.
- Repair: regroove, ARD-infinity, rho 0.2 (N), 0.15 (R). With P = 700 EUR per new tire (our estimate):
  C_rep per set = 2P (steer), 4P (drive N, twin tires), 2P (drive R: four retreads at half price);
  C_R per mm and set = 0.08P, 0.16P, 0.19P (`types_tires.md`).
- No off-mission increment (`types_tires.md`, calendar ageing not relevant to tread wear).
- Initial state, staggered so that the buses do not all wear out together: mu_0 = (((i - 1) mod 5) / 5) * cap, where
  cap is the inverse Gaussian mean cap of the cell (0.396 tau at epsilon 1e-3 and eta 0.09). So every tire set starts
  below its cap, at 0, 0.2, 0.4, 0.6 or 0.8 of it. With a start of up to 0.4 tau, 13 buses of the weekly instance
  started above the cap and needed a depot week in week 1, with 4 buses free: the model was infeasible (Euler job
  24483964, 11 Dec 2026).
- The inert cell "tires drive 2" of the two-axle buses: tau 1, mu 0 on every mission, mu_0 0, both flags false,
  C_rep and C_R 0, model inverse Gaussian with eta 0.09.

## 6. Costs and run options

- C_M, the cost of one depot day of one bus: 600 EUR (our estimate: one working day of a mechanic and the bus out of
  service; no source read gives it).
- C_D = 0; encoding `bigm`; reliability_impl `exact` where it applies.
- Objective `evaluation_total` with E = H1 + C_max H2, where C_max is the largest number of cycles of a cell of the
  instance, inferred from its inputs (weekly design: battery and inverter with 10 cycles, so E = 533 weeks); E covers
  the operating years that the longest chain of cycles stands for (user, 14 Dec 2026: "Fix the objective mode to
  evaluation_total from now on"; "do not hard code "10" but make it input-dependent"). The mode prices the
  transitory weeks once. In `operating_average` they cost nothing, and a warm start replaced 52 batteries there at
  no cost in the objective (6.2 million EUR at the prices of this design). EUR per week = objective / E.
- Every value above that is "our estimate" is a command-line argument or a constant at the top of the script, so a
  run can change it.

## 7. Outputs and checks of the generator

- One YAML or HDF5 file (chosen by the extension), with the keys of spec version 1.1.
- A short report (Markdown, beside the file): the parameters used, the increments per bus type, line and day type,
  and the counts of eligible buses per line.
- Checks after writing: `fleet_management.config.load_config` accepts the file; the greedy warm start
  (`build_greedy_warm_start`) runs on it; the structural validator passes on the greedy schedule. None of them
  needs Gurobi.

## 8. Weekly periods, seasons and cycles (user's decisions, 11 Dec 2026; to build)

Decided by the user on 11 Dec 2026, after the first instance showed that a short operating phase forces a new
inverter (no repair) in every repetition:

| Item | Decision |
|---|---|
| Period | one week; a bus serves one line for the whole week; a depot visit takes the whole week |
| Horizon | H2 = 52 weeks (one operating year, repeated); H1 = 13 to 26 weeks (3 to 6 months) |
| Seasons | the increments vary over the 52 weeks with the season; the battery is certainly affected |
| Battery | one component (the number of cells is not known); repaired by a change of cells, ARD-infinity with rho = the share of cells changed (an input); and replaced |
| Long-lived cells | battery and inverter: C = 10 cycles of the operating year (a replacement horizon of 10 years) |
| Shared variables | the assignment x and the repair variables x^m are the same in every cycle (the repair is a short-life action: the life of the cells) |
| Per-cycle variables | the states (degradation, anchors) and the replacement variables x^{r,c}, c = 1..10, of the long-lived cells |
| Loop | the loop row applies to the last cycle: s^C_T <= y^s; cycle c >= 2 starts from the end of cycle c - 1 |

Our notes (main session):

- Depot rows per cycle: x^m_{ilk} + x^{r,c}_{ilk} <= x_{i0k} for every c; a depot week is paid every year, also
  when only one cycle uses it for a replacement (a small overestimate).
- The degradation removed by a repair depends on the state, so the repair cost variable z is per cycle, and the
  cost of the long-lived cells enters the operating phase as (1/C) * sum over c.
- Reliability rows on every week of every cycle.
- Weekly increment of a bus assigned to line j: the line's weekly vehicle-km (5 weekdays, Saturday, Sunday)
  divided by its weekday buses, times the rates; weekly demand = the weekday demand (61 of 65 buses, so 4 free
  for the depot each week).
- Seasons: weekly air temperature of Zurich (MeteoSwiss, hourly since 1980, `simulation_tools.md`); battery
  calendar fade by temperature (BLAST-Lite models) and heating energy in winter; inverter coolant factor F_k
  (our estimate: no source links it to the air temperature); tires: no seasonal effect (no source).
- Size, to measure by building the model on Euler without solving: per bus 2 long-lived cells x 10 cycles x 52
  weeks of states, and the replacement binaries of each cycle.
- Literature: search for nested or multi-level cyclic maintenance schedules before calling the idea new.
- Work: spec version 1.2 (input `cycles` per cell, default 1; the rows above; result keys per cycle; the greedy
  heuristic, the validators and the reference model), then the generator for weekly periods and seasons.

### 8.1 Design of the weekly generator (main session, 11 Dec 2026)

Sections 1-7 hold unless this section replaces them. w = 1..52 is the week of the year; T_w the mean air
temperature of week w at Zurich-Fluntern (`data/zurich_weekly_temperature.csv`, column mean_c); T_ann its
annual mean.

| Item | Rule | Basis |
|---|---|---|
| Period | one week; the operating week h = 1..52 is week h of the year; the transitory phase holds the H1 weeks before it, the weeks 53 - H1 .. 52 of the year before | our design |
| H1, H2 | H1 = 13 (argument, 13-26); H2 = 52 | user, 11 Dec 2026 |
| cycles | battery 10, inverter 10, tires 1 | user, 11 Dec 2026 |
| km per bus-week K_j | (5 veh_km_wd + veh_km_sa + veh_km_su) / n_j_wd of the line table | our design: the weekday buses serve the line all week |
| Demand d_jw | n_j_wd for every week | our design |
| Battery, mission week | mu = 7 c_cal + k_EFC(DOD) * K_j * e_bj(T_w) / E_nom, with e_bj(T) = r_b (e_0 + k_theta theta_j)(1 + w_j) + P_HVAC(T) / v_j and DOD = (K_j / 7) e_bj(T_w) / usable energy | sections 3 and 8; the cells stay near 25 °C in service, so no calendar temperature factor in a mission week (scoping, the eCitaro keeps its cells at 25 °C) |
| Heating power P_HVAC(T) | 4.8 kW at T >= 10 °C; 4.8 + 0.48 (10 - T) kW below, so 14.4 kW at -10 °C | our estimate through the two values of scoping and `scripts/battery/line_increments.py` (P_HVAC_MEAN 4.8 kW, P_HVAC_WINTER 14.4 kW at -10 °C) |
| Battery, off-mission week (depot or idle) | mu_off = 7 c_cal f_cal(max(T_w, 10 °C)) | our estimate: a parked bus in the garage does not fall below 10 °C |
| Calendar temperature factor f_cal(T) | linear between the points 10 / 20 / 25 / 30 / 35 °C: LFP 0.37 / 0.72 / 1 / 1.37 / 1.85; NMC (midpoints of the ranges) 0.375 / 0.72 / 1 / 1.41 / 2.03; constant beyond the ends | `types_battery.md`, section 2 (T1a-T1e) |
| Cycle fade by temperature | no factor (f = 1) | `types_battery.md`: the sign differs between NMC cells; LFP 1.48 at 10 °C from one cell only |
| Inverter | mu = delta_stop G_j s_j K_j F(T_w), with F(T) = N_f(Delta T_ref, T_jmin,ref) / N_f(Delta T_ref, T_jmin,ref + T - T_ann), T_jmin,ref = 60 °C | our estimate: the coolant follows the air temperature one to one; no source links them (scoping, inverter item) |
| Inverter support | 1.725 mu (Si), 1.74 mu (SiC), as for a day | conservative for a week |
| Tires | mu = r_a f_BEB K_j q_b,a; no season | `types_tires.md`: no source gives a seasonal effect |
| C_M | 600 EUR per depot week | our estimate, as for a day (one working day of a mechanic; the bus waits as reserve the rest of the week) |
| Initial states | battery and inverter: 3.75 years x 52 x the mean weekly increment over the eligible lines (battery at most 0.15, inverter at most 0.5 tau); tires staggered as in section 5 | our estimate |

Heating rule of the MAN types (main session, 21 Dec 2026). The VBZ MAN Lion's City 12 E carries a heat pump and a diesel heater, "activated at temperatures below 7 C", and the heat pump used 0.84 kWh on a 44 km winter round trip (`bus_types_vbz.md`, source B9, Table 1). For the two MAN types, in a week with T_w < 7.0 C, the electric HVAC energy is therefore 0.84 / 44 = 0.0191 kWh/km (constants `HP_KWH_PER_KM`, `HP_T_DIESEL`, `HP_TYPES` in `build_instance.py`), instead of P_HVAC(T) / v_j. At 7.0 C and above, and for the HESS type always, P_HVAC(T) is unchanged. The simulator uses the same function (`p_hvac(temp, type_name, v)`).

### 8.2 Linear rows, units and big-M constants (user's decisions, 12 Dec 2026)

Sections 1-8.1 hold unless this section replaces them.

- **Linear rows only** (user: *"I don't want non-convex constraints for now. In particular, I want linear only,
  possibly. Even if it is more conservative, I prefer a simpler problem to solve."*). The battery (Gamma, sharp cap)
  and the tires (inverse Gaussian, mean cap) already have linear rows. The inverter changes from the exact Hoeffding
  row (a nonconvex quadratic constraint) to its tangent, written as a Chernoff row: `bound_method` chernoff,
  `cgf` = s m + s^2 b^2 / 8 per mission and period (Hoeffding's lemma, with the support b of section 4),
  `cgf_0` = s mu_0, `cgf_new` = s mu_new, `cgf_off` 0. Reason and proof: scoping, Proposition "Hoeffding tangent".
- **Chernoff parameter s, per cell:** a = mean(b^2) / mean(m) over the eligible lines and the 52 weeks;
  mu* = the smaller root of (2/kappa)(tau - mu)^2 = a mu; s = 2 kappa / (tau - mu*). The row is exact at mu*, where
  the exact Hoeffding row binds on a typical trajectory. Values (main session, 12 Dec 2026, weekly instance):
  HESS mu* = 0.97 tau, s = 1185; MAN 12 E and 18 E mu* = 0.92 tau, s = 295-299 (with independent days, below).
- **Units** (user: *"make the tolerance uniform"*): every damage in percent of its own limit, so tau = 100 at every
  cell. Multiplied by 100/tau: tau, every mean increment, mu_0, replacement_mu, support. Divided by it: the Gamma
  rates and C_R. Unchanged: eta, epsilon, rho, C_rep, C_M, K. So Gurobi's absolute tolerances (FeasibilityTol 1e-6,
  IntFeasTol 1e-5) mean the same for every component.
- **Big-M constants** (user: *"I approve the tightening of the M bound"*): spec version 1.3, Eq. a_mmu,
  M_s = max(s_0, s_new, sbar_row) + the largest off-mission increment of s. For the tires M_mu is the cap,
  0.396 tau, instead of tau.
- **Independent days** (user, 12 Dec 2026: *"the days in a week can be assumed independent"*): the inverter
  damage of a week is the sum of seven independent daily terms, each with width b_d = 1.725 m_d (Si) or 1.74 m_d
  (SiC). The Hoeffding budget of a week is B_w = sum_d b_d^2 = rho_j b_w^2, with
  rho_j = (5 km_wd^2 + km_sa^2 + km_su^2) / (5 km_wd + km_sa + km_su)^2 per line (1/7 <= rho_j <= 1), and
  cgf = s m + s^2 B_w / 8. With one worst week as the term (b_w^2), the exact Hoeffding row bound at 80-92 % of tau,
  against a margin of 4-9 % of tau with daily periods (scoping, table tab:cs_inv_bounds).

### 8.3 Calibrated increments (`--calibration`; spec/simulator_spec.tex, "Step 10: degradation calibration")

```
python build_instance.py --period week ... --out confidential/instance.h5 --calibration DIR [--aggregation mean|quantile|max]
```

- **Input.** `calibration.csv` and `eta.csv` of step 10 of the simulator in `DIR`. Weekly mode only. Default aggregation: mean (columns `mu_<A>`, `beta_<A>`, `eta_<A>`; the support `b` is the same for all).
- **Mission increment.** For a bus of a type, a line and a component with a row, mu^A in its original unit, for every operating and transitory week column (the week of the year of the column). The generator then scales it as its own increments (c = 100 / tau).
- **Battery.** `gamma_beta` and `gamma_beta_trans` become arrays (F, L, M, weeks): beta^A where there is a row, `GAMMA_BETA` elsewhere, divided element-wise by c. `gamma_beta_off` is unchanged.
- **Inverter.** The support is b (original unit, scaled like mu). The Chernoff parameter s and the CGF are computed from it as from the generator's own support (a = mean(rho b^2) / mean(m) uses the calibrated m and b). Where a week has no b, the generator's support is used.
- **Tires.** eta of the cell = eta^A of (type, axle). The inert cell keeps the generator's eta.
- **Unchanged.** Pairs without a row, off-mission terms, initial states (computed from the generator's own increments) and replacement values. A cell whose rows were flagged has no row and counts as uncalibrated.
- **Report.** A section names the folder and the aggregation and lists, per type, line and component, `calibration (n/52)` or `generator`.
- **Guard.** The calibrated instance is derived from the Zurich digital twin: the output path must contain the word `confidential`, else the generator stops before writing.
- **Note.** A larger eta lowers the tires' reliability cap; the initial states (mu_0) are not recomputed, so the cap check after writing can flag a cell.
