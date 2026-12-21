# Computation scripts of the component dossiers

The research agents wrote these scripts in the session scratchpad on 9 Nov 2026. They were copied here so
that the numbers of the dossiers can be rebuilt. The dossiers cite them under their scratchpad paths
(`scripts_bat\`, `scripts_tyre\`, `scripts_inv\`).

| Script | Dossier | What it computes |
|---|---|---|
| `battery/blast_numbers.py` | `component_battery.md` | calendar and cycle fade coefficients from the NREL BLAST-Lite models |
| `battery/blast_types.py` | `types_battery.md` | calendar and cycle fade of the NMC and LFP cell models of NREL BLAST-Lite, retyped from its code (11 Dec 2026) |
| `battery/type_checks.py` | `types_battery.md` | the checks of section 4 of the dossier: MAN's lifetime claim and the field data against the fade values |
| `battery/line_increments.py` | `component_battery.md` | battery fade per line and period |
| `tires/line_increments.py` | `component_tires.md` | tread wear per line and period |
| `tires/usable_fraction.py` | `component_tires.md` | the share of the tread usable at a given spread of the wear rate |
| `inverter/calib_lines.py` | `component_inverter.md` | the temperature swing per stop that meets the design life |
| `inverter/damage_lines.py` | `component_inverter.md` | Miner damage of the power modules per line and period |
| `inverter/weibull_choi.py` | `component_inverter.md` | the Weibull shape of power-cycling life from Choi et al. 2017 |
| `inverter/bound_margins.py` | scoping.tex, table "Share of the threshold [...]" (`tab:cs_inv_bounds`) | the margin that the Hoeffding, Bernstein and Cantelli rows keep at the last admissible period; it reproduces the values for lines 759 and 768 and gives those for lines 31 and 83 (11 Dec 2026) |
| `inverter/check_new_sources.py` | `component_inverter.md` | cross-checks of the inverter dossier: the sintered-chip model against the Semikron 2011 example, and the stop rate of the calibration against the 10 km per operating hour that Semikron assumes for a city bus (10 Nov 2026) |
| `inverter/sic_params.py` | `types_inverter.md` | the parameters of the silicon IGBT and silicon-carbide inverter types: reference swing, damage per stop, increments on lines 31 and 83, threshold (11 Dec 2026) |
| `bus_types/stzh_tables.py` | `bus_types_vbz.md` | the fleet tables of the VBZ page "Batteriebusse", read from the data attributes of the page source |
| `bus_types/tg_records.py` | `bus_types_vbz.md` | every non-empty field of chosen records of the Swiss type-approval file `TG-Automobil.txt` |
| `bus_types/vbz_rows.py` | `bus_types_vbz.md` | the rows of the Swiss vehicle stock file for the VBZ battery buses |
| `loads/line_loads.py` | `line_loads.md` | the passenger load per trip and its peak, per line, direction, day type and hour band, from the VBZ passenger counts of 2025 (11 Dec 2026) |
| `loads/stop_hour_loads.py` | `line_loads.md` | the mean weekday passenger load per stop and departure hour for the eight lines, from the VBZ passenger counts of 2025; output `case_study/data/vbz_stop_hour_loads.csv` |
| `loads/hardbruecke_spread.py` | `demand_spread.md`, section 6 | the day-to-day spread of the passenger counts at the stop Hardbruecke, by hour, from the open counts of 2024 and 2025 (the data are not in the repository); output `case_study/data/hardbruecke_spread_by_hour.csv` |
| `eps_cost.py` | scoping.tex, paragraph "Risk level" (`tab:cs_eps_cost`) | the largest admissible mean damage as a share of the threshold at three risk levels, for the tires, the battery and the inverter (11 Dec 2026) |
| `depot_choice/assess.py` | `zurich_depot_and_lines.md`, section 8 | the mean increments per bus-day and per km of every line of the three depots, and their spread (10 Dec 2026) |
| `depot_choice/table_rows.py` | `zurich_depot_and_lines.md`, section 8 | the rows of the scoping table of the case-study lines, from the output of `assess.py` |
| `instance/build_instance.py` | `instance_design.md` | the input file of the case study (YAML, JSON or HDF5), its report and the checks without Gurobi: `load_config`, the greedy warm start and the structural validator (11 Dec 2026) |
| `instance/README.md` | `instance_design.md` | the manual of the input generator, the solver script and the depot-rotation start: arguments, units, weekly mode |
| `instance/rotation_start.py` | `instance_design.md` | a periodic depot-rotation schedule for the weekly instance, written as a warm-start source with a report; needs numpy and scipy only |
| `instance/symmetry_classes.py` | `../../records/symmetry_options.md` | the classes of identical buses of an input (buses equal in every bus-indexed array) and the order of their symmetry group |
| `instance/basis_nullvector.py` | the docstring of the script | the columns and rows that make the optimal LP basis of the model nearly singular: the smallest singular values of the basis matrix and where the mass of their vectors sits (needs Gurobi, numpy and scipy) |
| `instance/perturb_instance.py` | the docstring of the script | an HDF5 input with the identity of identical buses broken by a tiny factor, on the increments or on the costs only |
| `instance/solve_case.py` | `instance_design.md` | solves one case-study input with `fleet_management` (Gurobi needed), runs the structural validator on the result, optional IIS and warm start |
| `instance/run_case.sbatch` | `instance_design.md` | the Slurm job that runs `solve_case.py` on one input on Euler |
| `weather/weekly_temperature.py` | `instance_design.md` | the weekly air temperature of Zurich / Fluntern from the MeteoSwiss daily means, 2016-2025 by default; its output has the form of `data/zurich_weekly_temperature.csv` |
| `bus_types/best_buses.py` | `bus_types.md` | the electric buses in the Swiss vehicle stock file `BEST_ANDERE.txt`, with statistics of the registered empty mass per type approval |
| `bus_types/tg_buses.py` | `bus_types.md` | the electric bus type approvals of the file `TG-Automobil.txt`: a summary row per approval and the full fields, with counts by brand |
| `bus_types/tg_compact.py` | `bus_types.md` | a compact listing of the electric bus type approvals, from the full output of `tg_buses.py` |
| `bus_types/tg_header.py` | `bus_types.md` | the column headers of `TG-Automobil.txt` with their indices |
| `bus_types/tg_values.py` | `bus_types.md` | the count of the values of one or two columns of `TG-Automobil.txt` |
| `bus_types/vts_article.py` | `bus_types.md` | the text of one article of the Fedlex XML of the VTS ordinance |
| `plausibility/energy_split_report.py` | `../../scoping.tex`, section "Calibration" | the energy per km of the simulator by part (drive, recuperation, auxiliaries, HVAC), per line, bus type and season, against the VBZ trip (B9), the Munich run (B10) and the generator; aggregates only |
| `simulation/block_check.py` | `simulation_tools.md` | the share of GTFS trips with a `block_id`, and the trips per block, by route prefix |
| `simulation/ckan_show.py` | `simulation_tools.md` | the main fields and the resources of a CKAN `package_show` JSON file |
| `simulation/html2txt.py` | `simulation_tools.md` | a downloaded HTML file converted to plain text |
| `simulation/istdaten_scan.py` | `simulation_tools.md` | the rows of an Ist-Daten zip chunk counted by operator, with samples kept for VBG and VBZ |
| `simulation/istdaten_umlauf.py` | `simulation_tools.md` | the rows, trips and `UMLAUF_ID` use per line of chosen operator lines in one Ist-Daten day |
| `simulation/meteo_count.py` | `simulation_tools.md` | the count and range of the hourly air temperature in MeteoSwiss SMN `h_recent` files |
| `simulation/pdf2txt.py` | `simulation_tools.md` | the text of a PDF, with one page marker per page |
| `simulation/reisende_sample.py` | `simulation_tools.md` | the counts of the VBZ passenger-count sample (`REISENDE.csv`) and the line table |
| `simulation/soll_ist_sample.py` | `simulation_tools.md` | the rows, lines, vehicles and delays of a sample of the VBZ Fahrzeiten SOLL-IST file |
| `simulation/zip_listing.py` | `simulation_tools.md` | the members of a zip, from its tail chunk (central directory) or from the whole file |
| `simulation/zip_partial_extract.py` | `simulation_tools.md` | chosen members extracted from the first bytes of a remote zip |
| `simulation/zvv_gtfs_check.py` | `simulation_tools.md` | what the ZVV GTFS holds for chosen lines: routes, trips and shapes |
