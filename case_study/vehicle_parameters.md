# Vehicle parameters for steps 5 to 7 of the bus simulator

Status: done (14 Dec 2026). Tables for steps 5, 6 (with "Depot and charging"), 7a, 7b and 7c filled; sixteen new
sources (P1-P16) entered with their evidence basis; gaps in section 7. Section 5.1 (cooling of the inverter) gives
maker values for the cooler and the module's Foster network, checks of the calibrated R_sf against the reference
inverter's own curves, and proposed values. The values are in `simulator/sim.yaml`; the choices of the main session
are in section 8 (the Foster networks of the MAN types adopted 14 Dec 2026 from P13 and P14). Section 5.2 (inverter
sizing, 14 Dec 2026, sources P17-P23): the reference inverter is compatible with the three types, at the edge of its
short-time rating; the large simulated swings come mainly from the simulator's current law (current from the power at
a fixed voltage), not from an inverter that is too small. Next, if wanted: the choice among the proposals of sections
5.1 and 5.2 (a torque-based current law); the items of section 7.1 that need VBZ or the makers; the review of the
differences listed at the end of section 8.

This file gives, for each of the three VBZ battery-bus types, the parameters that steps 5 to 7 of the simulation
chain need (`scoping.tex`, table "Proposed simulation chain", label `tab:cs_sim_chain`). Steps 1 to 4 are in
`spec/simulator_spec.tex`. Acceleration, braking, dwell times and signals are in `bus_dynamics_sources.md` and are
not repeated here.

## Terms used

- **HESS**: HESS lighTram 10 Plug (10.8 m); **12 E**: MAN Lion's City 12 E (12.2 m); **18 E**: MAN Lion's City 18 E
  (18.1 m, articulated, two driven axles).
- **SOC**: state of charge. **DOD**: depth of discharge. **EFC**: equivalent full cycle.
- **HVAC**: heating, ventilation and air conditioning. **Auxiliaries**: the other electric loads (doors, air
  compressor, steering pump, displays, lights, battery cooling).
- **IGBT**: insulated-gate bipolar transistor (silicon, Si). **SiC MOSFET**: silicon-carbide metal-oxide-semiconductor
  field-effect transistor. **Inverter**: the converter between the battery (direct current, DC) and the motor
  (alternating current, AC). **DC link**: the DC input of the inverter. **Junction temperature**: the temperature of
  the semiconductor chip.
- **Foster network**: a thermal model made of RC pairs (thermal resistance R_i in K/W, time constant τ_i in s); the
  thermal impedance is Z_th(t) = Σ R_i (1 − exp(−t/τ_i)).
- **Steer axle / drive axle**: the front axle and the driven axle(s). **Twin tires**: two tires side by side at each
  end of an axle.
- **Dossier codes**: BTV = `bus_types_vbz.md`; BT = `bus_types.md`; ID = `instance_design.md`; CB =
  `component_battery.md`; TB = `types_battery.md`; CT = `component_tires.md`; TT = `types_tires.md`; CI =
  `component_inverter.md`; TI = `types_inverter.md`; ST = `simulation_tools.md`. "BTV, B8" is source B8 of
  `bus_types_vbz.md`, and so on. New sources of this file are P1, P2, ... (section 6).
- **Basis**: "read in source" = a document (or a dossier that read it) states the value; "our estimate" = a value
  derived or assumed here, with the reasoning in the same row.

## 1. Step 5: energy and power

Model (Konzept 2025, Eqs. 1-2, read in full, entry P1): F_R = F_RW + F_RA + F_RC + F_RI, with F_RW = m g μ,
F_RA = c_w A ρ_A v² / 2, F_RC = m g sin λ, F_RI = a_x (e_i m_net + m_pl). Battery power = traction power over the
drive efficiency (or times the recuperation efficiency when braking) + HVAC + auxiliaries.

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Empty mass m_net, registered, driver of 75 kg included | 12,350 (8 buses of 2022); 12,450 (7 of 2024) | 14,900 (15 of 2022); 14,750 (7 of 2023) | 22,400 (4 first); 22,600 (24 later) | kg | BTV, section 3, rows "Empty mass, registered" (primary: Swiss register, BTV B8) | read in source (dataset counted) |
| Empty mass used by the instance | 12,450 | 14,900 | 22,600 | kg | ID, section 2 | read in source (our dossier) |
| Mass per passenger m_pl / n | 68 | 68 | 68 | kg | Heide 2025, section 3.3.2 (ST, T6; `scoping.tex`, step 5); the same 68 kg dummies in the TÜV run of the 12 E (BTV, B10 p. 2) | read in source |
| Places, register total (seats incl. driver + standing) | 83 (27 + 56) | 76 (2022 buses); 78 (2023) | 112 (4 first); 113 (24 later) | persons | BTV, section 3, rows "Passengers, register" (B8, B14) | read in source; the split of the register fields is BTV's reading |
| Places at VBZ "kundenoptimale Auslastung" | 60 | 67 | 103 | persons | BTV, B1 | read in source |
| Gross mass, approved (technical) | 21,200 (registered 18,600) | 20,000 | 30,000-31,000 | kg | BTV, B7 field 53; B8; B11 p. 21 | read in source |
| Length; width; height | 10.80; 2.55; 3.30 | 12.20; 2.55; 3.32 | 18.10; 2.55; 3.32 | m | BTV, B1 | read in source |
| Maximum speed | 80 | 85 | 85 | km/h | BTV, B1 (also in `bus_dynamics_sources.md`) | read in source |
| Tire rolling radius (dynamic) | 465-476 | 460-479 | 460-479 | mm | BTV, B7 fields 69-70 (approved range) | read in source |
| Gear ratio (one speed) | 5.00-10.00 (range of the approval) | 5.12 | 5.12-6.19 | - | BTV, B7 fields 17-18; B10 p. 2 (12 E: 5.12) | read in source |
| Motor, power | Siemens PSM "1DB20* / 1CS2*": 230 kW at 1,000/min; 176 kW for 30 min | central PSM (Scania/MAN MG4115-1, MAN GE21F1): 160 kW continuous, 240 kW maximum | two central motors on axles 2 and 3: approval 160 + 240 kW; maker 267 kW continuous, 320 kW maximum; 30 min 107 + 160 kW | kW | BTV, B7 fields 25-29, remark 28; B10 p. 2; B11 p. 21; B12 | read in source |
| Motor, torque | 3,000 | 2,100 (bus_types.md V6: 2,100 / 3,500 for the same motor of the 10 E) | 3,500 (data sheet; per bus) | Nm | BTV, B7 field 29 (HESS); B12 (12 E, 18 E); BT, V6 | read in source |
| Regenerative braking | yes | yes | yes, on two driven axles | - | BTV, B7 field 23; B11 p. 12 | read in source |
| Rolling resistance coefficient μ | 0.0055 | 0.0055 | 0.0055 | - | P5, Sect. 4.3 ("an average bus-tyre rolling resistance of 5.5 N/kN", carried from a dissertation of RWTH Aachen, 2017, their ref. [3]); coast-down tests of a 12 m battery bus on four surfaces: μ about doubles from smooth asphalt to Belgian blocks (P5, Fig. 15, values normalised) | read in source (carried by P5); the same μ for the three types is our estimate. Check: the urban tyres of TT, T5 p. 57 carry EU label rolling-resistance class C (Conti Urban HA 5) or B to D; the class limits of EU Regulation 2020/740 could not be read (section 7) |
| Drag coefficient c_w | 0.6 | 0.6 | 0.6 | - | P6, example vehicle type "ElectricBus" ("the values for a city bus from the original publication", Kurczveil et al. 2014) | read in source, but weak: P6 is a demonstration of software (battery 2 kWh, frontal area 5 m²), not a measured bus. Our estimate: keep 0.6 and vary 0.5-0.8 in a sensitivity run; no measured c_w of the three types found (section 7) |
| Frontal area A | 7.6 | 7.6 | 7.6 | m² | width × height × 0.9 from BTV, B1 (2.55 m × 3.30-3.32 m) | our estimate: the outline of the front is not a full rectangle (rounded roof edges, gap under the bumper); the factor 0.9 is our assumption. Air drag is a small share at 15-25 km/h (our computation: at 25 km/h, F_RA = 0.6 × 7.6 × 1.2 × 6.9² / 2 = 130 N, against F_RW = 0.0055 × 14,900 × 9.81 = 800 N) |
| Air density ρ_A | 1.2 (or ρ_A = p / (287.05 T) from the hourly air temperature T in K, with p about 960 hPa at about 410-620 m of the lines) | same | same | kg/m³ | ideal gas law; height range of the lines in `zurich_depot_and_lines.md`, section 7.2 | our estimate |
| Rotating-mass factor e_i | 1.10 | 1.10 | 1.10 | - | P7, Sect. 2, Eq. (2): "M_equ = 0.1 · M", from a literature range of 7 % to 13 % | read in source (an assumption of one peer-reviewed study); acts on m_net only, as in P1 Eq. 2 |
| Drive efficiency, battery to wheel (inverter, motor, gearbox) | 0.85 | 0.85 | 0.85 | - | inverter alone: 2.4 kW loss at about 177 kW output, so about 98.6 %, at the rated point of P2 (p. 1; our computation); P1 uses a motor map plus constant gearbox and power-electronics efficiencies, without numbers; P6 example: 0.9 | our estimate: 0.98 (inverter) × 0.92 (motor, part load; no source) × 0.95 (single-stage gear and axle; no source) ≈ 0.86; calibrate on the measured runs below |
| Recuperation efficiency, wheel to battery | 0.85 | 0.85 | 0.85 (two driven axles, so more braking can be electric) | - | P6 example: 0.9; BTV, B11 p. 12 (the 18 E recovers more braking energy with two driven axles) | our estimate: the same chain in reverse; electric braking limited to the motor peak power (240 kW for the 12 E, 320-400 kW for the 18 E, 230 kW for the HESS) and to about 5 km/h and above (no source) |
| Calibration targets for the drive efficiency | none measured | 0.56 kWh/km propulsion at the battery (Munich, 8-13 °C, 14 passengers, trained driver, 550.8 km); 1.30 kWh/km drivetrain on a VBZ winter round trip of 44 km | none measured | kWh/km | BTV, B10 p. 6 and B9 Table 1 (P1 Table 1) | read in source (our arithmetic of BTV) |
| HVAC electric power over air temperature T | 0.89 × the 12 E value | P_HVAC(T) = 4.8 kW for T ≥ 10 °C; 4.8 + 0.48 (10 − T) kW below, so 14.4 kW at −10 °C | 1.48 × the 12 E value | kW | ID, section 8.1 (from `scoping.tex`: 8 kW mean auxiliary power less 40 % for the heat pump; 24 kW of heating at −10 °C, CB, B6). Checks on a 12 m battery bus with CO2 heat pump and electric heaters (Solaris Urbino 12 electric, June-December 2021, 4-34 °C): HVAC mean 5.8 kWh/h, 4.1 kWh/h after a better control; heating at most 8.8 kWh/h at 12 °C; cooling 0.4 kWh/h at 22 °C rising to 8.6 kWh/h at 34 °C; heat-pump COP 2.7-4.3 at 10-20 °C and 2.4-2.7 at 0-5 °C (P8, Sects. 3.2, 4) | 12 E: our estimate (ID); HESS and 18 E: our estimate, scaled by the length (10.8 / 12.2 and 18.1 / 12.2), because the instance uses one P_HVAC for all types. The VBZ 12 E heats with diesel below 7 °C (BTV, B9 Sect. 1.2; heat pump 0.84 kWh on the 44 km winter trip), so below 7 °C the electric HVAC power of the VBZ MAN buses is lower than P_HVAC(T); no source gives the share |
| Constant auxiliary power (doors, air compressor, steering, cooling, 24 V system) | 2.0 | 2.2 | 3.0 | kW | 12 E: 52.3 kWh of "auxiliary units" in 24 h on the TÜV run, 8-13 °C (BTV, B10 p. 6), so 2.2 kW (BTV's arithmetic); this includes some HVAC. Ranges of single loads on a 12 m battery bus: air compressor up to 5 kW, steering pump up to 2.75 kW, battery cooling up to 2.75 kW, all rarely at full power (CB, B6) | 12 E: read in source (our arithmetic); HESS and 18 E: our estimate (scaled by length; the 18 E has one more door and a second axle to air-brake) |

## 2. Step 6: state of charge and charging

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Nominal (installed) energy E_nom | 333 (sources give 333 or 349) | 480 (6 packs × 80 kWh) | 640 (8 packs × 80 kWh) | kWh | BTV, section 4 (B5a, B3b; B10 p. 2; B1, B3c, B11 p. 21); ID, section 2 | HESS: our estimate (BTV 4.1); 12 E: read in source; 18 E: read in source (640), pack count our estimate |
| Usable energy | 216 (0.65 E_nom) | 312 (65 %, "Reliable Range") | 416 (0.65 E_nom) | kWh | BTV, B9 Sect. 1.1 and B11 p. 11 (12 E); ID, section 2 | 12 E: read in source; HESS and 18 E: our estimate (same 65 % rule) |
| Position of the usable window in the SOC of the installed energy | about 17.5-82.5 % | about 17.5-82.5 % ("Reliable Range", 65 %) | about 17.5-82.5 % | % | BTV, B11 p. 11 (graphic "Vergleich Nutzungsstrategie": the 65 % window sits in the middle of the cell symbol) | our estimate: the text gives only the width, 65 %; the middle position is our reading of the graphic. HESS and 18 E: the same rule assumed |
| SOC at the end of a depot charge; lowest SOC (flag) | 82.5; 17.5 | 82.5; 17.5 | 82.5; 17.5 | % | as above | our estimate: the ends of the usable window |
| Charging power accepted by the bus (CCS plug) | 150 at most, 200 A DC | up to 150 | up to 150 | kW | BTV, B2 p. 6 (HESS range brochure); B11 p. 21 (MAN) | read in source |
| Charge time from empty, maker | n/a | < 3 | < 4 | h | BTV, B11 p. 21 | read in source; consistent with 312 kWh / 150 kW = 2.1 h and 416 kWh / 150 kW = 2.8 h (our computation) |
| Battery voltage during a charge at the maximum power | about 750 (150 kW at 200 A) | 500-785 (MAN pack of 2023) | 500-785 | V | BTV, B2 p. 6 (our computation 150 kW / 200 A); TB, T3b p. 7 | HESS: our estimate; MAN: read in source for the later pack generation |
| Continuous current limit of one MAN pack | - | 165 A charge, 200 A discharge per pack (2023 pack of 89 kWh); with 6 packs in parallel, 990 A and 1,200 A | same with 8 packs: 1,320 A and 1,600 A | A | TB, T3b p. 7; packs in parallel: TB, section 3.1 (inference from the pack voltage) | pack values: read in source; per bus: our computation; not limiting at 150 kW (about 200-300 A) |
| Self-discharge | neglected | neglected | neglected | - | P1, Sect. 1.1 ("Self-discharge and aging are initially neglected") | read in source (the practice of P1); our choice to follow it |
| Terminus charging on the eight lines | none | none | none | - | BTV, B1 and B3a-B3e: the VBZ battery buses charge in the garage Hardau; no terminus charger is named | our reading of the sources (no source states the absence for each line); line 83 is a trolleybus line today (`zurich_depot_and_lines.md`, section 7.3) |

### 2.1 Depot and charging

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Position of the garage Hardau, LV95 (EPSG:2056) | E 2,680,685; N 1,248,457 | same | same | m | P10: centre point of the OpenStreetMap area "Busgarage Hardau" (way 1470191222), WGS84 47.3820029 N, 8.5071188 E, transformed by swisstopo REFRAME | read in source (services); the point is the middle of the site, not the entrance; the site lies between Herdernstrasse, Bullingerstrasse and Bienenstrasse (city page, P10) |
| Charging points at the garage | 105 points of 100 or 150 kW (first step: 30 of 100 kW, 15 of 150 kW); chargers by Siemens AG | same | same | - | `zurich_depot_and_lines.md`, section 7.1 (VBZ page *Depots und Garagen*); BTV, B3e; B1 | read in source (our dossiers) |
| Charger power used per bus | 100 | 100 or 150 | 100 or 150 | kW | BTV, B1 | read in source |
| Charging efficiency, from the charger's supply to the energy used by the bus | 0.86 (range 0.76-0.95) | same | same | - | 0.86: P9, printed p. 44 (losses of 13.6 % at a 150 kW depot charger, Buenos Aires, one year); 0.76: "Grid-to-Wheel (Charging) Efficiency" of a Caetano e.City Gold 10.7 m on the UK Bus Cycle (BTV, B16; certificate page read again on 14 Dec 2026); 0.95: assumption of P7, Sect. 4 | central value: read in source (carried by NREL from the pilot); what each source includes (charger, cable, battery charging losses) is not stated, so we read all three as "grid or charger supply to the energy that the bus then uses" (our reading) |

## 3. Step 7a: battery

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Chemistry | LFP | NMC | NMC | - | ID, section 2; TB; BTV, B11 p. 21 | HESS: our assumption (ID); MAN: read in source |
| Packs n; energy per pack | 4 (our estimate); 83 kWh | 6; 80 kWh | 8; 80 kWh | -; kWh | ID, section 2; BTV, B10 p. 2 (6 × 80 kWh); B11 pp. 12, 21 | 12 E: read in source; 18 E and HESS: our estimate (ID) |
| Pack mass | n/a | about 550 kg per pack; six packs "rund 3,3 Tonnen" (about 3.3 t) | about 550 kg per pack (8 packs about 4.4 t) | kg | BT, V6 (pack 36.26615-6007, 550 kg); BTV, B13 | read in source (12 E); 18 E: our computation |
| Fade law of the instance, calendar c_cal at 25 °C, 50 % SOC | 1.0e-5 | 2.3e-5 | 2.3e-5 | per day | ID, section 3; TB, section 4 (BLAST-Lite cells T1a-T1e) | read in source (our dossiers; the rates are our estimates there) |
| Fade law of the instance, cycle k_EFC(DOD) at 25 °C | 4.0e-5 at any DOD | 2.5e-5 (DOD 0.4), 3.6e-5 (0.6), 5.1e-5 (0.8), linear in between, constant outside | as 12 E | per EFC | ID, section 3; TB, section 4 | as above |
| Calendar temperature factor f_cal(T) | 0.37 / 0.72 / 1 / 1.37 / 1.85 at 10 / 20 / 25 / 30 / 35 °C | 0.375 / 0.72 / 1 / 1.41 / 2.03 | as 12 E | - | ID, section 8.1; TB, section 2 | as above |
| BLAST-Lite cell model for step 7a | `lfp_gr_250AhPrismatic_2019` (large prismatic LFP, > 250 Ah) | the NMC models of TB, T1b-T1e (for example `nmc_gr_75Ah_A_2019`); the instance rates are their median | as 12 E | - | TB, entry T1; ST, T4 (BLAST-Lite caveat: a pack lasts 20-30 % less than a cell, a rule of thumb) | read in source (our dossiers); the choice of one NMC model is open (our recommendation: run the four and keep the median, as the instance does) |
| Pack voltage, nominal | about 700 | "800 V system"; MAN pack of 2023: 500-785 V; nominal about 680 | as 12 E | V | P1, Sect. 1.1; TB, T3b p. 7; HESS: 150 kW at 200 A in the HESS brochure (BTV, B2 p. 6) | 12 E, 18 E: window read in source, nominal our estimate (186 NMC cells in series: 785 V / 4.2 V and 500 V / 2.7 V both give about 186; 186 × 3.65 V = 680 V). HESS: our estimate (about 750 V at full charging power; 220 LFP cells × 3.2 V = 704 V) |
| Cells in series (per pack, packs in parallel) | about 220 (LFP) | about 186 (NMC) | about 186 | - | as above | our estimate |
| Pack capacity, nominal | about 470 | about 710 (6 packs of about 118) | about 940 (8 packs) | Ah | E_nom over the nominal voltage | our computation |
| Internal resistance of the battery (whole bus) | about 0.04 (0.03-0.055) | about 0.025 (0.015-0.03) | about 0.02 (0.012-0.025) | Ω | none: P1 uses a resistance table over SOC and temperature, without values (Sect. 1.1) | our estimate, no source: cells of 0.5-1 mΩ (an order of magnitude we assume for large cells at 25 °C), 186 (NMC) or 220 (LFP) in series, packs in parallel; at 150 kW and about 220 A this gives about 1 % loss. Gap (section 7) |
| Battery temperature in service; in the garage | about 25 °C; not below 10 °C | about 25 °C (water-cooled packs, battery cooler on the roof); not below 10 °C | as 12 E | °C | ID, section 8.1 (from `scoping.tex`: the eCitaro keeps its cells at 25 °C); BTV, B10 p. 2, B11 p. 12 (MAN water cooling) | our estimate (ID): no source gives the cell temperature of the MAN or HESS packs |

## 4. Step 7b: tires

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Tire size | 275/70R22.5 (approved also 305/70R22.5) | 275/70R22.5 | 275/70R22.5 | - | BTV, B7 fields 69-70; B10 p. 2 | 12 E, 18 E: read in source; HESS: our estimate (BTV 4.1) |
| Axle loads, approved maximum | front 8,200; rear 13,000 | front 6,300-8,000; rear 11,500-13,000 | A1 7,245-8,000; A2 11,500-13,000; A3 12,500-13,000 | kg | BTV, B7 field 54 and remark 54 | read in source |
| Tires per axle | steer 2 (single); drive 4 (twin) | steer 2; drive 4 (twin) | A1 2; A2 4; A3 4 (twin on both driven axles) | - | a 12 m battery bus with twin tyres on the rear (driven) axle and one tyre per corner at the front: P5, Table 2 and Sect. 4.2; the reference fleet of the wear rates has twin rear tyres: CT (S1, Sect. 2) | our estimate for the three types: no source read states twin tyres on the MAN or HESS axles (BTV, section 3.4; BT, V4) |
| Static axle-load split, empty bus | front 0.39; rear 0.61 | front 0.39; rear 0.61 | A1 0.30; A2 0.35; A3 0.35 | share of m_net | two-axle: a 12 m battery bus, 5,630 kg front and 8,761 kg rear of 14,391 kg (P5, Table 2; our arithmetic); 18 E: ID, section 5 | two-axle: read in source for another 12 m battery bus, its use here is our estimate. 18 E: our estimate (ID). The instance uses 1/3 and 2/3 for the two-axle buses (ID, section 5); P5 points to a heavier steer axle, which changes q_b,a |
| Split of the passenger load | front 0.32; rear 0.68 | front 0.32; rear 0.68 | A1 0.15; A2 0.45; A3 0.40 | share of the load | two-axle: P5, Table 2 (laden minus unladen: 1,256 kg front, 2,704 kg rear; our arithmetic); 18 E: our estimate (the standing areas lie mostly between A1 and A3, around the joint) | two-axle: read in source for another bus; 18 E: our estimate, no source |
| Split of the traction and recuperation force between driven axles | all on the rear axle | all on the rear axle | A2 0.40; A3 0.60 | share | BTV, B7 remark 28 (30-minute power 107 kW on A2 and 160 kW on A3; peak 160 + 240 kW) | our estimate: in proportion to the motor power; MAN states only an "electronic synchronisation" of the two axles (BTV, B11 p. 21) |
| Split of the friction-brake force (beyond recuperation) | in proportion to the axle loads | same | same | - | - | our estimate, no source |
| Tire pressure | n/a | 8.8 front and rear (test bus 2021) | n/a | bar | BTV, B10 pp. 2, 4 | read in source (12 E); others not found |
| Load capacity of the 275/70R22.5 urban tyre (check) | single LI 152: 7,795 kg at 8.5 bar; twin LI 148: 13,185 kg at 8.0 bar | same | same | kg per axle | TT, T5 p. 17 | read in source (our dossier) |
| Wear-rate scaling of the instance | r: steer 0.15, drive 0.16 mm per 1,000 km (new); f_BEB 1.35 | same | drive axles: retreads, 0.19 mm per 1,000 km | mm per 1,000 km | ID, section 5; TT; CT, F1 | read in source (our dossiers) |
| Wheel radius for the force at the contact patch | 0.465-0.476 | 0.460-0.479 | 0.460-0.479 | m | BTV, B7 fields 69-70 | read in source |

## 5. Step 7c: inverter

| Parameter | HESS | 12 E | 18 E | Unit | Source and location | Basis |
|---|---|---|---|---|---|---|
| Inverter type | SiC MOSFET | Si IGBT | Si IGBT | - | ID, section 2; `zurich_depot_and_lines.md`, section 9 | our assumption (no source names the inverter of the three types; BTV, section 5) |
| Traction inverters per bus | 1 | 1 | 2 (one per motor) | - | BTV, section 4.4 rows "Inverter semiconductor; number" | our estimate (BTV): one inverter per traction motor; the roof "Wechselrichter" of the MAN drawing is probably the auxiliary inverter (BTV, B11 p. 12) |
| Reference Si inverter | - | Semikron SKAI 2 HV, 1200 V class, type SKAI 45 A2 GD12-W12CI | same, one per motor | - | P2, p. 1 | read in source (data sheet); the pairing with the MAN buses is our assumption, as in CI (S2, S8) |
| DC supply voltage of the reference inverter | - | typ. 750, max. 800 | typ. 750, max. 800 | V | P2, p. 1, row V_CC; DC-link trip level 800 V (p. 2, row V_DCtrip) | read in source |
| DC-link voltage of the bus (battery voltage) | about 700 nominal (see step 7a) | "800 V system"; MAN pack of 2023: 500-785 | as 12 E | V | P1, Sect. 1.1 (VBZ 12 E); TB, T3b p. 7 (MAN 89 kWh pack, a later generation than the VBZ packs); HESS: BTV, B2 p. 6 | MAN: read in source; that the VBZ packs of 80 kWh have the same window is our estimate. HESS: our estimate (no source gives the HESS battery or drive voltage) |
| Motor data for the phase current: rated power; torque; rated speed | 230 kW peak, 176 kW for 30 min; 3,000 Nm; 1,000/min | 160 kW continuous, 240-245 kW peak; 2,100 Nm (bus_types.md V6: 2,100 / 3,500 Nm); 1,200/min | per motor: A2 160 kW peak (107 kW for 30 min), A3 240 kW peak (160 kW for 30 min); 3,500 Nm per bus; 1,200/min | kW; Nm; 1/min | BTV, B7 fields 25-29 and remark 28; B10 p. 2; B12; BT, V6 | read in source |
| Motor power factor and modulation at high load | cos φ 0.85; M 0.87 | same | same | - | P2, p. 1 (rated conditions of the reference inverter) | our estimate: the inverter's rated point used as the motor's operating point; no motor data sheet of the three types was found (section 7). Section 5.2 (c): a fixed M = 0.87 overstates the current above the base speed by about 25 % |
| Rated output current of the reference inverter | - | 300 rms, at f_sw = 4 kHz, V_CC = 750 V, V_out = 400 V, f_out = 50 Hz, cos φ = 0.85, M = 0.87, coolant 65 °C, 10 l/min of 50 % glycol / 50 % water, air 65 °C | as 12 E | A | P2, p. 1, row I_nom | read in source |
| Line-to-line output voltage over DC voltage | - | V_out = 0.612 M V_DC (sinusoidal modulation); M = 0.87 at rated | as 12 E | - | P2, p. 1 (V_out = 400 V at V_CC = 750 V, M = 0.87) | our estimate: the formula V_LL,rms = (√3 / (2√2)) M V_DC gives 399 V at the data-sheet point, so it matches P2 |
| Switching frequency | 8 | rated 4; range 1-20 | as 12 E | kHz | 12 E, 18 E: P2, p. 1, row f_sw. HESS: a SiC inverter prototype for an electric bus, 620 V, 120 kW rated, 8 kHz (TI, T3: Yu et al. 2021, Table 1, p. 51562) | read in source; for the HESS, the transfer from a prototype is our estimate. The software of the Si bus inverter lowers f_sw before a critical junction temperature (CI, S9), not modelled |
| DC-link capacitance | - | 0.9 (min.), 1.25 (typ.) | as 12 E | mF | P2, p. 1, row C_DC | read in source |
| Power loss to coolant at rated conditions | - | 2.4 | 2.4 per inverter | kW | P2, p. 1, row P | read in source; a check of the loss model: 2.4 kW at √3 × 400 V × 300 A × 0.85 = 177 kW output, so 98.6 % efficiency (our computation) |
| Coolant of the reference inverter | - | 50 % glycol / 50 % water, 10 l/min; rated 65 °C at the inlet; operating range −40 to 75 °C, derating above 65 °C | as 12 E | - | P2, p. 1, rows I_nom, dp, T_coolant | read in source |
| Coolant temperature in the bus | 60 + (T_w − T_ann) | 60 + (T_w − T_ann) | 60 + (T_w − T_ann) | °C | rated coolant of the data sheets: 65 °C (P2, p. 1), 60 °C (P4, p. 5); lowest junction temperature 60 °C in `scoping.tex` and CI (S3: a heatsink at 60 °C in a car study); seasonal shift: ID, section 8.1 (T_w the weekly air temperature, T_ann its annual mean) | our estimate (ID): the coolant follows the air temperature one to one around 60 °C; no source links the coolant of a bus inverter to the air temperature |
| IGBT module (one per inverter) | - | Semikron SKiM459GD12E4 (SKiM 93, six-pack "GD", 1200 V, I_Cnom 450 A, IGBT 4 trench chips, sintered, no baseplate) | as 12 E | - | P3, pp. 1-3 | read in source (data sheet); the module inside SKAI 2 HV is not stated in P2; our estimate: the SKiM 93 family has sintered chips, which is the parameter set of CI-S5 Table 3, and 450 A fits an inverter of 300-350 A rms |
| IGBT conduction: V_CE0; r_CE (chip level, typ., T_j = 25 / 150 °C) | - | 0.80 / 0.70 V; 2.3 / 3.4 mΩ (max. 0.90 / 0.80 V; 2.7 / 3.7 mΩ); V_CE(sat) at 450 A: 1.85 / 2.25 V | as 12 E | V; mΩ | P3, p. 2, rows V_CE0, r_CE, V_CE(sat) | read in source |
| IGBT switching energies E_on; E_off | - | 22; 57, at V_CC = 600 V, I_C = 450 A, T_j = 150 °C, R_G = 1.3 Ω, V_GE = ±15 V | as 12 E | mJ | P3, p. 2, rows E_on, E_off | read in source; scale to the bus voltage and current (our estimate: linear in current and in voltage, the usual first approximation) |
| Diode conduction: V_F0; r_F (chip level, typ., 25 / 150 °C) | - | 1.30 / 0.90 V; 1.87 / 2.6 mΩ; V_F at 450 A: 2.14 / 2.07 V | as 12 E | V; mΩ | P3, p. 3, rows V_F0, r_F, V_F | read in source |
| Diode recovery energy E_rr | - | 40, at 600 V, 450 A, 150 °C | as 12 E | mJ | P3, p. 3, row E_rr | read in source |
| Thermal resistance junction to sink R_th(j-s) | - | per IGBT 0.092 (paste 0.8 W/(m K)) or 0.059 (paste 2.5 W/(m K)); per diode 0.155 or 0.115 | as 12 E | K/W | P3, pp. 2-3, rows R_th(j-s) | read in source |
| Thermal impedance junction to sink Z_th(j-s) (Foster network) | - | curve only (single pulse), reaching R_th(j-s) after about 1 s; no R_i, τ_i given | as 12 E | K/W | P3, p. 4, Fig. 9 | read in source (figure inspected); a Foster fit to the curve is our task (gap) |
| Thermal resistance sink to coolant (cooler of the inverter) | - (included in R_thJF of P4, a pin-fin module cooled directly) | calibrate: R_th(s-f) such that the rated point of P2 (300 A rms, V_CC 750 V, f_sw 4 kHz, coolant 65 °C) gives T_j,max = 150 °C, the upper end of the recommended operation of P3 (p. 1) | as 12 E | K/W | P2, p. 1; P3, p. 1 | our estimate (calibration rule): neither data sheet gives the cooler of the SKAI 2 HV; a single time constant of a few seconds for the cooler is also our assumption |
| Power-cycling life model | sintered set with k_thickness = 0.33 (SiC) | sintered set: A0 = 2.05e11, A1 = 60, T0 = 38 K, λ = 17 K, α = −4.3, E_a = 2.54e-20 J, C = 1.44, γ = −1.21, k_thickness = 1; curves at 15 % failure probability | as 12 E | - | CI, S5 (Wintrich 2024) Table 3 and Sec. 2.5; TI, section 3 | read in source (our dossiers) |
| Threshold τ of the Miner sum (instance) | 0.395 (Weibull k = 3) | 0.573 (k = 5) | 0.573 | - | ID, section 4; TI, section 3 | our estimate (our dossiers) |
| SiC module (reference for the HESS) | Infineon FS03MR12A6MA1B (HybridPACK Drive, six-pack, CoolSiC automotive MOSFET, 1200 V, I_D nom 400 A at T_F = 60 °C; pin-fin baseplate cooled directly by the fluid) | - | - | - | P4, pp. 1, 3 | read in source (data sheet); the choice is our estimate: of the SiC traction modules looked at here, the one whose maker publishes a Foster network; no source names the inverter of the HESS |
| SiC MOSFET conduction: R_DS(on) at 400 A, V_GS = 15 V (typ., T_vj = 25 / 125 / 150 °C) | 2.75 / 4.00 / 4.55 (max. 3.70 at 25 °C) | - | - | mΩ | P4, p. 4, Table 4 | read in source |
| SiC MOSFET switching energies E_on; E_off (typ., 400 A, 600 V, R_G = 5.1 Ω, T_vj = 25 / 125 / 150 °C) | E_on 19.48 / 19.85 / 20.16; E_off 17.61 / 17.95 / 18.21 | - | - | mJ | P4, pp. 4-5, Table 4; E = f(I_D) at 600 V: p. 9 | read in source |
| Body diode: V_SD at 400 A, V_GS = −5 V (typ., 25 / 125 / 150 °C); E_rec at 400 A, 600 V | 4.42 / 4.22 / 4.16 V; E_rec 1.4 / 4.1 / 4.7 mJ | - | - | V; mJ | P4, pp. 5-6, Table 6 | read in source; in operation the MOSFET channel also conducts in reverse after the dead time (synchronous rectification), so the body diode carries current only during the dead time (our estimate) |
| Thermal resistance junction to cooling fluid R_thJF, per MOSFET | 0.100 typ.; 0.108 max., at 10 dm³/min of 50 % water / 50 % ethylene glycol, T_F = 60 °C | - | - | K/W | P4, p. 5, Table 4 | read in source |
| Thermal impedance junction to fluid, Foster network, per MOSFET | r_i = 0.0101, 0.0372, 0.036, 0.017 K/W; τ_i = 0.0053, 0.04, 0.2723, 1.1569 s | - | - | K/W; s | P4, p. 9, diagram "transient thermal impedance, MOSFET" (table in the diagram) | read in source |
| Temperature of the SiC module under switching | −40 to 150 | - | - | °C | P4, p. 5, row T_vj op | read in source |

### 5.1 Cooling of the inverter (sources found 14 Dec 2026)

Status of this subsection: done (14 Dec 2026). Six new sources (P11-P16); (a), (b) and (c) have maker values for the
SKiM 93 family; (d) has one comparable source (a locomotive). Proposed values at the end of the subsection.

"Per module" values of a heat sink carry the sum of the losses of all six switches of one kind; "per switch" values
carry the loss of one switch (P13, p. 4). R_sf is the per-chip cooler resistance of the simulator (section 8).

| Parameter | Value | Unit | Source and location | Conditions | Applies to | Basis |
|---|---|---|---|---|---|---|
| (a) R_th(s-a) of the Semikron liquid heat sink NHC 152 with a SKiM 93, per module | IGBT 0.0118; diode 0.0150 | K/W | P13, p. 3, table at the top ("Data sheet values measured with SKiM 93 + NHC") | 10 l/min, 50 % glycol, fluid 25 °C; inlet and outlet on the same side | our module family (SKiM 93) on the maker's own heat sink for SKiM 63/93; the cooler inside the SKAI 2 HV is not this one (P2 does not name it) | read in source (data sheet) |
| (a) The same, per switch | IGBT 0.0708; diode 0.0900 | K/W | P13, p. 4, last lines: "R_th(s-a) per switch IGBT = R_th(s-a) IGBT x 6" | as above | as above | read in source; the per-switch value is the one that fits the per-chip R_sf of the simulator |
| (a) R_th(s-a) against flow, at 25 °C | IGBT about 0.0185 / 0.0118 / 0.0102 / 0.0095 / 0.0081 at 5 / 10 / 15 / 20 / 30 l/min; diode about 0.021 / 0.015 / 0.013 / 0.012 / 0.0104 | K/W | P13, p. 4, diagram "R_th(s-a) @ 25 °C" | 50 % glycol | as above | read in source (values read from the curve, ±0.0005 K/W) |
| (a) R_th(s-a) against fluid temperature, at 10 l/min | IGBT about 0.0123 / 0.0118 / 0.0101 at 10 / 25 / 75 °C; diode about 0.0156 / 0.0150 / 0.0130 | K/W | P13, p. 4, diagram "R_th(s-a) = f(T_Fluid) @ 10 l/min" | 50 % glycol | as above | read in source (values read from the curve) |
| (a) The same at the rated coolant of P2 (65 °C, 10 l/min, 50 % glycol) | per module IGBT 0.0104, diode 0.0134; per switch IGBT 0.063, diode 0.080 | K/W | P13, p. 4 (linear between the points at 25 and 75 °C) | as P2, p. 1 | as above | our computation |
| (b) Z_th(s-a) of the NHC 152 with a SKiM 93, Foster pairs per module | IGBT: 0.0073 K/W with 6.42 s; 0.0042 K/W with 25.52 s; 0.0003 K/W with 149.3 s. Diode: 0.0093, 0.0053, 0.0004 K/W with the same τ | K/W; s | P13, p. 3, table "Z_th(s-a)" and diagram "Z_th(s-a) @ 25 °C, 10 l/min, 50 % water / glycol" | 10 l/min, 50 % glycol, 25 °C | as above | read in source (data sheet); the R_i add up to the R_th(s-a) of the same page |
| (b) The same per switch (×6, the rule of P13 p. 4 applied to each R_i) | IGBT: 0.0438 / 0.0252 / 0.0018 K/W with 6.42 / 25.52 / 149.3 s (sum 0.0708). Diode: 0.0558 / 0.0318 / 0.0024 K/W, same τ (sum 0.0900) | K/W; s | P13, pp. 3-4 | as above | as above | our computation; that the factor 6 applies to each pair is our reading (P13 states it for R_th(s-a) only) |
| (b) The same per switch at 65 °C, with the scaling rule of P11 | IGBT: 0.039 / 0.022 / 0.0016 K/W with 5.3 / 21.1 / 123 s (sum 0.063) | K/W; s | P13, pp. 3-4; P11, pp. 8-9 (τ_i ∝ (T_a,ref/T_a)^0.2, pairs adapted from the shortest τ upwards) | 10 l/min, 50 % glycol, 65 °C | as above | our computation; P11's rule was fitted on another Semikron cooler, so the shortening of τ by 17 % is an estimate |
| (a, b) Check of the rated point of P2 with the NHC 152 instead of the calibration | T_j,IGBT ≈ 65 + (0.092 + 0.063) × 317.8 W = 114 °C; with the full heating of the IGBT's sink area by the six diodes (+0.0134 × 6 × 107.3 W = 8.6 K), 123 °C. An R_sf per IGBT of 0.063-0.090 K/W, against 0.1755 K/W of the calibration | °C; K/W | P3, p. 2 (R_th(j-s), paste 0.8 W/(m K)); P13; the losses of section 8 | rated point of P2 | our module on a comparable cooler | our computation: the calibration to T_j = 150 °C implies a cooler 2 to 2.8 times worse than the maker's own heat sink for SKiM 93; P2 does not say at which T_j its rated current is given |
| (a, b) Z_th(s-a) of a Semikron liquid cooler, Foster pairs | R_th(s-a) = 0.0087; pairs 0.0065 K/W with 5.27 s and 0.0022 K/W with 17.9 s | K/W; s | P11, p. 9, Tables 4-5 (data sheet values of SKiiP1814GB17E4-3DUW, Rev. 0, 31 Oct 2013) | 15 l/min, 50 % glycol, fluid 40 °C at the inlet; heat sink "NHC" | comparable: a SKiiP system with its own liquid cooler, much larger than our module (3 half bridges of 8 parallel chips per switch, P11 p. 3); P11 does not say whether 0.0087 K/W is per switch or per system | read in source |
| (a, b) The same cooler, recomputed by P11's formulas | 0.0122 K/W; pairs 0.0091 K/W with 8.6 s and 0.0031 K/W with 32 s | K/W; s | P11, pp. 9-10, Sects. 5.1-5.2, Table 6 | 5 l/min, 30 % glycol, 40 → 70 °C | as above | read in source |
| (a, b) Scaling of R_th(s-a) and τ_i with the cooling conditions | R_th(s-a) ∝ (V_ref/V)^Exp(V) · 0.92^((G_ref − G)/10 %) · (T_a,ref/T_a)^Exp(T), Exp(V) = 0.51 + 0.0085 (1 − G/G_ref) − 0.0067 (1 − T_a,ref/T_a), Exp(T) = 0.092 + 0.0085 (1 − G/G_ref); τ_i ∝ (V_ref/V)^0.7 · 0.92^((G_ref − G)/10 %) · (T_a,ref/T_a)^0.2, applied only to the pairs that change (rule on p. 8) | - | P11, pp. 7-9, Sects. 4.1-4.2 (formulas checked on the example of p. 9: 0.0122 K/W, 8.6 s, 32 s); older rule R_th ∝ (V_1/V_2)^K, K = 0.3-0.5, from the Semikron application manual (P11, p. 6) | valid for 2-30 l/min, 10-90 % glycol, 10-90 °C (P11, Table 3); fitted on one SKiiP cooler; P11 asks for validation on hardware (p. 10) | general (Semikron liquid coolers) | read in source |
| (a, b) The same cooler at our coolant point | R_th(s-a) ≈ 0.0102; pairs ≈ 0.0076 K/W with 6.4 s and 0.0026 K/W with 21.6 s | K/W; s | P11 formulas applied to P11 Tables 4-5 | 10 l/min, 50 % glycol, 65 °C (the rated point of P2) | comparable (the SKiiP cooler, not ours) | our computation: Exp(V) = 0.507, (15/10)^0.507 · (40/65)^0.092 = 1.175; τ factor (15/10)^0.7 · (40/65)^0.2 = 1.205 |
| Structure: one common sink node for all switches of a module without baseplate | R_th(j-s) per IGBT or diode switch, in series with one R_th(s-a) shared by all switches of the module, which carries the sum of their losses | - | P12, Sect. 3 ("The thermal coupling inside the module is low and is modeled inside the heatsink") and Fig. 11, pp. 10-11; P11, p. 2 (R_th(j-s) and Z_th(j-s) typical per switch for modules without baseplate; R_th(s-a) and Z_th(s-a) of the heat sink for one flow rate in the data sheets of complete systems) | - | general (Semikron modules without baseplate, so SKiM 93) | read in source. Consequence (our computation): a per-chip R_sf of the simulator equals R_th(s-a) × P_total / P_chip; the calibrated 0.1755 K/W per IGBT means a sink rise of 55.8 K at the rated point, so R_th(s-a) = 55.8 K / 2.55 kW = 0.022 K/W for the whole module |
| (a) SKAI 2 HV data sheet: no thermal impedance of the inverter's cooler | Fig. 8 is captioned "Transient thermal impedance Zth(s-a)" but shows a peak current I_PEAK against V_CC (trip levels I_TRIPSC, V_DCtrip); no R_th or Z_th of the cooler is given anywhere in the data sheet | - | P2, p. 8, Fig. 8; pp. 1-2 (tables) | - | our reference inverter | read in source (pp. 7-8 rendered and read, 14 Dec 2026) |
| (a) SKAI 2 HV: output current against coolant temperature | I/I_nom ≈ 1.14 / 1.10 / 1.05 / 1.00 / 0.98 / 0.90 / 0.83 at 45 / 50 / 55 / 60 / 65 / 70 / 75 °C | - | P2, p. 7, Fig. 2 (operating point of Fig. 6: 10 l/min, 4 kHz, 750 V, cos φ 0.85, M 0.87) | as stated | our reference inverter | read in source (curve read, ±0.01) |
| (a) SKAI 2 HV: output current against output frequency | 4 kHz: 0.71 at 0.1-0.2 Hz, 0.755 at 1 Hz, 0.82 at 2 Hz, 0.92 at 5 Hz, 0.97 at 10 Hz, 1.0 from 15 Hz. 8 kHz: 0.51 at 0.1 Hz, 0.54 at 1 Hz, 0.71 at 10 Hz, 0.875 at 100 Hz | - | P2, p. 8, Fig. 11 | as Fig. 6 of P2 | our reference inverter | read in source (curve read, ±0.01) |
| (a) SKAI 2 HV: other curves that bear on the cooler | Fig. 4: at 4 kHz the current stays at 1.0 from 6 to 20 l/min (at 8 kHz it rises from 0.79 to 0.93); Fig. 5 (S2 duty, 10 % overload): 1.33 I_nom up to about 1 s (the overcurrent trip, 567 A / 424 A = 1.34), 1.22 I_nom from 100 to 5,000 s | - | P2, p. 7, Figs. 4-5 | as Fig. 6 of P2 | our reference inverter | read in source; our reading: at 4 kHz these two curves do not look limited by the junction temperature alone (target data, P2 p. 1) |
| (a) R_sf implied by P2, Fig. 2 | junction limit T_lim ≈ 144-164 °C and R_sf ≈ 0.17-0.22 K/W per IGBT | °C; K/W | P2, Fig. 2 (points 45-65 °C); loss model of section 8 (IGBT 193.3 x + 124.5 x² W at x = I/I_nom) | assumes that the derating is set by the IGBT junction at a fixed T_lim, with one R_th(j-f) | our reference inverter, per-chip model of the simulator | our computation (least squares on T_lim − T_c = R P(x)); the range comes from the choice of points; it supports the calibration of section 8 |
| (a) R_sf implied by P2, Fig. 11 | R_sf ≈ 0.13 K/W per IGBT (NHC shape, T_lim ≈ 136 °C) or 0.11 K/W (one pole of 20 s, T_lim ≈ 130 °C): the value at which 0.71 I_nom at 0.1 Hz and 1.0 I_nom at 50 Hz reach the same peak T_j | K/W; °C | P2, Fig. 11; P14 (module Foster); P13 (cooler shape); loss model of section 8 | M ≈ 0 at 0.1 Hz; duty 0.5; switching loss linear in current | as above | our computation (time-domain Foster simulation; for R_sf = 0.063, 0.1 Hz gives 9 K more than the rated point; for 0.1755, 7-10 K less). The 1 Hz point (0.755 I_nom) comes out 6-9 K cooler than the 0.1 Hz point in every model, so Fig. 11 is not matched exactly; scripts in the session scratchpad (not kept) |
| (a, b) Effect on one 15 s pulse of 317.8 W (IGBT, from rest) | ΔT_j = 59 K (calibration, 0.1755 K/W, 20 s); 72 K (0.1755 K/W with the NHC shape at 65 °C); 61 K (0.13 K/W with the NHC shape); 45 K (NHC per switch, 0.063 K/W) | K | P14 (module, saturated at 0.092 K/W after 15 s); the cooler rows above | - | - | our computation: the shape of the cooler matters as much as R_sf, because 62 % of the NHC's R_th(s-a) sits at 5-6 s |
| (c) Foster network junction to sink, SKiM 63 and 93 (rule of the maker) | R_1 = 0.11 R_th(j-s) with τ_1 = 1.0 s; R_2 = 0.77 R_th(j-s) with τ_2 = 0.13 s; R_3 = 0.12 R_th(j-s) with τ_3 = 0.002 s; the same for IGBT and CAL diode | K/W; s | P14, p. 19, Tab. 4-1 and Eq. (4-2) ("For SKiM modules, the coefficients [...] can be determined using the data sheet values as given in Tab. 4-1") | R_th(j-s) of the data sheet (P3: paste 0.8 or 2.5 W/(m K)); "derived" from the transient measurement of the module approval (P14, p. 19) | our module family (SKiM 63/93); the rule holds for every SKiM type | read in source (page rendered and read; the text layer of the table is jumbled) |
| (c) The same for the SKiM459GD12E4 | IGBT (R_th(j-s) 0.092): 0.0101 K/W with 1.0 s; 0.0708 K/W with 0.13 s; 0.0110 K/W with 0.002 s. Diode (0.155): 0.0171 / 0.1194 / 0.0186 K/W, same τ | K/W; s | P14, Tab. 4-1, with R_th(j-s) of P3, pp. 2-3 (paste 0.8 W/(m K)) | as above | our module | our computation |
| (c) Check against the fit by eye of section 8 | Z_th(j-s)/R_th(j-s) at 0.01 / 0.1 / 1 s: maker's rule 0.18 / 0.54 / 0.96; fit by eye (0.005, 0.05, 0.3 s with 15, 35, 50 %) 0.21 / 0.59 / 0.98 | - | P14, Tab. 4-1; section 8 | - | our module | our computation: the two curves agree within about 0.05 R_th(j-s); the maker's rule puts 77 % of R_th(j-s) at 0.13 s and 11 % at 1 s |
| (d) Coolant of a traction converter cooled by a radiator, against the air | "During high load operation, the coolant heats to about 10 to 20K over ambient temperature"; fluctuations from alternating loads of 5 to 20 K; the coolant follows the seasonal and daily cycle of the air | K | P15, description, section "State of the Art" and description of the invention (no column or line numbers on the page read) | electric locomotive, semiconductor modules with integrated cooler; coolant not regulated (the state of the art that the patent improves) | comparable (a rail converter, not a bus) | read in source (patent text, read in part) |
| (d) Coolant flow through the inverter of a 12 m battery bus | 10.2 / 11.0 / 12.1 l/min at pump speeds 3,000 / 3,200 / 3,500 rpm (the operating range); 6.7 at 2,100 rpm; 50 % glycol (BASF G48) | l/min | P16, p. 6, Table 5 (test values), and p. 3 | flow test at standstill, coolant 23-28 °C, air 20 °C | comparable (Anadolu Isuzu Citivolt, 12 m); it supports the 10 l/min of P2 and P13 | read in source |
| (d) Coolant temperature in service of a bus or truck inverter | not found | - | P16 states that thermal effects are ignored (p. 7); Broatch et al. 2023 model only the motor loop (radiator opened above 45 °C casing temperature, air 5 °C; seen through the fetch tool's extraction, not used) | - | - | gap (section 7) |
| (d) Consequence for the coolant law of section 5 (60 + (T_w − T_ann)) | with P15, a coolant at T_air + 10-20 K under high load and closer to T_air at part load; for Zurich (annual mean 10.70 °C, Zurich-Fluntern 2016-2025, `scripts/instance/README.md` and `weather.md`, section 3) about 21-31 °C under high load, against 60 °C now; P2 gives 65 °C only as the rated design point with air at 65 °C (p. 7, Fig. 6) | °C | P15; P2 | - | - | our estimate: the present law puts the coolant about 50 K above the mean air temperature; no source supports such an offset for a radiator loop |

Proposed values for the simulator (our proposal; the choice stays with the main session, section 8):

| Item | Proposal | Source | Range for a sensitivity run |
|---|---|---|---|
| Module, junction to sink (Foster) | the maker's rule: 0.11 / 0.77 / 0.12 × R_th(j-s) with τ 1.0 / 0.13 / 0.002 s (IGBT 0.0101 / 0.0708 / 0.0110 K/W; diode 0.0171 / 0.1194 / 0.0186 K/W) | P14, p. 19, Tab. 4-1; P3 | none needed: the fit by eye differs by at most about 0.05 R_th(j-s) |
| Cooler shape | three pairs carrying 62 / 36 / 2 % of R_sf with τ 5.3 / 21.1 / 123 s (65 °C); 6.42 / 25.52 / 149.3 s at 25 °C | P13, p. 3 (NHC 152 with SKiM 93); P11, pp. 8-9 (scaling to 65 °C) | the single pole of 20 s of section 8 |
| R_sf per IGBT | 0.13 K/W: it makes the rated point and the 0.1 Hz derating of the reference inverter reach one junction limit (about 136 °C) | P2, Figs. 6 and 11; our computation (Fig. 2 of P2 points higher, 0.17-0.22 K/W) | 0.063 K/W (the maker's heat sink for SKiM 93, P13; a lower bound, because the per-switch rule ignores the heating by the diodes) to 0.22 K/W (P2, Fig. 2); 0.1755 K/W (calibration) inside the range |
| Coolant temperature | T_air + ΔT, with ΔT about 10-20 K under high load and less at part load | P15 (a locomotive converter; no bus source found) | the present law, 60 + (T_w − T_ann) °C, as an upper case |

### 5.2 Inverter sizing of the three types (14 Dec 2026)

Status of this subsection: done (14 Dec 2026). (a) the drives, (b) the currents and inverter ratings, (c) the
simulator's assumptions, and the conclusion. Next, if wanted: the choice of a current law by the main session; the
motor data of item 7.1.

Question of the user: is the reference inverter (SKAI 45 A2 GD12-W12CI, 300 A rms; module SKiM459GD12E4, 450 A) too
small for the three types, given the simulated swings of about 97 K and peak phase currents of about 520 A per
inverter on line 83? New sources P17-P23 (section 6).

(a) The traction drive of each type

| Item | HESS | 12 E | 18 E | Source and location | Basis |
|---|---|---|---|---|---|
| Motor type | Siemens "1DB20* / 1CS2*" (approval); the Accelera (formerly Siemens) motor 1CS2016 has the same peak torque, 3,000 Nm | Scania/MAN MG4115-1 (approval), "MAN GE21F1" (TÜV report); a "Traton synchronous central motor" | two MG4115-1, "developed within the Traton group" | BTV, B7 field 25, B10 p. 2; P20, p. 2; P17; P21 | read in source. That the HESS motor is a 1CS2016 is our estimate: the approval names only the families |
| The same motor in another bus | - | Scania C 248E B4x2 bus chassis (Mexico): "motor eléctrico mg4115-1" (electric motor mg4115-1), permanent-magnet synchronous, 2,100 Nm, 248 kW, two-speed gearbox GE21S21 | as 12 E | P21 (one page) | read in source; so MG4115-1 is a Scania (TRATON) machine, as T8 says for the motor and gearbox of model year 2025 |
| Peak torque per motor (Nm) | 3,000 | 2,100 ("available from 900 RPM upward", as printed) | 3,500 per bus; our split 1,400 (A2) + 2,100 (A3), in proportion to the approved 160 + 240 kW | BTV, B7 field 29, B12; P17; our arithmetic | read in source (per bus); the split per motor is our estimate |
| Peak power per motor; 30-min power (kW) | 230 at 1,000/min; 176 | 240-245 at 1,200/min; 160 | A2 160, A3 240 (sum 400, approval); 107 + 160 for 30 min; the maker gives 320 maximum for the bus (2023) and "between 320 kW and a maximum of 480 kW" (2020) | BTV, B7 fields 25-28, remark 28; B11 p. 21; P17 (also read) | read in source; the 400 and 320 kW of the 18 E disagree (see (c)) |
| Gear ratio, motor to wheel | 5.00-10.00 (approval range) | 5.12 (approval, rear axle); for the 10 E, "the same" powertrain as the 12 E, the motor "integrates an output reduction of 1:1.595, which is added to 1:5.12 at the axle", so 8.17 in total | 5.12-6.19 (approval) | BTV, B7 fields 17-18; P17 | read in source; whether the 12 E and 18 E of VBZ have the 1:1.595 stage is not stated (the approval gives one ratio only) |
| DC voltage of the drive (V) | up to 700 V DC (motor rating of the 1CS2016) | "between 504 and 765 VCC, with a nominal value of 662 VCC" (10 E, 2023) | as 12 E (our estimate) | P20, p. 2; P17 | read in source |
| Traction inverter: maker and model | not stated; the likely inverter is the ELFA 3 of the same maker: the 1CS2016 data sheet lists "Motor: 270kg, Inverter : 15 kg", the weight of one ELFA 3 V3.2 | not stated. "Traction control is entrusted to an inverter positioned behind the motor itself" (10 E); the cut-away drawing marks a "Wechselrichter" (inverter) beside the motor | not stated; one per motor (BTV estimate) | P20, p. 2; P19, p. 2; P17; BTV, B11 p. 12 | negative claim, dated 14 Dec 2026: no source read names the inverter of any of the three types (MAN pages, T8, P17, Scania pages, searches in English and German); the ELFA 3 for the HESS is our estimate |
| Inverter in Scania's own e-machines | - | Scania's industrial e-machine of the same class (650 V DC, 2,000 Nm peak at 0-1,400 rpm, 295 kW peak at 1,400 rpm, 230 kW continuous) is sold with its inverter: "280 kg (including inverter)"; maker and rating of the inverter not given | as 12 E | P23 | read in source (web page, through the fetch tool's extraction); a lead, not the MAN inverter |

(b) The current the motors need, and inverter families of this size

For a permanent-magnet motor the phase current follows the torque: below the base speed (the speed of peak power at
peak torque) the current at peak torque is the largest current of the drive; above it the voltage is at its maximum
and the current follows the power. "rms" is the root-mean-square value of the phase current; the amplitude ("peak") is
√2 times it.

| Item | Value | Unit | Source and location | Basis |
|---|---|---|---|---|
| Torque per ampere at peak torque, Siemens ELFA permanent-magnet bus motors | 1DB2016: 2,500 Nm "@ 350A" (650 V DC; 160 kW at 1,500 rpm; rated 1,500 Nm at 210 A); 1DB2022: 3,800 Nm "@ 600A" (650 V DC; 200 kW; rated 2,000 Nm at 320 A; curve "@ 650 V DC, 2 x 300A", that is two inverters); 1DB2024: 4,500 Nm "@ 640A" (750 V DC; 320 kW; rated 2,900 Nm at 360 A). So 7.1, 6.3 and 7.0 Nm per A | Nm/A | P18, the three "PEM-Motor" pages (1DB2016 and 1DB2022 marked "PRELIMINARY") | read in source; the ratios are our computation; that the currents are rms is our reading (the inverter of the same sheet is rated in A at given kVA, so rms) |
| ELFA inverter of 2011 (the "IGBT MONO Inverter" of P18) | rated DC 650 V, operating 300-750 V; rated current 250 A, 200 kVA at 460 V AC; "Max. Current Inverter (10 s)" 350 A, 320 kVA at 500 V AC; switching frequency 2-6 kHz; 30 kg | - | P18, page "DC-DC / IGBT MONO Inverter" | read in source. So Siemens fed the 2,500 Nm motor with one inverter of 350 A for 10 s, and the 3,800 Nm motor with two |
| ELFA 3 V3.2 (Accelera, 2024) | DC input 300-850 V, rated 800 V; rated DC current 350 A; rated output 240 kVA at 460 V AC; rated output current 300 A; maximum output current 550 A; 15 kg; "Operation of double winding motor". The web page: "300A rated (30 min), 550A max (60 Sec)" | - | P19, pp. 1-2; web page (P19, also read) | read in source. The semiconductor is not stated |
| Peak current of the MAN motor (240 kW, 2,100 Nm) | 300-340 A rms (420-480 A peak). Low end: 2,100 Nm divided by 6.3-7.1 Nm/A (P18); high end: 240 kW at the base speed, motor efficiency 0.92, line voltage V_dc/√2 = 495 V at 700 V DC, cos φ 0.9: 240,000 / 0.92 / (√3 × 495 × 0.9) = 338 A rms | A | P18; BTV, B7 | our estimate: the MG4115-1 has no data sheet; V_dc/√2 is the linear limit of space-vector modulation (modulation index M = 1.155 in the convention of P2), a textbook value not checked in a source here; cos φ 0.9 has no source |
| The same for the A2 motor of the 18 E (160 kW, 1,400 Nm) | 200-225 A rms (280-320 A peak) | A | as above, scaled by 160 / 240 | our estimate |
| Current of the MAN motor at its 30-minute power (160 kW) | about 225 A rms | A | as above | our estimate |
| Peak current of the HESS motor (230 kW, 3,000 Nm) | 320-480 A rms (450-680 A peak): 3,000 Nm divided by 7.1-6.3 Nm/A gives 420-480 A; 230 kW at 1,000/min by the power formula gives 324 A | A | P18; P20; BTV, B7 | our estimate; the range is wide because the constants of the HESS motor are not known: the power formula assumes the full voltage where the peak torque ends (below 1,000/min, since 3,000 Nm at 1,000/min would be 314 kW), the torque ratios come from other Siemens motors |
| Reference Si inverter SKAI 45 A2 GD12-W12CI | 300 A rms continuous (rated point, coolant 65 °C); 1.22 × I_nom = 366 A rms from 100 to 5,000 s and 1.33 × I_nom = 400 A rms up to about 1 s (S2 overload curve); overcurrent trip 567 A peak | A | P2, p. 1 (I_nom), p. 2 (trip), p. 7, Fig. 5 (as read in section 5.1) | read in source |
| Its module SKiM459GD12E4 | I_Cnom 450 A (DC rating of the chip set); I_C 452 A at T_s = 70 °C; I_CRM = 3 × I_Cnom = 1,350 A | A | P3, p. 1 | read in source. I_Cnom is a DC rating, not an rms output current: the inverter's 300 A rms is 0.67 I_Cnom (our computation) |
| Reference SiC module of the HESS FS03MR12A6MA1B | I_D nom 400 A (DC, T_F = 60 °C); I_D pulse 800 A, "verified by design, tp limited by Tvjmax" | A | P4, p. 3, Table 3 | read in source |
| SKAI 2 HV family limits | "up to 350 A rms" continuous motor current, up to 800 V DC (CI, S2, 2019); the reinforced SKAI 2 HV for heavier buses: up to 30 % more output torque, peak output up to 250 kW (CI, S9, 2016); SKAI 2 HV+ "Up to 300kVA"; the SKAI HV family (with the SiC SKAI 3 HV Power Core): "Phase current up to 600ARMS", "Apparent power up to 500kVA", up to 950 V DC | - | CI, S2 and S9 (our dossier); P22, pp. 5, 13 | read in source |
| A larger SKiM 93 six-pack of 1200 V | not found: the 1200 V six-packs seen are SKiM459GD12E4 (450 A, P3) and SKiM459GD12F4V4 (450 A, search result only); the 600 A SKiM 93 types SKiM609GAR12E4 and SKiM609GAL12E4 are choppers (P3, "also read") | - | P3; searches of 14 Dec 2026 (the maker's product pages answered HTTP 403 or had an expired certificate) | negative claim, dated 14 Dec 2026, from search results and two data sheets; not a full catalogue check |

(c) Assumptions of the simulator that change the current or the swing

Test case (our construction; no data of the digital twin): a synthetic stop cycle of 20 s at a stop, acceleration by
the simulator's profile (1.1 m/s² up to 25 km/h, 0.7 m/s² at 40 km/h, 0.5 m/s² at 50 km/h) to 50 km/h, 20 s at
50 km/h, braking at 1.3 m/s², repeated eight times; 12 E with 40 passengers (17,620 kg), 18 E with 60 (26,680 kg);
a flat road and a 5 % uphill road. Losses by the formula of `simulator/damage.py`, Foster networks and parameters of
`simulator/sim.yaml` (section 8), 1 s steps. "Swing" is the largest minus the smallest IGBT junction temperature in
the last cycle. "Torque law": I_rms = max(T / k_T, P_el / (√3 V_max cos φ)), with T the motor torque from the wheel
force (gear efficiency 0.95), k_T = 6.21 Nm/A rms (2,100 Nm at 338 A), V_max = V_dc/√2 = 495 V, cos φ = 0.90, motor
efficiency 0.92, torque and shaft power capped at the motor's maxima, and M = 1.155 × min(1, speed / base speed) for
the loss split; two gear readings, 5.12 and 8.17 (table (a)). Script `invsize/swing_check.py` in the session
scratchpad (not kept).

| Assumption | Effect | Source and location | Basis |
|---|---|---|---|
| Phase current from the power at a fixed voltage: I = √2 P / (3 V_ph cos φ), V_ph = M V_dc / (2√2), with M = 0.87, V_dc = 700 V (373 V line to line), cos φ = 0.85, P = wheel power over 0.85, capped at the motor peak power | At the caps the law gives 727 A peak (12 E, 240 kW), 606 A per inverter (18 E, 400 kW, two inverters) and 697 A (HESS, 230 kW); for the MAN types 1.3-1.7 times the largest current of the motor (420-480 A peak, table (b)). Above the base speed the motor runs at its full voltage, not at M = 0.87; below it the current follows the torque, not the power. Largest IGBT swing, simulator law → torque law (range over the two gear readings): 12 E flat 69 → 44-56 K; 12 E uphill 120 → 55-63 K; 18 E flat 49 → 41-50 K; 18 E uphill 89 → 58-63 K. Peak current with the torque law: 405-478 A | `simulator/damage.py`, `phase_current`; `simulator/sim.yaml`; section 5 rows "Motor power factor and modulation" and "Line-to-line output voltage" | our computation. The main cause of the large swings |
| The same law, one factor at a time (5 % uphill) | M 0.87 → 1.155 alone: peak current −25 %, swing −28 to −30 % (12 E 120 → 85 K; 18 E 89 → 64 K). cos φ 0.85 → 0.90 alone: swing about −7 %. Wheel-to-inverter efficiency 0.85 → 0.874 alone: −4 %. The three together: 12 E 76 K, 18 E 58 K | as above | our computation (script `invsize/swing_factors.py`, not kept) |
| Fixed modulation index and power factor at low speed | At low speed the real M is small (it grows with the speed up to the base speed: about 38 km/h with ratio 5.12, 24 km/h with 8.17), so the conduction loss moves from the IGBT to the diode. The real current is set by the torque and is high from the first second of a start; the simulator's current starts from zero and grows with the speed. On the flat cycle the torque law gives the 12 E diode a larger swing (40 K against 34 K) and the IGBT a smaller one (56 K against 69 K) | P2, p. 1 (rated M); our computation | our computation: this assumption moves loss between the switches and in time; it does not inflate the swing |
| Low output frequency at low speed (current concentrated in one switch for half a period) | f_out = p n / 60, n = motor speed. With 4 pole pairs and ratio 5.12: 1.9 Hz at 1 km/h, 6.9 Hz at 3.6 km/h, 19 Hz at 10 km/h; with 8 pole pairs or ratio 8.17, 1.6 to 3.2 times higher. The reference inverter derates only below about 15 Hz (0.92 I_nom at 5 Hz, 0.97 at 10 Hz). At 1.1 m/s² the bus passes 8 km/h within 2 s of a start. So in our stop-and-go traces the effect lasts the first 1-2 s of each start, when the junction is still near its low; the cycle's maximum comes at the end of the acceleration or of the braking, at 20-50 km/h | P2, p. 8, Fig. 11 (section 5.1); the gear ratios of table (a) | our computation; the pole number of the MG4115-1 is not in any source read (4 to 8 pole pairs is our assumption). Not the cause of the large swings; the 1 s steps of the simulator cannot resolve it |
| Chip parameters at 150 °C | Conduction parameters made linear in T_j between 25 and 150 °C (V_CE0 0.80 → 0.70 V, r_CE 2.3 → 3.4 mΩ; diode likewise): the swing changes by −1.7 to +3.0 K on the four cases. The switching energies are given at 150 °C only, so their temperature effect was not checked | P3, pp. 2-3 | our computation; a small effect for conduction |
| Equal power split of the 18 E over its two inverters | The motors are rated 160 kW (A2) and 240 kW (A3); the equal split gives each inverter 200 kW at the 400 kW cap. With the simulator's law, the A3 inverter at 60 % of the power would carry 727 A peak and swing 117 K (uphill) or 64 K (flat). With the torque law it is limited by its motor (478 A peak; 58-63 K uphill) | BTV, B7 remark 28; table (a) | our computation: the equal split does not inflate the swing; it understates the larger inverter |
| Traction cap of the 18 E at 400 kW | The approval gives 160 + 240 = 400 kW; the maker's sheet of 2023 gives 320 kW maximum. With 320 kW the simulator's 18 E swing falls from 89 to 66 K (uphill; peak 485 A) and from 49 to 45 K (flat) | BTV, B7 remark 28; B11 p. 21 | our computation; a choice between two sources, not an error |
| Regenerative braking up to the motor peak power | On the flat the largest current of the 12 E (618 A) comes from braking at the 240 kW cap; the same current law applies. No source read says whether MAN limits electric braking below the motor peak | `simulator/sim.yaml`, `regen_max_kw` (section 8) | our computation |
| Cooler R_sf | Not part of this check; section 5.1 gives the range 0.063-0.22 K/W around the adopted 0.13 K/W (a 15 s pulse: 61 K at 0.13 K/W, 45 K at 0.063 K/W) | section 5.1 | our computation (section 5.1) |

Conclusion (our assessment, 14 Dec 2026):

- **12 E: compatible.** The motor needs about 225 A rms at its 30-minute power and 300-340 A rms (420-480 A peak) at
  its peak torque. The SKAI 45 A2 GD12-W12CI gives 300 A rms continuously, 366 A rms for 100 to 5,000 s and 400 A rms
  for about 1 s (P2). The margin at peak torque is small, about 8-20 %. A current above the module's I_Cnom of 450 A
  is not by itself a limit: I_Cnom is a DC chip rating, and the inverter's limit is the junction temperature (P3, P2).
- **18 E: compatible.** The A3 motor (240 kW, 2,100 Nm) is the 12 E case; the A2 motor (160 kW, 1,400 Nm) needs
  200-225 A rms at peak torque, well inside the rating.
- **HESS: compatible at the edge.** The 3,000 Nm motor needs 320-480 A rms at peak torque. The likely inverter of
  its maker, the ELFA 3, is rated 300 A for 30 min and 550 A for 60 s (P19); the SiC reference module carries 400 A DC
  and 800 A in pulses (P4). Peak torque needs the short-time rating, as in the real drive.
- **Real drives of this class use an inverter of the same size.** The 1CS2016 (230 kW continuous, 310 kW maximum,
  3,000 Nm) comes with one ELFA 3 of 300 A rated current (P19, P20); in 2011 Siemens fed its 2,500 Nm motor with
  "1 x 350A", and the ELFA inverter of the same sheet is rated 250 A, 350 A for 10 s (P18). The vehicles shown with
  SKAI 2 HV range from 80 to 300 kW (CI, S2), and its reinforced variant reaches 250 kW peak (CI, S9). The
  difference is the short-time margin: the ELFA 3 allows 1.83 × its rated current for 60 s, the SKAI 45 allows
  1.22 × for minutes.
- **So no bigger reference is needed.** If a margin is wanted, the next step is the maker's reinforced SKAI 2 HV
  (lower thermal resistance, up to 30 % more torque, CI-S9); no data sheet of it was readable (section 7.2), and no
  1200 V SKiM 93 six-pack above 450 A was found.
- **The modelling problem is the current law.** The simulator derives the current from the power at a fixed voltage
  (M = 0.87 at 700 V) and cos φ = 0.85. At the power caps this gives 1.3-1.7 times the largest current the motor can
  draw. On the synthetic cycle a torque-based law lowers the largest IGBT swing from 89-120 K to 55-63 K uphill and
  from 49-69 K to 41-56 K on the flat. The other assumptions checked do not inflate the swing: the equal split of the
  18 E understates its larger inverter; the fixed M at low speed moves loss from the IGBT to the diode; the
  low-frequency regime lasts 1-2 s per start; the 150 °C conduction parameters change the swing by at most 3 K.
- **Proposal for the main session (ours):** compute the current per motor from the torque, I_rms =
  max(T / k_T, P_el / (√3 V_max cos φ)), capped at I_max, with k_T = 6.2 Nm/A rms (MAN), V_max = V_dc/√2, cos φ 0.9
  and M rising with the speed; give each motor of the 18 E its own limits (1,400 Nm and 160 kW; 2,100 Nm and 240 kW).
  Open inputs: the gear ratio of the VBZ buses (5.12 or 8.17; up to 12 K of difference on the synthetic cycle), the
  motor constants of the MG4115-1 and of the HESS motor (MAN, HESS or VBZ), and the 18 E cap (400 or 320 kW).

## 6. Source entries

### P1. Konzept, Hitz, Reick 2025: energy model of a battery bus, checked on VBZ data

- **Reference.** Konzept, A., Hitz, A., Reick, B. (2025). Development of a simulation model for predicting energy
  consumption of battery-electric buses. *SNE Simulation Notes Europe* 35(1), 49-53. DOI 10.11128/sne.35.sn.10728
  (project key `Konzept2025`). https://doi.org/10.11128/sne.35.sn.10728
- **What it is.** A peer-reviewed short note (ASIM SST 2024) of the Ravensburg-Weingarten University of Applied
  Sciences. Entry T7 of ST and B9 of BTV.
- **Evidence basis.** Read in full again on 14 Dec 2026 (5 pages, text layer of the copy downloaded on 10 Nov 2026).
- **Findings used here.** Eqs. 1-2 (p. 2): the four resistances, with F_RW = m_ges g μ and the inertia term
  a_x (e_i m_net + m_pl), so the rotating-mass factor e_i acts on the empty mass only. Motor efficiency from a map
  of an asynchronous motor "with similar power data", because the MAN motor data were not known (p. 2); constant
  efficiency for gearbox and power electronics (p. 2); heat-pump power from a lookup table over the outside
  temperature, after Heß et al. 2023 (their ref. [11]) (p. 2); other auxiliaries as one constant power (p. 3).
  Battery: the table-based cell model of Simscape with an NMC cell of 4.15 V maximum open-circuit voltage and
  14.44 Ah, open-circuit voltage and internal resistance over SOC and temperature; I_bat = P_total / U_bat (Eq. 3);
  "800 V system with 65 % of the 480 kWh battery capacity usable" (Sect. 1.1, p. 3).
- **Not in the paper.** No numerical value of μ, c_w, A, ρ_A, e_i, the efficiencies, the auxiliary power or the
  cell resistance.

### P2. Semikron, data sheet *SKAI 45 A2 GD12-W12CI, HV SKAI 2, three-phase IGBT inverter*, target data, Rev. 10, 20 Apr 2011

- **Reference.** SEMIKRON International, product no. 14282007, 9 pages. The copy read is served by a third-party
  data-sheet site: https://www.qdatasheet.com/pdf-view/SKAI45A2GD12-W12CI-Semikron.pdf (fetched 14 Dec 2026). The
  maker's own page for the family (https://www.semikron-danfoss.com/products/product-lines/skai/skai-2-hv.html)
  answered HTTP 403 to the fetch tool; the maker's copy of this data sheet was not found.
- **What it is.** The maker's data sheet of the 1200 V member of the SKAI 2 HV family, the reference inverter of
  CI (S2, S8). "Target data": values of the development stage. It gives the inverter, not its modules.
- **Evidence basis.** Read in part: pp. 1-2 (all tables of characteristics: electrical, mechanical, hydraulic,
  environmental, interface, protection) and the start of p. 3 (signal connector); pp. 7-8 (all figures, Figs. 1-11)
  rendered and read on 14 Dec 2026 (copy of the same URL, 9 pages). Not read: the rest of the pin list (pp. 3-6, 9).
- **Findings.** See the table of step 7c. Also: overcurrent trip 567 A peak; AC current sensing ±616 A; measurable
  DC-link voltage 0-1000 V; protection trip on the ceramic substrate at 120 °C (p. 2); weight 15 kg (p. 1).
- **Also seen.** The data sheet of the 600 V member, SKAI 90 A2 GD06-2050WCI, Rev. 1.0, 11 Sep 2015 (11 pages,
  https://www.greentecauto.com/wp-content/uploads/2023/03/SEMIKRON_INVERTER_DATA_SHEET.pdf): read in part (text
  layer of pp. 1-3, which is jumbled in the columns); its nominal conditions name f_sw = 6 kHz, V_CC = 350 V and a
  coolant at 60 °C. Not used for the 800 V buses.

### P3. Semikron, data sheet *SKiM459GD12E4, SKiM 93, Trench IGBT Modules*, Rev. 8.0, 12 May 2016

- **Reference.** SEMIKRON International, product no. 23930010, 6 pages. Copy read from a third-party data-sheet site:
  https://dtsheet.com/doc/1534351/datasheet (PDF https://s1.dtsheet.com/store/data/001534351.pdf, fetched
  14 Dec 2026); the PDF metadata name the maker's file "SKiM459GD12E4_8.0_23930010_DS". The maker lists the product
  as discontinued (search result of the maker's product page; the page itself answered HTTP 403).
- **What it is.** The maker's data sheet of a six-pack (three half bridges) IGBT module with sintered chips and no
  baseplate, of the module family whose parameter set CI uses for the power-cycling model (CI, S5 Table 3:
  "SKiM63/93, SKiiP4").
- **Evidence basis.** Read in full (6 pages: text layer of pp. 1-3; figures of p. 4 inspected on a rendering; p. 5
  drawing; p. 6 legal text).
- **Findings.** See the table of step 7c. Also: I_C at T_s = 70 °C, 452 A (paste 0.8 W/(m K)); terminal resistance
  R_CC'+EE' 0.3 mΩ (25 °C) and 0.5 mΩ (125 °C) per switch; stray inductance 10-15 nH; weight 1,042 g; case
  temperature at most 125 °C; recommended operation −40 to 150 °C (pp. 1, 3).
- **Also read.** SKiM609GAR12E4 V2 (SKiM 93, chopper topology "GAR", Rev. 1.0, 2 Aug 2021, 6 pages, maker's copy
  https://assets.danfoss.com/documents/latest/421779/AI498335251942en-000101.pdf): read in full (text layer). The
  same IGBT 4 chips at 600 A: V_CE0 0.80 / 0.70 V, r_CE 1.75 / 2.6 mΩ, E_on 136 mJ and E_off 83 mJ at 600 V,
  600 A, 150 °C, R_th(j-s) 0.068 K/W per IGBT. Not used, because a chopper is not an inverter leg.

### P4. Infineon, data sheet *FS03MR12A6MA1B, HybridPACK Drive module with CoolSiC Automotive MOSFET*, revision 1.00, 23 Mar 2021

- **Reference.** Infineon Technologies AG, 15 pages. Maker's copy:
  https://www.infineon.com/assets/row/public/documents/10/49/infineon-fs03mr12a6ma1b-datasheet-en.pdf (fetched
  14 Dec 2026).
- **What it is.** The maker's data sheet of a SiC six-pack module for vehicle traction inverters (applications on
  p. 1: hybrid and electric vehicles, motor drives, commercial agriculture vehicles).
- **Evidence basis.** Read in part: p. 1 (text), pp. 3-6 and p. 9 (rendered and read). Not read: p. 2 (contents),
  pp. 7-8 and 10-15 (other diagrams, circuit, package, revision history, notice).
- **Findings.** See the table of step 7c. Also: pressure drop 64 mbar at 10 dm³/min, 60 °C (p. 3); module lead
  resistance 0.75 mΩ per switch (p. 3); weight 720 g (p. 3); R_thJF falls from about 0.112 to 0.097 K/W when the
  flow rises from 4 to 14 dm³/min (p. 9, diagram R_thJF = f(dV/dt)); E_on and E_off rise about linearly with the
  current, to about 38 and 45 mJ at 800 A (p. 9, diagram E = f(I_D)).

### P5. Beckers, Besselink, Nijmeijer 2025: energy losses in suspension dampers and rolling resistance of a battery bus

- **Reference.** Beckers, C. J. J., Besselink, I. J. M., Nijmeijer, H. (2025). Quantification of energy losses in
  suspension dampers and its effects on rolling resistance. *Vehicle System Dynamics*, published online 1 Apr 2025.
  DOI 10.1080/00423114.2025.2482038. Open access (CC BY). Copy read:
  https://publications.tno.nl/publication/34644035/rdtKFC4o/beckers-2025-quantification.pdf (22 pages).
- **What it is.** A peer-reviewed journal paper of Eindhoven University of Technology and TNO. The maker of the 12 m
  battery bus is not named in the parts read.
- **Evidence basis.** Read in part: abstract, Sect. 1 (introduction), Sect. 3.1, Sect. 4 (4.1-4.3), Sect. 5, Tables
  1-2, Fig. 15. Not read: Sect. 2 (the quarter-car model), Sects. 3.2-3.3 (validation details).
- **Findings used here.** "An average bus-tyre rolling resistance of 5.5 N/kN", carried from Bachmann (2017),
  dissertation, RWTH Aachen; with the tare mass of Table 2 it gives about 776 N, 0.215 kWh/km, about 16 % of an
  average 1.3 kWh/km (Sect. 4.3, printed pp. 18-19). Coast-down tests (NEN-ISO 10521-1) of an unladen 12 m battery bus
  on four surfaces: μ about doubles from smooth asphalt to Belgian blocks (Fig. 15, normalised values only). Table 2
  (printed p. 6), 12 m battery bus, per corner: front axle sprung mass 2,390 kg unladen and 3,018 kg laden, unsprung
  425 kg, one tyre per corner; rear axle sprung 3,685 kg unladen and 5,037 kg laden, unsprung 695.5 kg; the rear
  axle has "double springs, dampers, and tyres" (Sect. 4.2), that is twin tyres.
- **Our arithmetic from Table 2.** Front axle 2 × (2,390 + 425) = 5,630 kg unladen, 6,886 kg laden; rear axle
  2 × (3,685 + 695.5) = 8,761 kg unladen, 11,465 kg laden. Tare 14,391 kg (consistent with 776 N at 5.5 N/kN); front
  share 39 % unladen, 37.5 % laden; of the 3,960 kg of load, 32 % goes to the front axle and 68 % to the rear axle.

### P6. SUMO documentation, page "Electric" (electric vehicles), example vehicle type "ElectricBus"

- **Reference.** Eclipse SUMO documentation, `docs/web/docs/Models/Electric.md`, branch `main`, raw Markdown:
  https://raw.githubusercontent.com/eclipse-sumo/sumo/main/docs/web/docs/Models/Electric.md (fetched 14 Dec 2026);
  web version https://sumo.dlr.de/docs/Models/Electric.html. Entry T1 of ST read the same page in full on 10 Nov 2026.
- **What it is.** Software documentation. The example carries "the values for a city bus from the original
  publication" (Kurczveil, López, Schnieder 2014, not read).
- **Evidence basis.** Read in part on 14 Dec 2026 (the example vehicle type and the table of default parameters),
  through the fetch tool's extraction.
- **Findings.** ElectricBus: mass 10,000 kg, front surface area 5 m², air drag coefficient 0.6, rotating mass 100 kg,
  radial drag coefficient 0.5, rolling drag coefficient 0.01, constant power intake 100 W, propulsion and recuperation
  efficiency 0.9, battery capacity 2,000 Wh. So it is a demonstration, not a calibrated bus (as ST, T1 noted).

### P7. De Filippo, Marano, Sioshansi: simulation of an electric bus system at The Ohio State University

- **Reference.** De Filippo, G., Marano, V., Sioshansi, R. "Simulation of an electric transportation system at The
  Ohio State University". Preprint submitted to *Applied Energy*, 30 Sep 2013 (11 pages). Copy read:
  https://www.cmu.edu/ceic/people/rsioshan/docs/elect_bus.pdf. The journal version was not checked.
- **Evidence basis.** Read in part: Sects. 1, 2 (bus model) and 4 (case study and assumptions), Table 1.
- **Findings used here.** M_equ = 0.1 M for the rotating parts, "could vary between 7% and 13%" after three cited
  works (Sect. 2, Eq. 2). Chargers modelled "with [...] 5% efficiency losses" (Sect. 4); "assuming 90%-efficient
  charging" in an example (Sect. 1). Both are assumptions of the study, not measurements.

### P8. Heß et al. 2023: HVAC energy of battery buses in dependence on equipment and operation

- **Reference.** Heß, L., Dimova, D., Piechalski, J. W., Rusche, S., Best, P., Sonnekalb, M. (2023). Analysis of the
  specific energy consumption of battery-driven electrical buses for heating and cooling in dependence on the
  technical equipment and operating conditions. *World Electric Vehicle Journal* 14(5), 126. DOI
  10.3390/wevj14050126. https://www.mdpi.com/2032-6653/14/5/126 (open access). It is ref. [11] of P1, the source of
  P1's heat-pump table.
- **What it is.** A peer-reviewed journal paper (Konvekta AG and partners): measured HVAC energy of two airport buses
  and two city buses.
- **Evidence basis.** Read in part, through two extractions of the web text by the fetch tool (Sects. 2-4, Table 1,
  the reference line); the curves of Figs. 1-4 were not seen. The values below appeared the same in both extractions.
- **Findings used here.** City buses: Solaris Urbino 12 electric, floor area 30.6 m², CO2 heat pump (25 kW cooling,
  14-21 kW heating), electric heater up to 32.4 kW, a 10 kW heater for the driver's cab; data June-December 2021,
  564 h, 4-34 °C. Cooling about 0.4 kWh/h at 22 °C, rising to about 8.6 kWh/h at 34 °C; heating at most about
  8.8 kWh/h at 12 °C (Sect. 3.2). Mean HVAC 5.8 kWh/h, 4.1 kWh/h after an optimised control; heat-pump COP about
  2.7-4.3 at 10-20 °C and 2.4-2.7 at 0-5 °C (Sect. 4). No value below 4 °C; no kWh/km.

### P9. NREL 2021: *Electrifying Transit: A Guidebook for Implementing Battery Electric Buses*, case study Buenos Aires

- **Reference.** Aamodt, A., Cory, K., Coney, K. (2021). *Electrifying Transit: A Guidebook for Implementing Battery
  Electric Buses.* National Renewable Energy Laboratory, April 2021, 71 pages (USAID-NREL Partnership). Copy read:
  https://afdc.energy.gov/files/u/publication/76932.pdf (US Alternative Fuels Data Center).
- **What it is.** An official report of a US national laboratory; the case study summarises a pilot report of the
  city of Buenos Aires (not read).
- **Evidence basis.** Read in part: Case Study 4, printed p. 44. The value is carried by NREL from the pilot.
- **Findings used here.** Two Yutong ZK6128BEVG (12 m class, 324 kWh), line 59, May 2019-May 2020, one charging
  station of 150 kW nominal: mean consumption 1.01 kWh/km at the bus; "Considering the inherent losses of the
  charging process of 13.6%, the real consumption from the charging station was 1.17 kWh/km". Our arithmetic:
  1.01 / 1.17 = 0.86 from the charger's supply to the energy used by the bus. Capacity loss after one year: 2.7 % and
  4.1 %.

### P10. OpenStreetMap area "Busgarage Hardau" and the swisstopo transformation service REFRAME

- **References.** OpenStreetMap, way 1470191222 (landuse = industrial, name "Busgarage Hardau", Hard, Kreis 4, 8004
  Zürich), found with the search service Nominatim:
  https://nominatim.openstreetmap.org/search?q=Busgarage+Hardau&format=jsonv2&addressdetails=1&countrycodes=ch
  (14 Dec 2026; data © OpenStreetMap contributors, ODbL 1.0); https://www.openstreetmap.org/way/1470191222.
  Transformation to LV95 by the Federal Office of Topography: https://geodesy.geo.admin.ch/reframe/wgs84tolv95?easting=8.5071188&northing=47.3820029&format=json.
- **Evidence basis.** Both service answers read in full (one search result; one transformation).
- **Findings.** Centre point of the area given by Nominatim: 47.3820029 N, 8.5071188 E (WGS84); bounding box
  47.3809-47.3829 N, 8.5050-8.5090 E (about 230 m × 300 m). LV95: E 2,680,684.8 m, N 1,248,456.8 m. The city's page
  on the building (https://www.stadt-zuerich.ch/de/planen-und-bauen/portfolio/bauten-anlagen/verkehr/busgarage-hardau.html,
  read in full) places the site "zwischen Herdern-, Bullinger- und Bienenstrasse" (between Herdern-, Bullinger- and
  Bienenstrasse), built 2017-2020; it gives no street address. No street address of the garage was found on a VBZ or
  city page.

### P11. Semikron Danfoss, Application Note AN 15-001 *Estimation of Liquid Cooled Heat Sink Performance at Different Operation Conditions*, rev. 01, 4 Sep 2024

- **Reference.** Kind, M. (prepared), Scheuermann, U. (approved). Semikron Danfoss International GmbH, 12 pages. Maker's
  copy: https://assets.danfoss.com/documents/latest/444052/AB501642838478en-000201.pdf (fetched 14 Dec 2026).
- **What it is.** The maker's application note on the thermal impedance Z_th(s-a) of liquid-cooled heat sinks
  (s: heat sink, a: fluid at the inlet), measured on a SKiiP1814GB17E4 on the liquid cooler NHC.
- **Evidence basis.** Read in full (text layer of the 12 pages; the curves of Figs. 3-8 were not read as values).
- **Findings.** See section 5.1. Also: R_th is the stationary value of Z_th (p. 2); Z_th(s-a) cannot be measured
  directly and is computed as Z_th(j-a) − Z_th(j-s) (p. 3); the Semikron standard coolant is 50 % water and 50 % glycol,
  Glysantin G48 (p. 1); the formula will be implemented in SemiSel (p. 10).

### P12. Semikron Danfoss, Application Note AN 14-004 *Thermal Resistance of IGBT Modules - Specification and Modelling*, rev. 02, 2 Aug 2024

- **Reference.** Wintrich, A. (prepared), Beckedahl, P. (approved). Semikron Danfoss International GmbH, 15 pages.
  Maker's copy: https://assets.danfoss.com/documents/latest/444048/AB501651003501en-000201.pdf (fetched 14 Dec 2026).
- **What it is.** The maker's application note on how R_th(j-c), R_th(c-s) and R_th(j-s) are measured and specified,
  and how they are modelled.
- **Evidence basis.** Read in full (text layer of the 15 pages; the curves of Figs. 4, 6-9 were not read as values).
- **Findings.** For modules without baseplate, R_th(j-s) is given per IGBT or diode switch, the thermal coupling inside
  the module is low "and is modeled inside the heatsink": one common R_th(s-a) under the switch-specific R_th(j-s)
  (Sect. 3 and Fig. 11, pp. 10-11). Since 2015, the R_th(j-s) of a data sheet is the mean of the worst switch over many
  modules, for single-switch operation (Sect. 4.1, p. 12). T_s is measured in a blind hole 2 mm under the chip
  (Table 1, p. 3). The values hold only with the specified paste and mounting (Sect. 2.6, p. 10). The reference list
  names *SKiM IGBT Modules Technical Explanations*, version 1.5, July 2011 (ref. [7]; not read).

### P13. Semikron, data sheet of the liquid heat sink *NHC 152 - SKiM93* (Rev. 03) and *NHC 152 - SKiM63* (Rev. 02), 28 Jun 2011

- **Reference.** SEMIKRON, 4 pages (pp. 1-2 for SKiM 63, pp. 3-4 for SKiM 93). Copy read from a third-party data-sheet
  site: https://dtsheet.com/doc/1445749/datasheet (PDF https://s1.dtsheet.com/store/data/001445749.pdf, fetched
  14 Dec 2026; PDF created 29 Jun 2011). The maker's copy was not found.
- **What it is.** The maker's data sheet of its liquid heat sink "for SKiM 63 / 93" (152 mm × 182 mm × 25 mm,
  ports G1/2, nominal pressure 3 bar), with values "measured with SKiM 93 + NHC".
- **Evidence basis.** Read in full (text layer of the 4 pages; pp. 3-4 rendered and read, curves included).
- **Findings.** See section 5.1. Also for SKiM 63 on the same heat sink (p. 1): R_th(s-a) IGBT 0.0164 K/W and diode
  0.0187 K/W per module (0.0984 and 0.1122 K/W per switch, p. 2); Foster pairs IGBT 0.0155 K/W with 11 s and
  0.0009 K/W with 55 s; diode 0.0177 K/W with 33 s and 0.0010 K/W with 165 s (p. 1). Pressure drop of the SKiM 93
  version at 10 l/min: about 45-55 mbar (p. 3, curve).

### P14. Semikron, *SKiM 63/93 IGBT Modules - Technical Explanations*, version 1.51, October 2013

- **Reference.** Häuser, S. SEMIKRON, 43 pages. Copy read from a third-party data-sheet site:
  https://dtsheet.com/doc/1441680/technical-explanations (PDF https://s1.dtsheet.com/store/data/001441680.pdf,
  fetched 14 Dec 2026). The maker's copy was not found. P12 cites version 1.5 of July 2011 (its ref. [7]).
- **What it is.** The maker's technical explanations of the SKiM 63 and SKiM 93 module families.
- **Evidence basis.** Read in part: pp. 1-3 (contents, introduction), pp. 11-13 (chip positions, thermal material data,
  pressure on the heat sink), p. 17 (selection guide), pp. 18-20 (Sect. 4, thermal resistances; start of Sect. 5); p. 19
  rendered and read. Not read: the rest (electrical behaviour, sensors, springs, reliability, design, packing).
- **Findings.** See section 5.1 (Tab. 4-1, p. 19). Also: SKiM 93 footprint 150 mm × 160 mm (p. 3); R_th(j-s) "depends
  largely on the thermal paste" and is given as a typical value; T_s is measured 2 mm under the module, directly under
  the chip (Sect. 4.1, p. 18); each half bridge has its own NTC sensor on the substrate, and the relation between the
  sensor and the chip temperature depends on the cooling (Sect. 5, p. 20).

### P15. US patent 6,329,723 B1: *Coolant temperature control for regulating the coolant temperature of a power converter of an electrically driven vehicle*

- **Reference.** Hilpert, G. (inventor), DaimlerChrysler AG (assignee). Filed 1 Jul 1999 (priority 9 Jul 1998), granted
  11 Dec 2001. Page read: https://patents.google.com/patent/US6329723B1/en (14 Dec 2026).
- **What it is.** A patent on regulating the coolant of a traction converter to a set value above the air temperature,
  to cut the thermal cycling of the semiconductor modules; field: electrically driven vehicles, "in particular an
  electric locomotive".
- **Evidence basis.** Read in part, through two extractions of the page text by the fetch tool: the background
  ("State of the Art"), the description of the invention and the claims. The figures and the column and line numbers
  were not seen.
- **Findings used here.** In the state of the art the coolant follows the air: its fluctuations are "decisively
  influenced by the seasonal cycle and the daily cycle"; under high load the coolant is 10 to 20 K above the air;
  alternating loads add fluctuations of 5 to 20 K. The patent cites about 11,000 daily cycles and 500,000 load cycles
  over a locomotive life, and claims a component life longer by factors of 2 to 10 with the regulated coolant.

### P16. Turan, Yakı, Birgül, Kaya 2024: motor cooling lines of an electric bus, 1D models and tests

- **Reference.** Turan, A., Yakı, E., Birgül, Ş. E., Kaya, H. (2024). Analysis of motor cooling lines of electric buses
  with 1D models and verification with experiments. SAE Technical Paper 2024-01-5070. DOI 10.4271/2024-01-5070. Open
  access (CC BY-NC-ND). Copy read: https://saemobilus.sae.org/downloads/papers/2024-01-5070/Full%20Text%20PDF.
- **What it is.** A paper of Anadolu Isuzu on the cooling loop (pump, radiator, motor, inverter, DC-DC converter, air
  compressor) of the 12 m battery bus Citivolt: flow rates computed with KULI and measured.
- **Evidence basis.** Read in full (8 pages, text layer; p. 6 rendered for Table 5).
- **Findings used here.** Coolant 50 % glycol, BASF G48, as the motor and inverter supplier recommends (p. 3);
  inverter flow 10.2-12.1 l/min in the pump's operating range (p. 6, Table 5); the inverter and the DC-DC converter sit
  downstream of the radiator (p. 5). The flow test ran at standstill with the coolant at 23-28 °C and the air at
  20 °C (p. 3); the model ignores thermal effects (p. 7), so the paper gives no coolant temperature in service.

### P17. Sustainable Bus, *Spotlight on MAN Lion's City 10 E, the 10.5m e-bus that completes the Lion's family*, 3 Oct 2023

- **Reference.** Editorial staff, Sustainable Bus (trade magazine, Italy).
  https://www.sustainable-bus.com/news/spotlight-on-man-lion-s-city-10-e/ (read 14 Dec 2026).
- **What it is.** A trade-press article on the presentation of the Lion's City 10 E at the UITP Summit, Barcelona,
  with driving impressions.
- **Evidence basis.** Read in part, through two extractions of the page text by the fetch tool (the paragraphs on the
  drive, the voltage and the inverter); the full text was not seen at once.
- **Findings used here.** "The powertrain is the same as the 12E, with a Traton synchronous central motor capable of
  160 kW of continuous power and 240 peak"; "a maximum torque of 2,100 Nm available from 900 RPM upward" (as printed);
  the motor "integrates an output reduction of 1:1.595, which is added to 1:5.12 at the axle", with the ZF AV133 portal
  axle; "Traction control is entrusted to an inverter positioned behind the motor itself", with its own cooling unit;
  "The working voltage is between 504 and 765 VCC, with a nominal value of 662 VCC". No inverter maker.
- **Also read.** Sustainable Bus, *MAN Lion's City 18 E, series production in 2021. With 640 kWh battery*, 13 May 2020,
  https://www.sustainable-bus.com/electric-bus/man-lions-city-18-e-electric-bus-2021/ (read in part, through the fetch
  tool's extraction): "two central motors on the second and third axles, developed within the Traton group"; the
  driveline "produces between 320 kW and a maximum of 480 kW"; the two driven axles are "electronically
  synchronised". No inverter data.

### P18. Siemens, *ELFA* component data sheets (file "DS_Comp_AM"), Industry Sector DT LD T HD, 03/2011

- **Reference.** Siemens AG, 18 pages (PDF created 25 Mar 2011). Copy read from a third-party data-sheet site:
  https://dtsheet.com/doc/1803684/elfa-data-sheets (PDF https://s1.dtsheet.com/store/data/001803684.pdf, fetched
  14 Dec 2026). The maker's copy was not found. It is the "preliminary" sheet of section 7.1 (row on the HESS).
- **What it is.** The maker's data sheets of the components of its ELFA drive system for buses and trucks: induction
  motors 1PV5..., generators 1FV5..., permanent-magnet motors 1DB2016, 1DB2022, 1DB2024, auxiliary motors, the
  "IGBT MONO" inverter, a reactor, a summation gearbox, a vehicle interface, and a change index.
- **Evidence basis.** Read in full (text layer of the 18 pages; the torque-speed curves were not read as values).
- **Findings used here.** See section 5.2 (b). PEM motors: 1DB2016-WS54 ("PRELIMINARY"), 650 V DC, 160 kW at
  1,500 rpm, 1,500 Nm at 210 A, 2,500 Nm at 350 A, 3,500 rpm, under 350 kg, curve "@650 V DC, 1 x 350A"; 1DB2022-WS36
  ("PRELIMINARY"), 650 V DC, 200 kW at 1,500 rpm, 2,000 Nm at 320 A, 3,800 Nm at 600 A, rated current 300 A, 480 kg,
  curve "@ 650 V DC, 2 x 300A"; 1DB2024-WS36, 750 V DC, 320 kW at 1,500 rpm, 2,900 Nm at 360 A, 4,500 Nm at 640 A,
  500 kg. Inverter: 650 V DC rated, 300-750 V, 250 A rated, 200 kVA at 460 V AC, 350 A for 10 s, 320 kVA at 500 V AC,
  2-6 kHz, 30 kg, IP 6K9K. The sheets are from 2011; the HESS buses of 2022-2024 carry a later motor generation.

### P19. Accelera by Cummins, *Heavy Duty Traction Inverter ELFA3 V3.2*, Bulletin 6459191, 4/24

- **Reference.** Accelera Inc., Columbus (Indiana), 2 pages.
  https://www.accelerazero.com/sites/default/files/2024-08/ELFA%203%20V3.2.pdf (fetched 14 Dec 2026). Web page:
  https://www.accelerazero.com/elfa (read 14 Dec 2026).
- **What it is.** The maker's spec sheet of the third ELFA inverter generation, now sold by Accelera (Cummins); the
  web page marks the V3.2 as "Coming soon".
- **Evidence basis.** Spec sheet read in full (text layer of the 2 pages). Web page read in part, through the fetch
  tool's extraction (the specification table and the motor sentences).
- **Findings used here.** DC input 300-850 V, rated 800 V; rated DC current 350 A; rated output power 240 kVA at
  460 V AC; rated output current 300 A; maximum output current 550 A; 15 kg; IP6K9K; "Operation of double winding
  motor"; ISO 26262 ASIL C (p. 2). Web page: "300A rated (30 min), 550A max (60 Sec)"; operation voltage 300-800 V DC
  (the page and the sheet differ on the upper limit). No semiconductor type stated.

### P20. Accelera by Cummins, *Traction Systems NextGen 1CS2016*, 7/24

- **Reference.** Accelera by Cummins, 2 pages (file title "1CS2016 Motor System - Spec Sheets", created
  4 Feb 2025).
  https://www.accelerazero.com/sites/default/files/2025-02/1CS2016%20Motor%20System%20-%20Spec%20Sheets%20-%20Copyright%20Accelera%20by%20Cummins%20-%2004022025.pdf
  (fetched 14 Dec 2026). Web page: https://www.accelerazero.com/nextgen-1cs2016 (read 14 Dec 2026).
- **What it is.** The maker's spec sheet of a permanent-magnet traction motor "for direct drive applications",
  "Suitable for Transit Bus".
- **Evidence basis.** Spec sheet read in full (text layer of the 2 pages). Web page read in part, through the fetch
  tool's extraction.
- **Findings used here.** "up to 700 VDC"; "up to 230 kW / 310 kW" (continuous / maximum); "up to 3000 Nm"; 97 %
  efficiency "over wide range of operations"; liquid cooling; "Motor: 270kg, Inverter : 15 kg" (p. 2). No current, no
  speed.

### P21. Scania México, *Ficha técnica C 248E B4x2EI* (technical sheet), 2023

- **Reference.** Scania, 1 page (PDF created 25-26 Apr 2023, title "Ficha_Tecnica_C 248E B4x2EI_5"), in Spanish.
  https://www.scania.com/content/dam/www/market/mx/sitio-2021/home/Ficha_Tecnica_C_248E_B4x2EI_5_v10.pdf (fetched
  14 Dec 2026).
- **What it is.** The maker's sheet of an electric bus chassis for Mexico (our reading: batteries on the roof, plug-in
  or pantograph charging, independent front suspension).
- **Evidence basis.** Read in full (text layer of the one page).
- **Findings used here.** "motor eléctrico mg4115-1" (electric motor mg4115-1); "Síncrono de imanes permanentes"
  (permanent-magnet synchronous); "Montaje Lateral" (side mounting); torque 2,100 Nm; power 248 kW (333 hp); gearbox
  "GE21S21", "Caja de dos velocidades" (two-speed gearbox), ratios 2.59:1 and 1:1; differential ratio 6.19:1; battery
  254 kWh (330 kWh optional). No inverter data. The motor type is the one of the Swiss approvals of the MAN types
  (BTV, B7: "Scania/MAN MG4115-1").

### P22. Semikron Danfoss, brochure *Power Electronics for E-Mobility: Power Electronics for On- and Off-Highway Vehicles*, 05/2025

- **Reference.** Semikron Danfoss, 16 pages (PDF created 8 Apr 2025).
  https://assets.danfoss.com/documents/latest/472441/AD506438704423en-000201.pdf (fetched 14 Dec 2026).
- **What it is.** The maker's portfolio brochure: power modules (DCM, eMPack, SKiM 93) and inverter systems (SKAI HV,
  SKAI LV).
- **Evidence basis.** Read in full (text layer of the 16 pages).
- **Findings used here.** SKAI HV: "up to 950VDC", "Phase current up to 600ARMS", "Apparent power up to 500kVA"
  (p. 5); SKAI 2 HV+: IGBT, "single side sintered, AlCu bonded", "Up to 300kVA"; SKAI 3 HV Power Core: double side
  sintered SiC MOSFETs, "Up to 500kVA", for direct integration into an e-axle (p. 13). SKiM 93 modules are named for
  off-highway traction drives (p. 3).

### P23. Scania, web page *Electrified power systems* (industrial and marine e-machine)

- **Reference.** https://www.scania.com/group/en/home/products-and-services/engines/electrified-power-systems.html
  (read 14 Dec 2026).
- **What it is.** The maker's product page of its electric machine for industrial use.
- **Evidence basis.** Read in part, through the fetch tool's extraction (the technical values).
- **Findings used here.** "230 kW continuous @ 2,100 rpm"; "295 kW peak @ 1,400 rpm"; "1,400 Nm continuous"; "2,000 Nm
  peak @ 0–1,400 rpm"; "0-2,900 rpm"; "650 V (DC)"; oil cooled; "280 kg (including inverter)". No inverter rating or
  maker. Whether this machine is the MG4115-1 is not stated (our reading: the same class).

## 7. Gaps

Checked on 14 Dec 2026. "Not found" means: no source read gives it.

### 7.1 Values that no source read gives

| Missing value | Step | What we use instead | How to fill it |
|---|---|---|---|
| Inverter maker, semiconductor and power module of the three types | 7c | reference modules: SKiM459GD12E4 in a SKAI 2 HV (Si) for the MAN buses, FS03MR12A6MA1B (SiC) for the HESS (P2-P4); for the HESS, the ELFA 3 of the motor's maker is the likely inverter (section 5.2, our estimate) | ask VBZ, MAN or HESS (also BTV, section 5). Searched again on 14 Dec 2026 (MAN pages, Sustainable Bus, Scania and Accelera pages, searches in English and German): the MAN motor is the TRATON machine MG4115-1 (P17, P21), its inverter is not named |
| Motor constants of the MG4115-1 and of the HESS motor: torque per ampere, base speed, pole pairs, power factor | 7c | k_T = 6.2 Nm/A rms, V_max = V_dc/√2, cos φ 0.9 (section 5.2, our estimate from P18 and the power data); 4-8 pole pairs (our assumption) | a motor data sheet (Scania, Accelera) or VBZ diagnostic data |
| Gear ratio, motor to wheel, of the VBZ 12 E and 18 E | 5, 7c | 5.12 (approval, BTV B7); 8.17 if the 1:1.595 stage of the 10 E (P17) is also in the 12 E and 18 E | MAN or the VBZ workshop |
| The module inside the SKAI 2 HV; R_th(s-a) and Z_th(s-a) of the SKAI 2 HV's own cooler | 7c | SKiM459GD12E4; R_sf from 0.063 K/W (the maker's heat sink NHC 152 for SKiM 93, P13) to 0.22 K/W (P2, Fig. 2), proposal 0.13 K/W (P2, Fig. 11), with the Foster shape of the NHC 152 (section 5.1). P2 has no Z_th(s-a): its Fig. 8 carries that caption over a current plot | Semikron Danfoss (the SKAI 2 HV application manual, not found); the maker's simulation tool SemiSel (P11, p. 10; P14, p. 17), not tried |
| Battery and drive voltage of the HESS; its motor data sheet (Siemens "1DB20* / 1CS2*") | 6, 7a, 7c | about 700 V nominal, from 150 kW at 200 A (BTV, B2 p. 6) | HESS or VBZ. The "preliminary" Siemens sheet of the 1DB2016 motor (650 V DC, 160 kW) was read on 14 Dec 2026 (P18, a sheet of 2011); the Accelera 1CS2016 (230 kW continuous, 310 kW maximum, 3,000 Nm, up to 700 V DC, P20) matches the approved torque of the HESS; that it is the HESS motor is our estimate |
| Motor efficiency maps (MAN GE21F1, Siemens); gearbox efficiency; measured drive and recuperation efficiency | 5 | 0.85 each way (our estimate), to calibrate on BTV, B9 and B10 | the VTT chassis-dynamometer study of five battery buses (cris.vtt.fi answered HTTP 403); Kivekäs et al. 2018, *Energies* 11(7), 1755 (its parameter tables are images; the PDF exceeds the 10 MB limit of the fetch tool and could be read only by saving the file) |
| Measured c_w and frontal area of the three types | 5 | c_w 0.6 (P6, a demonstration value), A 7.6 m² (our estimate) | coast-down data of the maker; P5 gives only normalised coast-down results |
| Class limits of the EU tyre label (Regulation (EU) 2020/740, Annex I) | 5 | μ = 0.0055 (P5) | EUR-Lex returned empty pages to the fetch tool (HTML and PDF, 14 Dec 2026); the text can be opened in a browser |
| Cell type, open-circuit voltage curve and internal resistance of the MAN and HESS packs | 6, 7a | NMC 186 cells, LFP 220 cells in series, 0.5-1 mΩ per cell (our estimates) | MAN or VW Group pack data; VBZ battery-management data. Lead: Vepsäläinen et al. 2018, *Energies* 11(12), 3267, give a pack resistance of a Finnish battery bus (seen only in the fetch tool's extraction; not used) |
| Where the 65 % window sits in the SOC | 6 | 17.5-82.5 % (our reading of a graphic) | MAN; VBZ |
| HVAC power below 4 °C for a heat-pump bus; the share of diesel heating of the VBZ buses; HVAC of the 18 E and the HESS | 5 | P_HVAC(T) of the instance, scaled by the length | VBZ telemetry (P1 had heat-pump power and the diesel-heater state); P8 data on request |
| Static axle loads of the three types (empty and laden); twin tyres on their driven axles | 7b | the split of another 12 m battery bus (P5); the instance's split for the 18 E | weighing at VBZ; the certificate of conformity of each type |
| Coolant temperature of a bus inverter against the air temperature | 7c | 60 °C + (T_w − T_ann) (ID); a comparable source gives T_air + 10-20 K under high load for an unregulated converter loop (P15, a locomotive) | bus telemetry (VBZ, MAN); measured bus or truck studies: none found (P16 and Broatch et al. 2023 give no inverter coolant temperature in service) |
| Street address of the garage Hardau | depot | the centre of the OpenStreetMap site (P10) | VBZ |
| Efficiency of the Siemens chargers at Hardau; what each published charging efficiency includes | depot | 0.86 (0.76-0.95) | Siemens charger data sheet; VBZ energy meters |

### 7.2 Documents seen but not read, or not usable

| Document | Status (14 Dec 2026) | Why it looks worthwhile |
|---|---|---|
| Semikron Danfoss product pages of the SKAI 2 HV and of the SKiM459GD12E4 | HTTP 403 to the fetch tool | the maker's current copies of P2 and P3 |
| Richardson RFPD copy of the data sheet SKAI 45 A2 GD12-WDI (no. 14282032) | HTTP 403 | a later 1200 V SKAI 2 HV type (the maker lists it as discontinued, search result only) |
| Mouser and Farnell copies of the English data sheet of FS03MR12A6MA1B | no answer within 30 s | none needed: the maker's copy was read (P4) |
| Hjelkrem et al. 2021, *Transportation Research Part D* 94, 102804 (battery-bus energy model, CC BY) | repository hosts did not resolve or redirected to an empty handle | a validated parameter set (drag, rolling resistance, auxiliaries) |
| Gallet et al. 2019, TUM CREATE copy | HTTP 404 | a large-scale microscopic e-bus model with parameters |
| Maker's copies of P13 (NHC 152) and P14 (SKiM Technical Explanations); Farnell copy of a Semikron heat-sink data sheet (farnell.com/datasheets/1929973.pdf) | not found; no answer within 30 s | the maker's current values of the NHC 152 and of Tab. 4-1 |
| *Simulation-Based Investigation and its Experimental Validation of the Thermal Behaviour of a Battery Electric City Bus*, SAE Technical Paper 2025-01-0266 | HTTP 403 (abstract page seen in a search only) | a validated thermal model of a city bus with its powertrain loop: a possible source for the coolant temperature against the air |
| Liu, T. (2019), *Thermal Management Solutions for Battery Electric City Buses in Cold Climates*, master's thesis, Aalto University (AMESim model of the VTT bus e-Muuli, validated on tests, −20 to 40 °C), copy https://core.ac.uk/download/237427362.pdf | HTTP 403 | the powertrain cooling loop of a battery bus, with ambient temperatures |
| Paper on IGBT junction-temperature measurement and load-cycle counting in test vehicles, DOI 10.1155/2015/652389 | HTTP 403 at the publisher (search snippet only) | measured junction-temperature cycles in vehicles |
| Broatch, Olmeda, Bares, Aceros (2023), *Energies* 16(1), 168, DOI 10.3390/en16010168 | read in part through the fetch tool's extraction (100,000 of 108,233 characters); no inverter loop, so not used | a GT-Suite model of a battery bus in winter; motor loop only |
| Data sheets of the 1200 V SKAI 2 HV types SKAI 45 A2 GD12-WDI (Richardson RFPD copy) and SKAI 45 A2 GD12-W24DI (elcodis copies) | HTTP 403; certificate error of the host (14 Dec 2026) | the rated and overload currents of the later and the "W24" variants: the data for a reinforced reference, if a margin is wanted (section 5.2) |
| Semikron Danfoss pages of the SKiM 93 line and of SKiM459GD12F4V4 | expired certificate; HTTP 403 (14 Dec 2026) | the list of SKiM 93 six-packs of 1200 V with their currents |
| Scania operator's manual "OPM 400" (til.scania.com) | HTTP 503 (14 Dec 2026) | may give the data of a Scania electric propulsion unit, inverter included |
| Siemens brochure "ELFA drive system" (bus-news.com download) | larger than the fetch tool's limit of 10 MB; not read (it could be read only by saving the file) | the ELFA 2 or ELFA 3 inverter of the years of the HESS buses |
| Siemens page "Drive systems for commercial vehicles" (siemens.com/uk) | the address served an unrelated page (14 Dec 2026) | the ELFA product data at Siemens before the move to Accelera |

### 7.3 A note on the method

- Three data sheets (P2, P3) were read in copies on third-party data-sheet sites, because the maker's pages answered
  HTTP 403. Their metadata name the maker's own files; the values should be checked against the maker's copies when
  they can be obtained.
- P6, P8 and P10 were read through the fetch tool's extraction of the web text, not as files. P8 was extracted twice
  with the same values.
- P13 and P14 were also read in copies on a third-party data-sheet site; P2, P11, P12, P13, P14 and P16 were read from
  the copies that the fetch tool kept outside the repository (text layer, and pages rendered where the text layer is
  jumbled or the values sit in figures). P15 was read through the fetch tool's extraction of the patent page.
- The values of P2, Figs. 2 and 11, and of P13, p. 4, were read from curves; their reading error is given in the rows.
- P18 was read in a copy on a third-party data-sheet site; P17, P23 and the web pages of P19 and P20 were read through
  the fetch tool's extraction of the page text. P18-P22 were read from the copies that the fetch tool kept outside the
  repository (text layer). The swings of section 5.2 come from a synthetic cycle, not from the twin's line 83.

## 8. Values chosen for the simulator (main-session estimates, 14 Dec 2026)

These values are in `simulator/sim.yaml`. No source gives them; they are our choices.

| Value | Choice | Reason |
|---|---|---|
| `regen_max_kw` | HESS 230, MAN_12_E 240, MAN_18_E 400 kW | The peak power of the motors (section 1, row "Motor, power"); we assume that the motors limit recuperation. |
| `v_dc` | 700 V for all types | A value inside the window of 500 to 785 V (section 5). |
| SiC reverse conduction (HESS) | `vf0` 0, `rf` = `rce` = 0.00455 ohm | We assume that the reverse current flows through the channel of the MOSFET. |
| Foster network of the SKiM459GD12E4 (MAN types) | IGBT: [R_i in K/W, tau_i in s] = [0.0110, 0.002], [0.0708, 0.13], [0.0101, 1.0], [0.0391, 5.3], [0.0227, 21.1], [0.0013, 123.0]; diode: [0.0186, 0.002], [0.1194, 0.13], [0.0171, 1.0], [0.0497, 5.3], [0.0288, 21.1], [0.0016, 123.0] | Module: the maker's rule 0.11 / 0.77 / 0.12 x R_th(j-s) with tau 1.0 / 0.13 / 0.002 s (P14, p. 19, Tab. 4-1), R_th(j-s) 0.092 (IGBT) and 0.155 (diode) K/W (P3). Cooler: R_sf 0.063 K/W per IGBT, the maker's heat sink NHC 152 for SKiM 93 at 65 C (P13, p. 3: 0.0118 K/W per module at 25 C, so 0.0708 per switch, about 0.063 at 65 C), 0.080 per diode (ratio 0.0150 / 0.0118 of P13, p. 3), split 62 / 36 / 2 % at 5.3 / 21.1 / 123 s (shape of P13, p. 3, scaled to 65 C by P11). Section 5.1. |

Adopted 14 Dec 2026 (user's choices: the sourced networks, then R_sf 0.063 K/W after the sensitivity runs); P13 p. 3 and P14 p. 19 checked by the main session on the fetched copies; the scaling of the time constants to 65 C (P11) not checked by the main session. Sensitivity on line 83 (Euler jobs 24867431-67; week 15, MAN 18 E, median inverter damage per km and largest junction swing; largest share of failed inverters of the line-83 schedule against the level 0.011): R_sf 0.063 K/W: 0.93e-6, 57 K, 0.002; 0.13 K/W: 3.0e-6, 78 K, 0.082; 0.22 K/W: 1.03e-5, 106 K, 0.72; gear ratio 5.12 at 0.13 K/W: 3.3e-6, 81 K, 0.119; the instance: 1.04e-6. The inverter result depends mainly on R_sf; every validation report states this range.

Earlier estimate, replaced by these sources: a fit by eye to P3, Fig. 9 (IGBT 0.0138 / 0.0322 / 0.0460 K/W with 0.005 / 0.05 / 0.3 s; diode 0.0233 / 0.0543 / 0.0775 K/W) plus one cooler pair of R_sf = 0.1755 K/W with 20 s, calibrated to T_j = 150 C at the rated point of P2 (300 A rms, 424 A peak; V_CC 750 V; 4 kHz; M 0.87; cos phi 0.85; coolant 65 C; 317.8 W per IGBT, R_sf = 85 K / 317.8 W - 0.092 K/W).

Check of the loss model of the simulator spec (Step 7, averaged losses of sinusoidal modulation) at the rated point of P2 (300 A rms, so a peak current of 424 A; V_CC 750 V; 4 kHz; M 0.87; cos phi 0.85), with the SKiM459GD12E4 values of section 5 at T_j = 150 C: 317.8 W per IGBT (conduction 74.7 W + 124.5 W, switching 118.6 W) and 107.3 W per diode, so six IGBTs and six diodes lose 6 x (317.8 + 107.3) W = 2.55 kW, against 2.4 kW in P2 (p. 1, row P): within about 6 %.

Differences between the simulator and the instance, for later review:

- The instance uses one HVAC function for all types; the dossier gives type factors 0.89 and 1.48.
- The instance's two-axle load shares are 1/3 and 2/3; P5 gives 0.39 and 0.61.
