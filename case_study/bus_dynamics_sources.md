# Bus dynamics for the simulator: published values of acceleration, deceleration, dwell time and signal timing

Status: done (13 Dec 2026). Project records checked (R0); 15 sources entered (S1-S15), each read in full or in the parts stated in its entry (S1 and S15 in part); SORT values carried by two secondary sources. Open: the primary SORT document, TCQSM Chapter 6 and Kirchner et al. 2014 (section 4); no published share of red was found.

Terms used in this file:

- **SUMO** (Simulation of Urban MObility): the open-source microscopic traffic simulator of the German Aerospace Center (DLR).
- **vClass**: the vehicle class of a SUMO vehicle type; it sets the default parameters of the type.
- **SORT** (Standardised On-Road Test cycles): the bus test cycles of UITP (International Association of Public Transport).
- **Jerk**: the rate of change of acceleration, in m/s³.
- **Dwell time**: the time that a bus stands at a stop.
- **Cycle length** (of a traffic signal): the time of one full sequence of signal phases, in seconds.
- **TCQSM**: the US *Transit Capacity and Quality of Service Manual* (Transportation Research Board). **RiLSA**: the German *Richtlinien für Lichtsignalanlagen* (guidelines for traffic signals, FGSV). **VSS**: the Swiss association of road and transport experts, which issues the Swiss road norms (SN).
- **Fixed-time** signal: a signal with a constant program; **actuated** signal: a signal whose phases react to detected vehicles, for example a bus that registers.

## 1. Values found

Values in g are converted with g = 9.81 m/s². "Peak" = largest value inside one acceleration or braking event; "mean" = mean over the event.

| Parameter | Value | Conditions | Source (reference, page or section) | Evidence basis |
|---|---|---|---|---|
| Acceleration, mean against speed, electric-drive 12 m bus | 0.65 (0-5 km/h), 1.0 (5-10), 1.12 (10-15), 1.14 (15-20), 1.06 (20-25), 0.92 (25-30), 0.80 (30-35), 0.70 (35-40) m/s² | Tokyo, fuel-cell bus (motor drive), starts from bus stops, n = 232, runs reaching ≥ 30 km/h | S9, Fang et al. 2025, Fig. 10a (read from plot) | read in full, figures inspected |
| Acceleration, single traces, electric-drive 12 m bus | 1.3-1.6 m/s² between 7 and 20 km/h | same | S9, Fig. 11a | read in full |
| Acceleration, mean of all acceleration phases, battery-electric 12 m bus | 0.693 m/s² (routes 0.60-0.81) | Hong Kong, BYD K9R, 110 trips, 1 Hz | S10, Ng and Tong 2024, Tables 6c, 7 | read in full |
| Acceleration from a red light, buses | mean 0.58, 90th percentile 0.78, maximum 1.28 m/s² (urban) | Korea, tachograph, 7,414 buses, start below 35 km/h | S7, Lee 2022, Table 10 | read in full |
| Acceleration, peak per event, Zurich buses | mean pulse 1.08 m/s² (0.11 g); most peaks 0.8-1.7; largest 2.1 m/s² | Zurich bus lines, electric and diesel, normal operation, 99 events | S8, Keller and Krašna 2023, p. 5, p. 8, Fig. 2 | read in full |
| Acceleration, peak, city buses in service | mean 2.10, maximum 4.91 m/s² (82 % in 1.5-2.5) | Poland, 25 buses, 7 days, 25 Hz peak per interval | S6, Frej et al. 2023, Table 7 | read in full |
| Acceleration, full throttle 0-50 km/h, 12 m diesel bus | mean peak 2.03 m/s² dry asphalt (largest 2.18); 1.91-2.64 by surface | Solaris Urbino 12, track | S6, Table 4 | read in full |
| Acceleration, SORT test cycles (minimum, mean from standstill) | 1.03 (to 20 km/h), 0.77 (to 30), 0.62 (to 40), 0.57 (to 50), 0.46 (to 60) m/s² | UITP SORT 1-3, editions 2009 and 2014 | S2, TNO 2013, p. 7, Table 1; S3, Milushev 2018, p. 2, Fig. 1 (= SORT 2014, Figs. 9-11) | carried: SORT itself not read (members only) |
| Acceleration, literature band at bus departure | 0.8-2.5 m/s²; jerk up to 15.7 m/s³ | review of four studies | S5, Krašna et al. 2021, Introduction | read in full (carried values) |
| Acceleration, typical average (road design) | 0.8-1.1 m/s² (0.08-0.11 g) | Kühn 2013, carried | S8, p. 8 | carried; Kühn not read |
| Jerk, measured | peak mostly 1-2 m/s³, largest about 3.4 m/s³ | Zurich buses | S8, Fig. 2 | read in full |
| Jerk, comfort limit | 2.94 m/s³ (0.30 g/s) | Hoberock 1976 survey, carried | S4, Powell and Palacín 2015, §3.2, p. 97 | read in full (carried value) |
| Service deceleration, mean of a stop at a bus stop | 0.92-1.19 m/s² (electric-drive bus, 4 drivers); 1.08-1.39 (diesel) | Tokyo, decelerations from ≥ 30 km/h | S9, Fig. 8 | read in full |
| Service deceleration, mean of a stop at a signal | 0.70-0.96 m/s² (electric-drive); 0.89-0.97 (diesel) | same | S9, Fig. 8 | read in full |
| Service deceleration to a red light, buses | mean 0.62, 90th percentile 0.98, maximum 1.57 m/s² (urban) | Korea, 2,637 buses | S7, Table 8 | read in full |
| Service deceleration, mean of all deceleration phases, battery-electric 12 m bus | 0.642 m/s² (routes 0.61-0.72) | Hong Kong | S10, Tables 6c, 7 | read in full |
| Service deceleration, peak per event, Zurich buses | mean pulse 1.28 m/s² (0.13 g); largest 2.7 m/s² | Zurich bus lines | S8, p. 5, p. 8 | read in full |
| Service deceleration, SORT | 0.8 m/s² | all three SORT cycles | S2, Table 1; S3, Fig. 1 | carried (SORT not read) |
| Service deceleration, literature band | 1.2-3.0 m/s² | normal bus braking, review | S5, Introduction | read in full (carried values) |
| Service deceleration, typical (road design) | 1.2-1.5 m/s² (0.12-0.15 g) | Kühn 2013, carried | S8, p. 8 | carried; Kühn not read |
| Emergency deceleration, 12 m city bus | mean peak 7.96 (dry asphalt; largest 8.54), 7.35 (wet asphalt), 7.01 (dry concrete), 5.15 m/s² (wet concrete) | Solaris Urbino 12, from 50 km/h, track | S6, Table 2 | read in full |
| Comfort limit, standing passengers | 1.1-1.5 m/s² (guideline); 0.11-0.15 g (Hoberock) | review, rail-focused | S4, §3.4, p. 99; §3.2, p. 97 | read in full |
| Safety ceiling, free-standing passengers | acceleration < 1.5 m/s²; braking < 1.0 m/s² | young volunteers; lower for the whole population | S5, Discussion | read in full |
| Comfort threshold, bus (Karekla and Fang 2021) | 1.0-1.5 m/s² | gait and balance without handrails | S5, Introduction | carried; Karekla and Fang not read |
| Door open-and-close time | about 4 s (TCQSM default; "half [...] approximately 2 s") | US practice | S11, TCRP RRD 116, p. 2 | read in full; TCQSM itself not read |
| Fixed part of dwell (regression constant) | 9.42 s (traditional), 6.87 s (expanded model) | Vancouver, door-open to door-close, also load terms | S12, Fletcher and El-Geneidy 2013, Table 4 | read in full |
| Stop time in SORT cycles | 20 s per stop (SORT 1, 2); 20/10/10 s (SORT 3); one door set opened and closed at the end of each cycle | test convention | S2, p. 6, p. 7 Table 1 | carried (SORT not read) |
| Signal cycle length, Zurich | about 60 s, about three phases per cycle; public transport usually gets two windows per cycle (one bus per movement every 30 s) | city of Zurich, statement of the expert who designed the Zurich control | S13, Stadtrat Winterthur 2012, pp. 3-4 | read in full |
| Signal cycle length, Winterthur | 72-118 s, usually 80-90 s | city of Winterthur, 2012 | S13, p. 3 | read in full |
| Signal cycle length, Heidelberg (Germany) | 90 or 120 s under heavy traffic; shorter at night | city of Heidelberg | S15, Heidelberg FAQ, question 1 and glossary | read in part (see S15) |
| Signals in Zurich, count and priority | about 6,000 signal heads in about 400 installations, each with its own program; bus and tram priority "weltweit" noted | city of Zurich, 2016 | S14, Stadtrat Zürich 2016, p. 2 | read in full |
| Share of red for an approach | no source read gives it | - | - | - |
| SUMO vClass bus: accel | 1.2 m/s² (footnote: RiLSA 2010) | SUMO default, "convenient" value, Krauss model | S1, "Vehicle Type Parameter Defaults", table "Trucks and Buses" | read in full |
| SUMO vClass bus: decel | 4 m/s² | same | S1 | read in full |
| SUMO vClass bus: emergencyDecel | 7 m/s² | same | S1 | read in full |
| SUMO vClass bus: length; maxSpeed | 12 m; 85 km/h (bus/flexible: 17.9 m, accel 1.2) | same | S1 | read in full |
| SUMO car-following model | Krauss; sigma 0.5; tau 1.0 s (defaults for all classes) | same | S1, "Definition of Vehicles ...", "Available vType Attributes" | read in part (sections named in S1) |
| SUMO fixed-time signal default | cycle 90 s, green split equally (about 31 s per main green at a 4-arm junction) | netconvert default | S1, "Traffic Lights", section "Automatically Generated TLS-Programs" | read in part (sections named in S1) |
| VBZ battery buses: maximum speed | 85 km/h (12CE, 18CE), 80 km/h (lighTram 10 Plug) | VBZ fleet page | R0 (`bus_types_vbz.md`) | project record |

## 2. Source entries

### R0. The project's own records (checked 13 Dec 2026)

- **What was checked.** `case_study/simulation_tools.md` (T1-T10, D1-D9), `bus_types_vbz.md`, `bus_types.md`, `component_battery.md`, `component_tires.md`, `component_inverter.md`, `types_*.md` (grep for acceleration, deceleration, jerk, dwell, SORT, signal), `scoping.tex` (grep for Heide2025, Konzept2025, drive cycle, SORT, acceleration, dwell), the folder `literature/` (file names: seven PDFs on IGBT, capacitor and power-electronics reliability and one on probability inequalities; none on bus driving).
- **Findings.**
  - No record gives a measured or published acceleration, deceleration, jerk, dwell time or signal timing of a bus. The acceleration a = 1.0 m/s² at stops is an assumption in `component_tires.md` (G9, line "Assumed (no source)") and in `component_inverter.md` (grade factor G); `scoping.tex` repeats it as an assumption.
  - Maximum speed of the VBZ battery buses: 85 km/h for the Lion's City 12CE and 18CE, 80 km/h for the HESS lighTram 10 Plug (`bus_types_vbz.md`, entry of the VBZ fleet page, table "Technische Daten").
  - Lengths: 12.20 m (12CE), 18.10 m (18CE), 10.80 m (lighTram 10 Plug) (same table).
  - SORT cycles are named in `component_battery.md` (B6, Göhlich et al. 2018, §3.1): SORT 1 heavy urban 12 km/h, SORT 2 easy urban 18 km/h, SORT 3 suburban 25 km/h. The record gives no acceleration of the SORT phases.
  - T1 of `simulation_tools.md` read the SUMO electric-vehicle pages, not the vehicle-type defaults.
  - D9 of `simulation_tools.md`: 104 signals in a box of about 1.4 km × 1.9 km around Zurich-Oerlikon (OSM); OSM gives no signal timings.

### S1. SUMO documentation: vehicle-type defaults, vehicle types and stops, traffic lights

- **Reference.** Eclipse SUMO documentation, raw Markdown from the SUMO GitHub repository, branch `main`, fetched 13 Dec 2026:
  - "Vehicle Type Parameter Defaults", https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html (`docs/web/docs/Vehicle_Type_Parameter_Defaults.md`);
  - "Definition of Vehicles, Vehicle Types, and Routes", https://sumo.dlr.de/docs/Definition_of_Vehicles%2C_Vehicle_Types%2C_and_Routes.html;
  - "Traffic Lights", https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html.
- **What it is.** The user documentation of SUMO, maintained by its developers (DLR and the Eclipse community). It is documentation of software defaults, not a measurement.
- **Evidence basis.** "Vehicle Type Parameter Defaults": read in full (all tables and footnotes). "Definition of Vehicles ...": read in part, sections "Vehicle Types", "Available vType Attributes", "Car-Following Models" (with "Car-Following Model Parameters" and "Default Krauss Model Description") and "Stops and waypoints" up to "startPos and endPos". "Traffic Lights": read in part, sections "High level Overview" to "Coordinating fixed timings" and the example "Bus prioritization".
- **Findings.**
  - Defaults of vClass `bus` (page "Vehicle Type Parameter Defaults", table "Trucks and Buses", row `bus`): length 12 m, width 2.5 m, height 3.4 m (footnote 3, a BVG document of about 2011 on the Web Archive); mass 12,000 kg; minGap 2.5 m; **accel 1.2 m/s²** (footnote 18: "RiLSA 2010"); **decel 4 m/s²** (footnote 27: a German page on braking distances, unfallaufnahme.info, on the Web Archive); **emergencyDecel 7 m/s²** (no footnote); **maxSpeed 85 km/h** (footnote 3); personCapacity 85; emission class HBEFA4 `UBus_Std_gt15-18t_Euro-VI_A-C`; speedDev 0.1.
  - Subclass `bus/flexible` (articulated bus; table "Recommended subclass settings" of the same section): length 17.9 m, width 2.5 m, height 3.0 m, minGap 2.5 m, accel 1.2 m/s² (RiLSA 2010), personCapacity about 150. Only "an information"; the default of vClass `bus` stays the 12 m row (introduction of the page).
  - The note at the top of the page: `accel` and `decel` "usually do *not* denote the maximum values achievable by the vehicle but rather the convenient values"; they depend on the car-following model, and for a model other than Krauss "you should probably revisit the values".
  - Car-following model (page "Definition of Vehicles ...", table "Available vType Attributes" and section "Car-Following Models"): default `carFollowModel="Krauss"`, a modified Krauß model; `sigma` (driver imperfection) default 0.5; `tau` (desired minimum time headway) default 1.0 s. These two defaults are given for all vehicles; the defaults page lists no bus-specific value for them. Other generic defaults: `startupDelay` 0 s ("not applied after a scheduled `<stop>`"); `boardingDuration` 0.5 s per person.
  - Acceleration over speed: `speedTable` with `maxAccelProfile` and `desAccelProfile` lets the acceleration fall with speed, for all models (section "details on using speedTable"). The EIDM model has `jerkmax` 3.00 m/s³ by default (table "Car-Following Model Parameters"); Krauss has no jerk parameter in that table.
  - Stops (section "Stops and waypoints"): `duration` is the "minimum duration for stopping"; boarding persons extend the stop by `boardingDuration` each; bus stops must be at least 10 m long.
  - Traffic lights (section "Automatically Generated TLS-Programs"): by default every generated signal has a **fixed cycle of 90 s** (option `--tls.cycle.time`); the green time is split equally between the main phases, so at a default 4-arm junction "the green phases usually have a duration of 31s"; each green is followed by yellow (length from the speed of the incoming roads); a protected left-turn phase defaults to 6 s; no all-red phase by default (option `--tls.allred.time`). The osmWebWizard builds *actuated* signals by default, with green phases of 5-50 s.
  - Bus priority: the page shows an example of an actuated signal with a detector for buses that ends a phase early when a bus comes (section "Bus prioritization"); it is an example, not a default.
- **Use for us.** The vClass `bus` defaults are a baseline to compare with: accel 1.2 m/s² is close to the measured service values (see below), decel 4 m/s² is much harder than a comfort stop. A 90 s fixed cycle with equal green split is the SUMO default for signals built by netconvert.

### S2. TNO 2013: SORT test of a battery-electric 12 m bus (report for the Dutch ministry)

- **Reference.** van Goethem, S., Koornneef, G., Spronkmans, S. (2013). *Performance of Battery Electric Buses in Practice: Energy Consumption and Range.* TNO report TNO 2013 R10212, Delft, 5 Feb 2013, 25 pages incl. appendices. Sponsor: Netherlands Ministry of Infrastructure and the Environment. https://publications.tno.nl/publication/105242/OObjzf/TNO-2013-R10212.pdf
- **What it is.** An official research report of TNO (the Netherlands Organisation for Applied Scientific Research) for a ministry; not peer-reviewed. It tested one 12 m battery bus (maker not named) on the RDW test track in Lelystad, 24-25 Nov 2012, with the SORT cycles.
- **Evidence basis.** Read in full (text of all 25 pages; Table 1 on p. 7 checked on the rendered page; the speed-profile figures of Appendices C-D were not inspected as images).
- **Findings.**
  - **SORT cycle specification** (p. 7, Table 1, "source [3]" = "Standardised On-Road Tests Cycles", UITP, 2009). Columns SORT 1 / SORT 2 / SORT 3:
    - rated average speed 12.1 / 18 / 25.3 km/h; stops per km 5.8 / 3.3 / 2.1; stop time 39.7 / 33.4 / 20.1 % of the cycle time;
    - trapeze 1 (constant speed / length): 20/100, 20/100, 30/200 km/h / m; **acceleration 1.03, 1.03, 0.77 m/s²**;
    - trapeze 2: 30/200, 40/220, 50/600; **acceleration 0.77, 0.62, 0.57 m/s²**;
    - trapeze 3: 40/220, 50/600, 60/650; **acceleration 0.62, 0.57, 0.46 m/s²**;
    - **length of stops 20/20/20 s** (SORT 1 and 2) and **20/10/10 s** (SORT 3); total length 520, 920, 1,450 m;
    - **deceleration 0.8 m/s²** in all three cycles.
  - Each acceleration value is tied to the speed of its trapeze: 1.03 m/s² to 20 km/h, 0.77 to 30, 0.62 to 40, 0.57 to 50, 0.46 to 60 km/h. So it falls with the target speed; my reading is that it is the mean acceleration from standstill to that speed (S3 below names it a_min = f(v)).
  - Procedure (p. 6): load of about 50 % of the maximum payload; at the end of each cycle "one door set is completely opened and closed to simulate operation at a bus stop"; auxiliaries off. Speed tolerance: ±1 km/h, and briefly ±3 km/h at the transitions (p. 14, §4.1 item 3). Allowed track gradient at most 1.5 % (p. 14, §4.2 item 2).
  - The tested electric bus could not meet the 50 and 60 km/h targets of SORT 2 and 3 (p. 13, §4.1 item 1c; p. 14, item 3: "limited performance of the bus").
  - Energy at the charger: 1.15, 1.14, 1.15 kWh/km on SORT 1, 2, 3 (p. 11, Table 2).
- **Use for us.** It carries the SORT values (the SORT document itself could not be read, section 4): a standard test of a city bus accelerates at 1.03 m/s² to 20 km/h, 0.62 m/s² to 40 km/h and 0.46 m/s² to 60 km/h, and brakes at 0.8 m/s². SORT is a test cycle that every bus must be able to drive; its values are lower bounds on the acceleration (see S3), not measurements of service driving.

### S3. Milushev and Kirilova-Blagoeva 2018: an accredited E-SORT test, with the SORT 2014 figures

- **Reference.** Milushev, G. S., Kirilova-Blagoeva, K. S. (2018). *Accredited Testing of Energy Consumption of Electrical Vehicles According to E-SORT protocol.* Technical University of Sofia, 6 pages (PDF dated 9 Aug 2018). https://e-university.tu-sofia.bg/ETUS/publikacii/files/9263_G.S.Milushev%2C%20K.S.%20Kirilova%20E-SORT%20TEST.pdf
- **What it is.** A short paper from the Technical University of Sofia on an accredited E-SORT test of a battery bus with a supercapacitor store. The venue and the peer review are not stated in the PDF.
- **Evidence basis.** Read in full (6 pages; the figure on p. 2 inspected as an image at 400 dpi).
- **Findings.**
  - p. 2, Fig. 1, caption "Sort cycles according UITP SORT 2014, source UITP PROJECT SORT [2]" ([2] = UITP Project SORT, *Standardised On-Road Test Cycles*, new edition 2014, legal deposit D/2014/0105/1). The figure reproduces "Figure 9: SORT 1: Heavy Urban", "Figure 10: SORT 2: Easy Urban" and "Figure 11: SORT 3: Easy Suburban" of the SORT document. Each panel states "Acceleration a_min = f(v)" and "**Deceleration b = 0.8 m/s²**", and marks a_min 20 = 1.03, a_min 30 = 0.77, a_min 40 = 0.62, a_min 50 = 0.57, a_min 60 = 0.46 m/s². Average speeds 12.1, 18 and 25.3 km/h; calculated cycle times 154.5, 183.9 and 206.2 s.
  - The subscript "min" says that the acceleration is a minimum that the bus must reach (my reading of the notation; the SORT text that defines it was not read).
  - Test lengths 520, 920 and 1,450 m (p. 3, §4); measured average speeds 11.99, 18.01 and 26.53 km/h (p. 4, Table 1).
- **Use for us.** It confirms the SORT values of S2 from the 2014 edition, independently of TNO, and gives the figure numbers in the SORT document.

### S4. Powell and Palacín 2015: limits on longitudinal acceleration for standing passengers (review and metro measurement)

- **Reference.** Powell, J. P., Palacín, R. (2015). Passenger stability within moving railway vehicles: limits on maximum longitudinal acceleration. *Urban Rail Transit* 1(2), 95-103. DOI 10.1007/s40864-015-0012-y. Open access (CC BY 4.0).
- **What it is.** A peer-reviewed review of the physiology and of the experiments on how much longitudinal acceleration and jerk standing passengers tolerate, plus a measurement on the Tyne and Wear Metro (Newcastle, UK). Rail-focused; the authors state that "bus accelerations are typically higher than vehicles" (§1) and that passenger behaviour in trams "is likely to be more similar to buses than railway vehicles" (§4.1).
- **Evidence basis.** Read in full (9 pages, text, tables and references; figures read from the text layer).
- **Findings.**
  - Hoberock's survey (1976, their ref. 13) suggested "maximum permissible accelerations of **0.11-0.15 g**" (1.08-1.47 m/s²) "as an outline guide, with **jerk limited to 0.30 g/s**" (2.94 m/s³) (§3.2, p. 97).
  - British Railways (curving, lateral): for standing passengers "0.1 g was given the approximate limit that could be attained without discomfort, and around 0.12 g was defined as uncomfortable" (§3.2, p. 96).
  - Hirshfeld (1932, ref. 12), standing passengers on a moving platform: unsupported forward-facing passengers lost balance at an average of 0.13 g; all unsupported standees 0.165 g; 0.23 g with an overhead strap; 0.27 g with a vertical grab rail (§3.2, p. 97).
  - Seated passengers: dislodged at 2.45 m/s² on forward- or backward-facing seats and 1.4 m/s² on side-facing seats (Dorn 1998, ref. 8, after Abernethy et al.; §3.2, p. 97).
  - Muscles react in 0.12-0.13 s; larger balance movements take about 1 s (§3.1, p. 96).
  - Conclusion: "previously suggested guidelines of **1.1 to 1.5 m/s²** are reasonable" (§3.4, p. 99). Table 1 (p. 99): service brakes of British trams 1.15-1.5 m/s², emergency (track) brakes of trams 2.5-3.0 m/s².
  - Metro measurement: quasi-static resultant accelerations "routinely observed approaching **1.4 m/s²**", mostly acceptable; the problem cases "in all cases did involve a high value of jerk", above all the last moment of a stop (§4.4, p. 102).
- **Use for us.** The comfort limit for standing passengers is about 1.1-1.5 m/s² for acceleration and deceleration, with jerk below about 3 m/s³. A service deceleration of a bus above 1.5 m/s² is outside this band.

### S5. Krašna et al. 2021: standing bus passengers under bus-like acceleration and braking pulses

- **Reference.** Krašna, S., Keller, A., Linder, A., Silvano, A. P., Xu, J.-C., Thomson, R., Klug, C. (2021). Human response to longitudinal perturbations of standing passengers on public transport during regular operation. *Frontiers in Bioengineering and Biotechnology* 9, 680883. DOI 10.3389/fbioe.2021.680883. Open access (CC BY), read on PubMed Central (PMC8343014).
- **What it is.** A peer-reviewed volunteer study (24 adults, moving platform, Ljubljana) with a literature review of bus accelerations; one author is from AGU Zürich. EU Horizon 2020 project VIRTUAL.
- **Evidence basis.** Read in full (text, Tables 1-10, references; figures not inspected).
- **Findings.**
  - Literature values (Introduction, paragraph on perturbation profiles): "For normal bus braking, the reported values of deceleration magnitude ranged from **1.2 to 3.0 m/s²**" (Kühn 2013; Kirchner et al. 2014; Schubert et al. 2017). "The acceleration magnitudes for bus departures were reported to be **0.8-2.5 m/s²**, and the jerk magnitude values reported were up to **15.7 m/s³**" (Brooks et al. 1980; Kühn 2013; Kirchner et al. 2014; Schubert et al. 2017). Duration of normal acceleration and braking: 8.4-13.6 s.
  - A bus braking profile has a long rise time; a bus acceleration profile has a sharp initial slope (high jerk) and then a falling acceleration (same paragraph).
  - Karekla and Fang (2021) proposed 1.0-1.5 m/s² as the threshold for comfortable gait and balance without handrails on a bus (same paragraph); the Discussion cites thresholds of 1.0-1.8 m/s² recommended for public transport.
  - Test pulses (Table 1): braking 1.0 m/s² (rise 4.4 s, jerk 0.3 m/s³) and 2.5 m/s² (rise 2.2 s, jerk 1.7 m/s³); acceleration 1.5 m/s² with jerk 5.6 or 11.3 m/s³, and 3.0 m/s² with jerk 5.6 m/s³. They were chosen from the literature and from unpublished in-house measurements of urban buses (section "Test Set-Up").
  - Result: 57 % of the forward-facing volunteers needed a recovery step at the 1.0 m/s² braking pulse (Table 3). The authors suggest "as a starting point, that the peak accelerations of a bus should be **below 1.5 m/s²** during the journey" and "For the braking event, the deceleration should be **below 1.0 m/s²**", for young volunteers; values for the whole population would be lower (Discussion, last paragraph).
- **Use for us.** It gives the band of bus accelerations reported in the literature (0.8-2.5 m/s² at departure, 1.2-3.0 m/s² in normal braking) and a safety-oriented ceiling (1.5 m/s² acceleration, 1.0 m/s² braking) for free-standing passengers. The literature band is carried from the papers it cites, not measured here.

### S6. Frej et al. 2023: longitudinal acceleration of a 12 m city bus on a track and in service (Poland)

- **Reference.** Frej, D., Grabski, P., Jurecki, R. S., Szumska, E. M. (2023). Experimental study on longitudinal acceleration of urban buses and coaches in different road maneuvers. *Sensors* 23(6), 3125. DOI 10.3390/s23063125. Open access (CC BY), read on PubMed Central (PMC10058401).
- **What it is.** A peer-reviewed measurement study (Kielce University of Technology) for a project on driving-style assessment. Track tests with a diesel Solaris Urbino 12 (12.00 m, 224 kW, curb mass 10,900 kg; Table 1) and long-term recording on 25 city buses for 7 days.
- **Evidence basis.** Read in full (text and Tables 1-7; figures not inspected).
- **Findings.**
  - **Emergency braking** from 50 km/h on the track, Solaris Urbino 12 (§3.1, Table 2): mean peak deceleration 7.96 m/s² on dry asphalt (largest 8.54), 7.35 on wet asphalt, 7.01 on dry concrete, 5.15 m/s² on wet concrete.
  - **Full acceleration** from standstill to 50 km/h on the track (§3.2, Table 4): mean peak 2.03 m/s² on dry asphalt (largest 2.18), 1.91 wet asphalt, 2.64 dry concrete, 2.43 m/s² wet concrete.
  - **Service** (§3.3, Tables 6-7; 25 Hz sensor, maximum per archiving interval): peak braking of the city buses mean −2.78 m/s², minimum −6.01 m/s²; the most frequent class was −3.0 to −2.5 m/s² (42 %). Peak acceleration mean 2.10 m/s², maximum 4.91 m/s²; 82 % between 1.5 and 2.5 m/s². These are peak values per interval of a 25 Hz signal, not mean accelerations of a manoeuvre (my reading of the method in §2).
  - Values of other studies cited in §4 (not read): city bus at signals, mean acceleration from a stop 0.62 m/s² (maximum 1.57) and mean braking before signals 0.58 m/s² (maximum 1.28) (Lee 2022, their ref. 45); heavy braking before signals −3.14 m/s², acceleration from signals 1.57 m/s² (Palacio et al. 2009, ref. 44); Amsterdam buses mostly 1-2 m/s² (ref. 46).
- **Use for us.** It gives the emergency deceleration of a 12 m city bus on dry asphalt: about 8 m/s². Peak service accelerations of about 2 m/s² and peak service braking of about 2.8 m/s² are short peaks, above the mean values that a drive cycle should use.

### S7. Lee 2022: acceleration and deceleration of buses at signalized intersections from tachograph data (Korea)

- **Reference.** Lee, J. (2022). Acceleration and deceleration rates in interrupted flow based on empirical digital tachograph data. *Sustainability* 14(18), 11165. DOI 10.3390/su141811165. Open access (CC BY), read as HTML on mdpi.com.
- **What it is.** A peer-reviewed analysis (Korea Institute of Civil Engineering and Building Technology) of one month (April 2018) of 24-hour digital tachograph data of commercial vehicles that stopped at red lights at 77 signalized intersections (speed limits 50-80 km/h, flat). "Bus" is the vehicle-type code of the tachograph; the paper does not separate city buses from other buses.
- **Evidence basis.** Read in full (text and Tables 1-12, the tables extracted from the HTML; figures not inspected).
- **Findings.**
  - Bus deceleration when stopping at a red light (§4.2, Table 8): all areas, 6,968 buses: **mean 0.63 m/s²**, maximum 1.76, 90th percentile 1.04 m/s². Urban (2,637 buses): **mean 0.62 m/s²**, maximum 1.57, 90th percentile **0.98 m/s²**. Taxis: mean 0.99, 90th percentile 1.41 m/s².
  - Bus acceleration from a red light (§4.3, Table 10; initial speed below 35 km/h): all areas, 12,594 buses: **mean 0.61 m/s²**, maximum 1.30, 90th percentile 0.82 m/s². Urban (7,414 buses): **mean 0.58 m/s²**, maximum 1.28, 90th percentile **0.78 m/s²**.
  - Speed is recorded in steps of 1 km/h, so the acceleration error is about 0.28 m/s² (§4.1). The paper does not say whether a vehicle's rate is the mean over the manoeuvre or a peak value.
  - Korean design guidance takes a comfortable deceleration of 1.96 m/s² (0.2 g) (§2.1).
- **Discrepancy found.** Frej et al. 2023 (S6, §4) cite this paper as "average value of acceleration of a city bus when starting from a stop before traffic lights was 0.62 m/s², and the maximum value was 1.57 m/s²", and deceleration 0.58 / 1.28 m/s². In Lee's Tables 8 and 10 the pairs are the other way round: 0.62 / 1.57 is the urban deceleration, 0.58 / 1.28 the urban acceleration. The values above are taken from Lee's tables.
- **Use for us.** Service values of buses at signals, from a large sample: mean acceleration about 0.6 m/s² (90 % of buses below 0.8) and mean braking about 0.6 m/s² (90 % below 1.0). These are lower than the SORT minimum of 1.03 m/s² to 20 km/h; buses at signals often start behind other vehicles (my reading).

### S8. Keller and Krašna 2023: acceleration pulses measured on Zurich buses in normal operation

- **Reference.** Keller, A., Krašna, S. (2023). Accelerations of public transport vehicles: a method to derive representative generic pulses for passenger safety testing. *Frontiers in Future Transportation* 4, 931780. DOI 10.3389/ffutr.2023.931780. Open access (CC BY).
- **What it is.** A peer-reviewed method paper (AGU Zürich and University of Ljubljana, project VIRTUAL) that splits measured acceleration series into acceleration and deceleration events. Its data: **several bus lines of the Zurich public transport network, normal operation**, electric and diesel buses; a phone (Samsung Galaxy S5) sampled at 50 Hz; 6 time series ("Measurements and data", p. 5). The lines, the bus types and whether "electric" means trolleybus or battery bus are not stated. Data and scripts on the OpenVT platform (https://openvt.eu/Acceleration_tools/Bus_data_and_tools).
- **Evidence basis.** Read in full (12 pages; Figure 2 on p. 6 inspected as an image; the supplementary material was not read).
- **Findings.**
  - 99 acceleration events with peak magnitudes **up to 0.215 g (2.1 m/s²)**; 96 deceleration events **up to 0.279 g (2.7 m/s²)** (one event of 0.7 g was a handling error and was removed) ("Results", p. 5).
  - Figure 2 (p. 6), histograms of peak values: most acceleration peaks between about 0.08 and 0.17 g (0.8-1.7 m/s²); most deceleration peaks between about 0.05 and 0.17 g (0.5-1.7 m/s²). Durations: most acceleration events 2-20 s, most deceleration events below 20 s. Peak jerk (with respect to time, as the text states for these histograms, p. 4): acceleration mostly 0.1-0.2 g/s (1-2 m/s³), deceleration 0.05-0.2 g/s, largest about 0.35 g/s (3.4 m/s³). Values read from the bars, ±0.01 g.
  - Mean pulses (Discussion, p. 8): average magnitude **0.11 g (1.08 m/s²) for acceleration and 0.13 g (1.28 m/s²) for deceleration**; the peak comes at the start of an acceleration and at the end of a deceleration. Peak jerk of the mean pulses 1.0 g/s (acceleration) and 1.5 g/s (deceleration); the text also says (p. 4) that the jerk of the mean pulses is "with respect to normalised time", so these two values are not jerks in m/s³ (my reading of a contradiction in the paper).
  - Typical values carried from Kühn (2013, *Fundamentals of road design*, not read): **0.08-0.11 g (0.8-1.1 m/s²) average acceleration and 0.12-0.15 g (1.2-1.5 m/s²) deceleration** (p. 8).
- **Use for us.** The only source found with measured accelerations of Zurich buses. Peak service acceleration about 1.1 m/s² on average (up to 2.1), peak service braking about 1.3 m/s² on average (up to 2.7), jerk mostly 1-2 m/s³.

### S9. Fang, Yang, Kamiya 2025: acceleration against speed of an electric-drive and a diesel city bus in service (Tokyo)

- **Reference.** Fang, Y., Yang, W.-H., Kamiya, Y. (2025). A passive experiment on route bus speed change patterns to clarify electrification benefits. *World Electric Vehicle Journal* 16(3), 178. DOI 10.3390/wevj16030178. Open access (CC BY), read as HTML on mdpi.com, with the figure images.
- **What it is.** A peer-reviewed field study (Waseda University; EVS37 special issue). High-precision GPS speed on the Toei Bus line To 05-2 in Tokyo (17 km round trip), December 2021: a Toyota fuel-cell bus SORA (226 kW, 670 Nm motor, fixed gear, 79 places; drivers A-D) and a diesel Mitsubishi Fuso MP38FK (199 kW, six-speed automatic; drivers E-H) (§2, Table 1). The fuel-cell bus has an electric motor drive like a battery bus; it is not a battery bus. Only starts and stops of runs of at least 100 m that reach at least 30 km/h are kept (§3.1, Tables 2-3).
- **Evidence basis.** Read in full (text and Tables 1-3); Figures 7, 8, 10, 11 and 12 inspected as images; values below are read from the plots, ±0.03 m/s².
- **Findings.**
  - **Mean acceleration against speed**, electric-drive bus, starts from bus stops (Figure 10a, n = 232): about 0.65 m/s² at 0-5 km/h, 1.0 at 5-10, 1.12 at 10-15, **1.14 at 15-20 (the peak)**, 1.06 at 20-25, 0.92 at 25-30, 0.80 at 30-35, **0.70 m/s² at 35-40 km/h**. The diesel bus is the same up to 20 km/h and lower above (0.53 m/s² at 35-40 km/h).
  - Speed-band means (Figure 12a, starts from bus stops, electric-drive bus): about 0.78 (0-10 km/h), 1.13 (10-20), 0.98 (20-30), 0.68 m/s² (30-40). The spread between drivers is largest at 30-40 km/h (ratio of largest to smallest driver mean 2.0).
  - Single acceleration traces (Figure 11a): the electric-drive bus reaches 1.3-1.6 m/s² between 7 and 20 km/h; jerk at the start up to about 1 m/s³ (Figure 11b).
  - **Mean deceleration of a stop** (Figure 8; mean over the deceleration section, per stop): at bus stops, electric-drive bus drivers A-D 0.94, 1.11, 0.92, 1.19 m/s² (standard deviations 0.16-0.25); diesel drivers E-H 1.39, 1.08, 1.14, 1.14 m/s². At signals: A-D 0.70, 0.90, 0.72, 0.96; E-H 0.97, 0.92, 0.96, 0.89 m/s².
  - Deceleration against speed (Figure 7): at bus stops the deceleration grows as the bus slows, to about 1.1-1.5 m/s² at 5-15 km/h, and falls in the last seconds before the stop; it is stronger at bus stops than at signals (§3.3).
  - No difference between the two buses in deceleration to bus stops (§4.4, Figure 14).
- **Use for us.** It gives an acceleration curve a(v) of an electric-drive 12 m city bus in service: about 1.1 m/s² up to 25 km/h, falling to 0.7 m/s² at 40 km/h. Mean deceleration into a bus stop about 1.0-1.2 m/s², into a signal about 0.7-1.0 m/s².

### S10. Ng and Tong 2024: second-by-second driving of battery-electric 12 m buses in Hong Kong

- **Reference.** Ng, K.-W., Tong, H.-Y. (2024). Comparisons of driving characteristics between electric and diesel-powered bus operations along identical bus routes. *Sustainability* 16(12), 4950. DOI 10.3390/su16124950. Open access (CC BY); PDF from the Aston University repository.
- **What it is.** A peer-reviewed field study (Aston University). 1 Hz GPS speed of 110 trips of **battery-electric BYD K9R** (11.6 m single-deck, 19,000 kg gross, 150 kW, 550 Nm, LFP 324 kWh; Table 3) and 25 trips of diesel Alexander Dennis Enviro500 (a double-deck bus, 11.3 m × 4.1 m high) on four Hong Kong routes, January-June 2021, normal service, drivers not informed (§4, Tables 2-4).
- **Evidence basis.** Read in full (22 pages of text and Tables 1-8; Tables 3 and 6 checked on the rendered pages; the SAPD, VSP and radar figures were not inspected).
- **Findings.**
  - Battery-electric buses, all trips (Table 6c, row "Mean"): **average acceleration of all acceleration phases a = 0.693 m/s²**, **average deceleration of all deceleration phases d = 0.642 m/s²**, RMS acceleration 0.895 m/s²; idle 32.5 % of the time, accelerating 28.2 %, decelerating 30.2 %, cruising 8.2 %; average speed 14.9 km/h (21.4 km/h without idling).
  - Per route, battery-electric (Table 7): a between 0.60 and 0.81 m/s², d between 0.61 and 0.72 m/s²; the fastest route (S65, 25.8 km/h) has the lowest a (0.60 m/s²).
  - Acceleration "mainly fluctuates within ±2 m/s²" (§6.2.2); about 35-40 % of the time is spent at 0-5 km/h (same section).
  - The diesel double-deck buses have almost the same means (a = 0.687, d = 0.646 m/s²; Table 6b).
- **Use for us.** Means over every second of acceleration or braking of battery-electric 12 m buses in dense city service: about 0.7 m/s² accelerating and 0.65 m/s² braking. They include the gentle phases (creeping, adjusting speed), so they are lower than the mean of a full start from a stop (S9: about 1.1 m/s² below 25 km/h).

### S11. TCRP Research Results Digest 116 (2026): recent research on bus dwell time

- **Reference.** Bunker, J. (2026). *Recent Research on Bus Dwell Time Factors.* TCRP Research Results Digest 116, Transit Cooperative Research Program, Transportation Research Board, June 2026, 8 pages. ISBN 978-0-309-60660-8. https://nap.nationalacademies.org/resource/29448/9780309606608_508.pdf
- **What it is.** An official digest of the US Transit Cooperative Research Program, written for the 4th edition of the Transit Capacity and Quality of Service Manual (TCQSM; TCRP Research Report 262). It reviews dwell-time research after the TCQSM 3rd edition (2013).
- **Evidence basis.** Read in full (8 pages).
- **Findings.**
  - Definition (Introduction, p. 1): dwell time is "time a bus spends serving passenger movements, including time required to open and close bus doors and boarding lost time".
  - Door time (p. 2, section "Pittsburgh, PA"): if a recorded dwell starts and ends at the start of door opening and door closing, "half of the door open-and-close time (approximately 2 s, based on TCQSM defaults)" is inside it. So the TCQSM default door open-and-close time is about 4 s (my reading of this sentence; the TCQSM exhibit itself was not read, see section 4).
  - Pittsburgh dwell model (same section): constant 4.8 s, attributed by its authors to boarding lost time, possibly including part of the door time.
  - TCQSM default passenger service times (p. 5, "Passenger Service Times"): 1.75 s per boarding passenger without fare payment, 2.75 s with smart-card check-in, per door channel; 0.5 s per passenger is added when standees are present (p. 6).
- **Use for us.** A minimum dwell without passengers is the door cycle: about 4 s by the TCQSM default as this digest states it.

### S12. Fletcher and El-Geneidy 2013: dwell time of buses in Vancouver from manual counts

- **Reference.** Fletcher, G., El-Geneidy, A. (2013). Effects of fare payment types and crowding on dwell time: fine-grained analysis. *Transportation Research Record* 2351, 124-132. DOI 10.3141/2351-14. Author copy from McGill University (https://tram.mcgill.ca/Research/Publications/Translink_Dwell_Analysis.pdf).
- **What it is.** A peer-reviewed study (McGill University, with TransLink). Manual counts at every door on 1,764 dwells of three Vancouver routes (two trolleybus routes, one articulated express route), April-May 2012, peak hours (sections "Methodologies", "Data Cleaning").
- **Evidence basis.** Read in full (9 pages, text and Tables 1-6; figures read from the text layer).
- **Findings.**
  - Dwell model of the TCQSM (p. 124): t_d = P_a t_a + P_b t_b + t_oc + t_unexp + f_rl, with t_oc the door opening and closing time.
  - Regression of the longest door-open time at any door (Table 4): constant **9.42 s** (traditional model, R² 0.58) and **6.87 s** (expanded model, R² 0.86). The authors call the constant "door open and close time" (p. 130). Both models also contain load terms (−0.181 and −0.062 s per % of occupied capacity, plus a square term), so the constant is not the dwell of an empty stop at a typical load (my reading).
  - Service times (Table 4, expanded model): 2.2 s per boarding with a pass shown, 3.0 s magnetic ticket, 4.2 s cash; 0.5-1.3 s per alighting passenger, depending on the door; a wheelchair ramp event adds 38.4 s.
  - Modelled dwells on the express route (Table 6): 21.5 s with 13 passengers and 34.1 s with 36 passengers at 30 % occupancy.
- **Use for us.** It shows the order of the fixed part of a dwell measured door-open to door-close, 7-9 s, which includes more than the door cycle. It is not a minimum dwell.

### S13. City council of Winterthur 2012: answer on bus priority at signals, with the Zurich model

- **Reference.** Stadtrat Winterthur (2012). *Beantwortung der Interpellation betreffend Verkehrslenkung bzw. Lichtsignalsteuerung an Knoten unter dem Gesichtspunkt der Buspriorisierung* (answer to the interpellation on traffic control and signal control at junctions from the point of view of bus priority). GGR-Nr. 2011/109, 11 Apr 2012, 7 pages. https://parlament.winterthur.ch/_doc/3453899. In German.
- **What it is.** The official answer of the Winterthur city government to its parliament. The answer was prepared with "jener externe Fachexperte [...], welcher zusammen mit der Dienstabteilung Verkehr der Stadt Zürich die dortigen LSA-Steuerungen entwickelt hat" (the external expert who developed the signal control of Zurich with the Zurich traffic department) (p. 2). LSA = *Lichtsignalanlage*, traffic-signal installation.
- **Evidence basis.** Read in full (7 pages).
- **Findings.**
  - **Zurich cycle length**: "Die Zyklen (Umlaufzeiten) der Kreuzungen in Zürich sind kurz (typischerweise um die 60 Sekunden), um häufig auf den ÖV eingehen zu können" (the cycles of the Zurich junctions are short, typically about 60 s, so that they can serve public transport often) (p. 3). The two Zurich networks run "mit einem kurzen Takt von rund 60 Sekunden" (p. 4).
  - **Winterthur**: cycles between 72 and 118 s, usually 80-90 s, because longer cycles lose less time to yellow and red (p. 3).
  - Zurich keeps cycles short by limiting a junction to "in der Regel maximal drei Fahrbeziehungen, inkl. der Bus-Beziehungen. Dadurch zerfällt ein Umlauf in nur drei Phasen" (as a rule at most three movements, bus movements included, so that a cycle has only three phases) (p. 3).
  - **Zurich bus priority**: Zurich runs two logical control networks, one for public transport and one for private traffic (p. 3). "Für den ÖV werden in Zürich pro Umlauf meistens zwei Zeitfenster vorgesehen, was pro 30 Sekunden die Behandlung eines Busses auf jeder Fahrbeziehung ermöglicht" (in Zurich, public transport usually gets two time windows per cycle, so a bus can be served on each movement every 30 s) (p. 4). Bus timetables are matched to the junctions (p. 4).
  - Zurich stops lie before the junction wherever possible (near-side stops), so the bus waits for the signal while passengers board (p. 4).
  - The historic Zurich programme "Züri Linie 1990" aimed at "Wartezeit 0 für den ÖV an allen Kreuzungen" (zero waiting time for public transport at all junctions) (interpellation text, p. 1); the answer states that even in Zurich zero waiting time for all public-transport vehicles is not physically possible (p. 6).
  - Each bus intervention costs other traffic 4-6 s of yellow and red-yellow (p. 6).
- **Use for us.** Zurich signals: cycle about 60 s, about three phases per cycle, bus priority with two bus windows per cycle, so a bus waits at most about 30 s for its window (my reading of p. 4). A fixed-time model with a 90 s cycle (the SUMO default, S1) is too long for Zurich.

### S14. City council of Zurich 2016: answer on signal control at public-transport stops

- **Reference.** Stadtrat von Zürich (2016). *Auszug aus dem Protokoll vom 6. April 2016, Nr. 273: Schriftliche Anfrage [...] betreffend Steuerung der Lichtsignalanlagen für Fussgängerinnen und Fussgänger im Haltestellenbereich des öffentlichen Verkehrs* (minutes of the city council, item 273: written question on signal control for pedestrians at public-transport stops). 4 pages. https://www.stadt-zuerich.ch/dam/web/de/politik-verwaltung/politik-recht/stadtratsbeschluesse/2016/Apr/StZH_STRB_2016_0273.pdf. In German.
- **What it is.** The official answer of the Zurich city government (police department, which includes the traffic department, *Dienstabteilung Verkehr*) to a written question of the city parliament.
- **Evidence basis.** Read in full (4 pages).
- **Findings.**
  - "Auf dem Gebiet der Stadt Zürich stehen rund 6000 Ampeln, die zu rund 400 Lichtsignalanlagen zusammengefasst sind. Jede dieser Lichtsignalanlagen verfügt über ein spezifisches Steuerprogramm" (about 6,000 signal heads in about 400 signal installations, each with its own control program) (p. 2, answer to question 1).
  - "Die Priorisierung von Bus und Tram [...] geniessen ein besonderes Gewicht. Die Verkehrssteuerung der Stadt Zürich findet bezüglich der öV-Priorisierung weltweit Beachtung" (bus and tram priority has special weight; Zurich's traffic control receives worldwide attention for public-transport priority) (p. 2).
  - Programs can differ between peak and off-peak hours; at many junctions the current traffic load influences the control; buses and trams register at the signals ("Tram-/Busanmeldung") (pp. 1-2, answer to questions 2-4).
  - The document gives no cycle lengths or green times.
- **Use for us.** It confirms from the city itself that Zurich signals give priority to buses and are traffic-actuated, not fixed-time. A fixed-time model is an approximation for Zurich.

### S15. City of Heidelberg: questions and answers of the traffic-signal officer

- **Reference.** Stadt Heidelberg, Amt für Mobilität. *FAQ Ampelbeauftragter* (questions to the traffic-signal officer). https://www.heidelberg.de/,Lde/HD/Leben/faq+ampelbeauftragter.html, fetched 13 Dec 2026. In German.
- **What it is.** The official web page of a German city's traffic department; not dated on the page.
- **Evidence basis.** Read in part: questions 1-10 and the glossary at the end (entries "ÖPNV-Beschleunigung", "Grüne-Welle", "Verkehrsabhängige Ampelschaltung", "Umlaufzeit"); questions 11-22, on pedestrian, blind and cyclist signals, were searched for cycle and bus terms only.
- **Findings.**
  - Under heavy traffic a program "welches eine hohe Umlaufzeit (90 oder 120 Sekunden) hat" (with a long cycle, 90 or 120 s) runs; at night programs with short cycles run (question 1; glossary "Umlaufzeit").
  - Trams and buses have priority over all others at many signals; they register early, and the crossing flows get red; "Der ÖPNV ist in der Regel immer bevorrechtigt" (public transport has priority as a rule) (questions 1 and 4).
  - "Fast alle Ampeln im Heidelberger Stadtgebiet reagieren verkehrsabhängig" (almost all signals are traffic-actuated) (glossary).
- **Use for us.** A second European city where bus priority is the rule and cycles under heavy traffic are 90-120 s, longer than in Zurich (S13).

## 3. Recommended values for the simulator (my reading)

This section is my reading of the sources above, not a published recommendation. "Own drive cycle" means the speed profile built by our code; "SUMO" means the attribute of the vehicle type.

| Parameter | Recommended value | Reason |
|---|---|---|
| Service acceleration, 12 m battery bus (own drive cycle) | speed-dependent: 1.1 m/s² from 0 to 25 km/h, falling linearly to 0.7 m/s² at 40 km/h and 0.5 m/s² at 50 km/h | measured a(v) of an electric-drive 12 m bus in service (S9, Fig. 10a); the value at 50 km/h is my extrapolation. It lies above the SORT minimum (S2, S3: 1.03 to 20 km/h, 0.62 to 40) and inside the comfort band (S4: 1.1-1.5); the Zurich mean pulse is 1.08 m/s² (S8) |
| Same, SUMO | `accel="1.1"` with `speedTable="0 6.94 11.11 13.89"` and `desAccelProfile="1.1 1.1 0.7 0.5"` | same curve; `desAccelProfile` exists for all car-following models (S1). SUMO's default 1.2 (S1) is close |
| Maximum acceleration, 12 m bus (physical limit) | 2.0 m/s² | full-throttle track tests 2.0-2.6 m/s² (S6, diesel); largest Zurich service peak 2.1 m/s² (S8). No battery-bus track value was found |
| Acceleration, 18 m articulated bus | same curve as the 12 m bus | no source read gives a separate value; SUMO uses 1.2 m/s² for both (S1, `bus/flexible`) |
| Jerk | 1.5 m/s³ (ramp of acceleration and braking), never above 3 m/s³ | Zurich peaks mostly 1-2 m/s³ (S8); comfort limit 2.94 m/s³ (S4); SUMO EIDM default `jerkmax` 3 (S1) |
| Service deceleration into a bus stop (own drive cycle) | 1.0 m/s², mean of the stop | electric-drive bus 0.92-1.19 m/s² (S9, Fig. 8); safety ceiling 1.0 m/s² (S5); urban buses 90th percentile 0.98 m/s² (S7) |
| Service deceleration into a red signal (own drive cycle) | 0.8 m/s² | 0.70-0.96 m/s² (S9); SORT 0.8 m/s² (S2, S3); urban mean 0.62 m/s² (S7) |
| Same, SUMO `decel` | 1.3 m/s² | `decel` is the comfortable braking that SUMO plans with, not the mean of a stop (S1 note); 1.3 m/s² is the Zurich mean braking pulse (S8) and lies in the comfort band (S4). The default 4 m/s² (S1) is about four times the measured service braking |
| Emergency deceleration (SUMO `emergencyDecel`) | 7 m/s² | track tests of a 12 m bus: 7.0-8.0 m/s² dry, 5.2 m/s² wet concrete (S6); equals the SUMO default (S1) |
| Comfort limit for standing passengers (check of the generated cycles) | 1.5 m/s² for acceleration and braking | upper end of the guideline 1.1-1.5 m/s² (S4) and the ceiling for acceleration in S5 |
| Minimum dwell (doors open and close, no passengers) | 4 s | TCQSM default door open-and-close time as stated by TCRP (S11). The simulator takes dwell times from the measured data (D5, D6 of `simulation_tools.md`); 4 s is only the floor |
| Signal cycle length (Zurich) | 60 s | statement on the Zurich model (S13, pp. 3-4); SUMO option `--tls.cycle.time 60` instead of the default 90 s (S1) |
| Share of red for a bus approach | 50 % (30 s red in a 60 s cycle); with Zurich priority a bus waits at most about 30 s | my assumption: no source read gives a share of red. 50 % is SUMO's equal split of two main phases (S1); the 30 s bound comes from the two bus windows per cycle (S13, p. 4). Zurich signals are actuated with bus priority (S13, S14), so fixed-time signals overstate bus waiting; the measured running times (D5, D6) already contain the real signal delay |
| SUMO vehicle type for the VBZ 12CE | `vClass="bus"`, `length="12.2"`, `maxSpeed="23.6"` (85 km/h), car-following Krauss with the defaults `sigma="0.5"`, `tau="1.0"` | length and maximum speed from the VBZ fleet page (R0); no source read gives bus-specific values of `sigma` and `tau` |
| SUMO vehicle type for the VBZ 18CE | as the 12CE with `length="18.1"` | VBZ fleet page (R0) |

## 4. Could not read

Attempts made on 13 Dec 2026. Nothing was bought.

| Item | Reason | Why it looks worthwhile |
|---|---|---|
| UITP, *SORT: Standardised On-Road Test Cycles* (2009; new edition 2014, legal deposit D/2014/0105/1) and the E-SORT addendum for electric buses (2017, D/2017/0105/9); https://uitp.org/publications/uitp-sort-e-sort-brochures | "Members only" on the UITP page | the primary definition of the SORT phases, of a_min = f(v), of the stop times and of the speed tolerances. Its values are carried here by S2 (TNO, official report, Table 1 with source) and S3 (reproduction of SORT 2014, Figs. 9-11) |
| TCQSM 3rd edition, Chapter 6 "Bus Transit Capacity" (TCRP Report 165, 2013); https://onlinepubs.trb.org/onlinepubs/tcrp/tcrp_rpt_165ch-06.pdf and https://nap.nationalacademies.org/read/24766/chapter/7 | onlinepubs.trb.org: connection reset (curl, PowerShell and the fetch tool); NAP reader: HTTP 403 | the default door open-and-close time and the clearance time with their exhibit numbers; here only the TCRP digest's statement "approximately 2 s" for half of it (S11) |
| Kirchner, M., Schubert, P., Haas, C. T. (2014). Characterisation of real-world bus acceleration and deceleration signals. *Journal of Signal and Information Processing* 5, 8-13. DOI 10.4236/jsip.2014.51002 | scirp.org: time-out and "socket hang up"; the copy on typeset.io: HTTP 403 | measured accelerations of buses starting from and approaching stops in Frankfurt; cited by S5 and S8 as a main source of bus pulse shapes |
| Swiss VSS norms on traffic signals (SN 640 8xx series) and the German RiLSA 2010/2015 (FGSV) | not open access; not bought, as instructed | standard cycle lengths, intergreen times and green splits; RiLSA 2010 is the source of SUMO's bus `accel` 1.2 m/s² (S1, footnote 18) |
| Stadt Zürich, Dienstabteilung Verkehr, brochure `dav_broschuere_final.pdf` | HTTP 404 (dead link) | possibly cycle lengths and priority rules of Zurich from the city itself |
| Works carried, not opened: Hoberock 1976/1977 (via S4); Kühn 2013, *Fundamentals of road design* (via S5, S8); Karekla and Fang 2021, *Safety Science* 133 (via S5); Schubert et al. 2017, *Journal of Transport & Health* 4 (via S5, S8); Palacio et al. 2009 and Lee 2022 as cited by S6 (Lee was then read, S7) | not attempted within this task | primary values of the comfort limits and of bus braking in service |

**Checked and not used.** Kozłowski et al. 2025, *Energies* 18(19), 5107 (SORT runs of electric buses): the text states no acceleration values in m/s² (checked by search of the full text; not read in full). Berlin Senate page "Sicherheit hat Vorrang" (read in full): only the statement that a two-way green wave at 50 km/h with a 60 s cycle needs signals about 400 m apart; no cycle lengths of Berlin signals.
