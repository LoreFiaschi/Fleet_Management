# Two types of traction battery for battery-electric city buses in Zurich

Status: done (11 Dec 2026). Sections 1-5 filled: 8 source entries read here (T1-T8; T1 groups seven
code files, T3 four MAN documents, T4 four HESS documents), carried entries from `component_battery.md`
and `bus_types.md`. Next, if more work is wanted: the items of section 5, first the HESS chemistry and
the LFP test data (Gasper et al. 2023).

Scope: two battery types for the case study, each with the parameters of the battery model of
`scoping.tex`, subsubsection "Component models" (label `sec:cs_components`), and its table
"Parameters of the three component models" (label `tab:cs_parameters`). The model: damage
D = 1 - SOH, threshold τ = 0.20, Gamma family with one rate β, mean increment per period
μ = t_k c_cal + k_EFC L e_j / E_nom, repair by ARD∞ with ρ = k/n, replacement by a new pack.

The single type of the existing dossier `case_study/component_battery.md` (cited here as "CB", with
its entries B1-B12 and C1-C8 as "CB B1" and so on) is not repeated. This dossier adds what that
dossier lacks: the split by chemistry, the dependence on temperature and SOC, and the values per type.

## Terms used

- **BEB**: battery-electric bus.
- **SOH**: state of health, the remaining capacity over the initial capacity.
- **SOC**: state of charge, the charge held over the capacity.
- **EOL**: end of life, the SOH at which the battery is replaced.
- **EFC**: equivalent full cycle, the charge throughput divided by the nominal capacity.
- **DOD**: depth of discharge, the SOC swing of one cycle.
- **C-rate**: the current over the capacity; 1C empties a full battery in one hour.
- **NMC**: lithium nickel manganese cobalt oxide, a cathode material.
- **LFP**: lithium iron phosphate, a cathode material.
- **LTO**: lithium titanate, an anode material.
- **NCA**: lithium nickel cobalt aluminium oxide, a cathode material.
- **CV**: coefficient of variation, the standard deviation over the mean.
- **ARD∞**: the repair law of the library that multiplies the damage by 1 - ρ.
- **c_cal**: calendar fade per day; **k_EFC**: cycle fade per EFC; **E_nom**: nominal energy.
- **C_R**: repair cost per unit of fade removed; **C_rep**: replacement cost.
- **BLAST-Lite**: NREL's open-source Python package of battery life models (Battery Lifetime
  Analysis and Simulation Toolsuite, light version). **NREL**: US National Renewable Energy
  Laboratory.
- **Marginal rate**: the derivative of a power-law fade curve at a given age or throughput.

Evidence basis per source: F = read in full here; P = read in part here (pages named);
CB = carried from `component_battery.md` with the basis stated there; V = carried from
`bus_types.md` with the basis stated there; M = my computation or my choice from cited inputs.

## 1. The two types

**Recommendation: type N = NMC and type L = LFP.**

- **Type N, NMC (lithium nickel manganese cobalt oxide) on graphite.** Reference buses: MAN Lion's City
  12 E / 18 E (VBZ garages) and Mercedes-Benz eCitaro / eCitaro G (VBG, lines 759 and 768).
- **Type L, LFP (lithium iron phosphate) on graphite.** Reference: the LFP packs offered in Europe by
  BYD (Blade Battery, T5), Volvo (flat pack, T6), and as a replacement battery by Solaris (T7a).

Chemistry checks asked for:

| Bus | Chemistry | Source | Evidence |
|---|---|---|---|
| MAN Lion's City 12 E / 18 E, first generation (VBZ buses of 2022) | NMC, "from the Group's modular kit" (stated for the 18 E; for its packs MAN calls NMC "the means of choice", T3b p. 2) | T3a, T3b | F |
| MAN Lion's City E from model year 2025 | NMC, MAN packs from Nuremberg | T3c p. 1, T3d; `bus_types.md` V2 p. 20 | F |
| HESS lighTram (19 DC for VBZ line 83; 25 DC; 25 OPP) | **not confirmed**: no chemistry in the four documents read | T4 | F |
| Mercedes-Benz eCitaro, all generations to NMC4 (2026) | NMC; no document read names an LFP eCitaro | CB B1 | CB (F there) |

Is another pair better supported?

- **For the fleet in service in Zurich, yes: two NMC uses.** Both Zurich operators run NMC buses (MAN at
  VBZ, eCitaro at VBG). No Swiss type approval exists for BYD, Ebusco or Yutong buses (`bus_types.md`
  V4); BYD buses are LFP (T5b). Whether the two Volvo approvals carry LFP packs is not known. An NMC
  pair would be "NMC, depot charging, wide DOD" (MAN 12 E / 18 E: DOD 65-90 %, T3d) and "NMC,
  opportunity charging, narrow DOD" (eCitaro of line 759; a window of about 40 % for opportunity
  charging, CB B6 §2.4).
- **For the model, NMC against LFP is better.** The two NMC uses differ only through the DOD, which the
  type-N cycle fade already carries (section 4: 2.5e-5 per EFC at DOD 0.4, 3.6e-5 at DOD 0.6). NMC and
  LFP differ in four inputs of the model: the calendar fade (median 2.3e-5 against 1.0e-5 per day, T1),
  the DOD effect (strong against nearly none, T1), the pack price (LFP about 0.6 times NMC, CB B11, CB
  B6, T8) and the repair unit (modules against cell-to-pack, T3, T5). Both chemistries are offered to
  European operators, also as replacement batteries (T7a).
- **So:** use N and L as the two types; give type N the DOD of its charging regime. Type L stands for a
  procurement or replacement option, not for a bus in Zurich service (my recommendation).

## 2. Source entries

Downloads: 22 files, read in the session of 11 Dec 2026 and not kept in the repository (one folder per
download, `dl01`-`dl22`). Scripts: `case_study/scripts/battery/blast_types.py` (fade numbers of the BLAST-Lite
models) and `case_study/scripts/battery/type_checks.py` (the checks of section 4). Nothing downloaded was
executed.

### T1. NREL BLAST-Lite: fade models of large-format LFP and NMC cells (code, read 11 Dec 2026)

- **Reference.** National Renewable Energy Laboratory (NREL), *BLAST-Lite*, open-source Python package,
  GitHub repository NREL/BLAST-Lite, now served as NatLabRockies/BLAST-Lite, branch `main`, folder
  `blast/models/` (last commit to the folder 2 Nov 2026). Files read:
  - T1a. `lfp_gr_250AhPrismatic_2019.py`: large prismatic LFP/graphite cell, more than 250 Ah, "high
    energy density cell, low power", from a large manufacturer (the cell of CB B8a).
  - T1b. `nmc_gr_75Ah_A_2019.py`: large pouch NMC/graphite cell "NMC-Gr A", about 75 Ah,
    "relatively high power, suitable for fast charging".
  - T1c. `nmc_gr_50Ah_B1_2020.py` and T1d. `nmc_gr_50Ah_B2_2020.py`: large pouch NMC/graphite cells,
    about 50 Ah, from a large manufacturer.
  - T1e. `nmc622_gr_DENSO50Ah_2021.py`: NMC622/graphite electric-vehicle cell of DENSO, 50 Ah, "replicated
    as reported" from Smith et al., J. Electrochem. Soc. 168 (2021) 100530.
  - T1f. `degradation_model.py`: shared code (power-law state update; anode potential Ua(SOC);
    stressors).
  - T1g. `lfp_gr_SonyMurata3Ah_2018.py`: small LFP cell (3 Ah) of the TUM ageing studies; read for its
    stated limits only, not used for numbers.
  - T1a-T1d share one test paper, https://doi.org/10.1016/j.est.2023.109042 (not read; ScienceDirect).
    So one laboratory and one protocol give one LFP cell and three NMC cells: a fair comparison.
- **Evidence basis.** F for the seven files (text). Not executed: `scripts\blast_types.py` retypes the
  printed formulas. The file `nmc111_gr_Kokam75Ah_2017.py` was downloaded but not read (its paper is
  CB B7).
- **Form.** Loss = k (x/s)^p, with x = days (calendar) or EFC (cycling) and a scale s of 1, 10³, 10⁴ or
  10⁵ by file; capacity q = 1 − calendar loss − cycle loss (T1f, T1a-T1e `update_states`). The SOC
  enters through Ua(SOC), the graphite potential (T1f `_get_Ua`; Ua(0.5) = 0.123 V). The C-rate is the
  time-averaged absolute rate, rests included (T1f `_extract_stressors`).
- **Stated limits.**
  - T1a: cycling tested at 10-45 °C, DOD 0.8-1, charge at most 0.65C; "the cycling degradation rate
    was nearly identical for all cells", so the cycling model "will likely make very poor
    extrapolations" outside 10-45 °C (docstring and `experimental_range`).
  - T1b-T1d: cycling 10-45 °C, DOD 0.8-1, charge at most 2C (T1b) or 1.75C (T1c, T1d); charging at
    10 °C limited to 0.3C (T1c, T1d).
  - T1e: calendar 10-60 °C, 10-100 % SOC; cycling DOD 0.1-1, always at 50 % mean SOC, discharge 1C; "no
    'knee over' events" in the data. The code caps an exploding cycle step at 5e-4 per EFC ("Explodes
    sometimes").
  - T1g: "CYCLING WAS ONLY DONE AT 25 CELSIUS AND 45 CELSIUS".
- **My computation** (`blast_types.py`; 25 °C, 50 % SOC unless stated; "secant" = loss divided by days
  or EFC, the mean rate to that point).

  | Cell | Calendar loss after 1 / 3 / 10 years | Calendar rate, secant over 10 years | Cycle loss after 1,000 / 3,000 EFC at DOD 0.8, 0.3C | Cycle rate, secant over 3,000 EFC, DOD 0.4 / 0.6 / 0.8, 0.3C |
  |---|---|---|---|---|
  | T1a LFP 250 Ah | 1.10 / 1.96 / 3.70 % | 1.0e-5 per day | 5.0 / 12.5 % | 3.9e-5 / 4.0e-5 / 4.2e-5 |
  | T1b NMC A 75 Ah | 0.41 / 0.78 / 1.57 % | 0.43e-5 | 5.2 / 17.6 % | 3.2e-5 / 4.7e-5 / 5.9e-5 |
  | T1c NMC B1 50 Ah | 2.69 / 5.85 / 13.72 % | 3.8e-5 | 5.8 / 9.7 % | 1.7e-5 / 2.5e-5 / 3.2e-5 |
  | T1d NMC B2 50 Ah | 2.31 / 4.38 / 8.86 % | 2.4e-5 | 4.9 / 13.2 % | 0.55e-5 / 2.6e-5 / 4.4e-5 |
  | T1e NMC622 DENSO 50 Ah | 2.61 / 4.52 / 8.26 % | 2.3e-5 | 15.0 / 26.0 % | 5.4e-5 / 6.9e-5 / 8.7e-5 |

  - **NMC medians** (of the four NMC cells): calendar 2.3e-5 per day (range 0.43e-5 to 3.8e-5); cycle
    2.5e-5 / 3.6e-5 / 5.1e-5 per EFC at DOD 0.4 / 0.6 / 0.8 (ranges 0.55e-5 to 5.4e-5, 2.5e-5 to
    6.9e-5, 3.2e-5 to 8.7e-5).
  - **Temperature, calendar** (10-year loss over the loss at 25 °C): at 10 / 20 / 30 / 35 °C, LFP 0.37 /
    0.72 / 1.37 / 1.85; NMC 0.27-0.48 / 0.64-0.80 / 1.23-1.59 / 1.50-2.56.
  - **SOC, calendar** (over the loss at 50 % SOC): at 30 / 70 / 90 % SOC, LFP 0.74 / 1.19 / 1.52; NMC
    T1b-T1d 0.58-0.76 / 1.20-1.49 / 1.58-2.92; T1e 0.94 / 0.88 / 0.86 (its SOC term is a polynomial).
  - **Temperature, cycling** (loss at 3,000 EFC, DOD 0.8, 0.3C, over 25 °C): at 10 / 35 °C, LFP 1.48 /
    0.79; NMC 0.76-1.67 / 0.68-1.17. The sign differs between cells.
  - **C-rate, cycling.** LFP: 0.5C gives 1.32 times and 1C 2.10 times the loss at 0.3C (DOD 0.8). NMC:
    the effect has a different sign by cell (T1b falls with C-rate, T1c-T1e rise).
  - **DOD, cycling.** LFP: DOD 0.4 gives 0.94 times the loss at DOD 0.8, an extrapolation below the
    tested 0.8. NMC: 0.13-0.63 times (T1e tested down to DOD 0.1; the others are extrapolations).
- **Reading.** At 25 °C the large LFP cell has less than half the median calendar fade of the NMC cells.
  Per EFC the two chemistries are close at DOD 0.8. A narrow DOD lowers NMC cycle fade; the LFP model
  shows almost no DOD effect, but it was not tested below DOD 0.8.

### T2. Keil et al. 2016, calendar ageing of NCA, NMC and LFP cells at 16 SOCs (peer-reviewed)

- **Reference.** Keil, P.; Schuster, S.F.; Wilhelm, J.; Travi, J.; Hauser, A.; Karl, R.C.; Jossen, A.
  (2016). Calendar Aging of Lithium-Ion Batteries. I. Impact of the Graphite Anode on Capacity Fade.
  *Journal of The Electrochemical Society* 163(9), A1872-A1880. https://doi.org/10.1149/2.0411609jes
  (open access, CC BY 4.0; PDF from iopscience.iop.org).
- **Evidence basis.** F (pp. A1872-A1879; the reference list read to ref. 11). Figure 5 rendered and
  read; values below marked "chart" are my readings, ±0.005 of relative capacity.
- **Data.** Laboratory, TUM. Three 18650 cells with graphite anodes: Panasonic NCA 2.8 Ah, Sanyo
  UR18650E NMC 2.05 Ah (the cell of CB B8b), A123 LFP 1.1 Ah, a high-power cell (Table I). Storage at 16
  SOCs from 0 to 100 % and at 25, 40 and 50 °C for 9-10 months; check-ups at 25 °C.
- **Findings.**
  - Calendar fade does not grow steadily with SOC. It shows plateaus over 20-30 % of SOC; a step comes
    at about 60 % SOC for NCA and NMC and above 70 % SOC for LFP (p. A1874, Figure 2). The step follows
    the graphite potential: below about 50 % lithiation of the anode the fade is much lower (p. A1877,
    Figure 5).
  - "in the medium SoC region (around 50% SoC), the capacity fade is largest for the LFP and NMC cells,
    especially at higher storage temperatures" (p. A1875).
  - LFP slope after 9 months: about 0.2 percentage points per month at 25 °C and 0.5 at 50 °C (p. A1875).
  - Fade over time follows "a square-root-of-time behavior" for all three cells (p. A1877).
  - NMC at 100 % SOC and 50 °C shows a steep extra fade; LFP shows none toward 100 % SOC (p. A1877).
  - Chart (Figure 5e-f): at 25 °C and 50 % SOC, NMC about 0.975 after 10.0 months and LFP about 0.97
    after 9.1 months; at 80-90 % SOC, NMC about 0.945 and LFP about 0.94. At 50 °C and 50 % SOC, NMC
    about 0.91 and LFP about 0.88.
- **My computation.** With loss = k √t through the chart values, the marginal rate at 3 years is about
  2.2e-5 per day for the NMC cell and 2.7e-5 per day for the LFP cell (25 °C, 50 % SOC). The 50 °C
  over 25 °C ratio of the loss is about 3.6 (NMC) and 4 (LFP); 80-90 % SOC over 50 % SOC is about 2.
- **Relevance.** Peer-reviewed evidence that LFP does not always age slower on the shelf than NMC: for
  these small cells the two are close. It supports the use of a mid-SOC storage for both chemistries.
  The cells are small consumer cells, not bus cells.

### T3. MAN Truck & Bus, three press releases on the Lion's City E batteries (2020, 2023, 2025)

- **References.**
  - T3a. *Bigger, more powerful and more efficient: MAN Lion's City 18 E celebrates sales launch and
    première*, 13 May 2020.
    https://press.mantruckandbus.com/bigger-more-powerful-and-more-efficient-man-lions-city-18-e-celebrates-sales-launch-and-premiere/
  - T3b. *MAN BatteryPacks now also for industrial applications*, MAN Engines press release, Munich,
    9 Nov 2023, 10 pages.
    https://press.mantruckandbus.com/corporate/download/2b1ea93f-400d-4d96-a2e3-33ed9d11e7b0/2023-11-manengines-en-manbatterypack.pdf
  - T3c. *UITP Summit 2025: MAN Lion's City E with new battery generation celebrates world premiere*,
    Munich, 11 Jun 2025, 3 pages.
    https://press.mantruckandbus.com/corporate/download/6083da06-8d0a-4d21-98ca-0c1e51cceb25/250611-man-pi-uitp-summit-2025-en.pdf
  - T3d. *More flexible, more efficient, safer: MAN eBuses to feature new batteries from in-house
    production from 2025*, Busworld Europe 2025 press text (Word file, October 2025).
    https://brussels.busworld.org/sites/europe/files/2025-10/03_251003_MAN_BW_eBus_Model_Year_2025_EN%5B1%5D.docx
- **Evidence basis.** F for all four (text; T3b page 7, the table of technical data, rendered and read).
- **Nature.** Maker statements.

| Item | Value | Location |
|---|---|---|
| Chemistry, first generation (VBZ buses of 2022 are of this generation, per `bus_types.md`, V2) | "lithium-ion (NMC) battery cell technology from the Group's modular kit"; 18 E with 640 kWh installed in 8 packs on the roof; depot charging by CCS plug, mean 100 kW, at most 150 kW; "range of 200 km (and up to 270 km in favourable conditions) over the entire service life of the batteries" | T3a |
| Chemistry, from model year 2025 | NMC, packs made by MAN in Nuremberg; "MAN uses NMC cell chemistry [...] specially adapted for use in commercial vehicles" | T3c p. 1; T3d |
| Pack (2023) | 89 kWh total, 80 kWh usable; 500-785 V; 165 A charge / 200 A discharge continuous; mass 620, 595 or 600 kg by form factor, "without coolant and without underbody protection" (status 1/2023); modules in 2-4 layers in the housing | T3b pp. 2, 7 |
| Packs per bus (2025) | 12 E: 4 or 5 packs (356 or 445 kWh), later 6; 18 E: 6 or 7 packs (534 or 623 kWh), later 8; 10 E: 4 packs (356 kWh) | T3d; T3c p. 1 |
| DOD strategies (2025) | "Maximum Range": DOD "up to 90 per cent"; "Reliable Range": "the depth of discharge increases steadily over the service life, starting at 65 per cent" | T3d |
| Life claim | "a total of one million kilometres [...] over their service life of up to 14 years" | T3d; T3c p. 2 |
| Repair and reuse | MAN plans "remanufacturing"; after "factory repair (2nd-use)" a pack may return to a vehicle as traction battery | T3b pp. 3, 5 |
| Why NMC | "The low weight and fast-charging capability make the nickel-manganese-cobalt (NMC) battery [...] the means of choice" for commercial vehicles; the truck pack needs "more than 8 years of efficient service life" | T3b pp. 2-3 |

- **My computation.** Mass per kWh of the 2023 pack: 6.7-7.0 kg/kWh (144-150 Wh/kg), coolant and
  underbody protection excluded. The "Reliable Range" rule keeps the usable energy at 65 % of the new
  capacity; if the DOD may rise to the 90 % of the other strategy, the pack reaches that limit at
  SOH = 0.65/0.90 = 0.72. MAN does not state this upper DOD for "Reliable Range"; it is my reading.
- **Not given.** Cell maker, cycle life, EOL threshold, warranty, pack price, measured fade.

### T4. HESS lighTram: four documents read, no battery chemistry stated

- **References.**
  - T4a. Carrosserie HESS AG, flyer *lighTram® 19 DC, Verkehrsbetriebe Zürich (VBZ)*, 2 pages, German,
    PDF dated 30 Apr 2020.
    https://www.hess-ag.ch/fileadmin/user_upload/Hess/Bus/lighTram/lighTram19/Flyer_lighTram/Flyer_lighTram_19_DC_Zuerich_DE_Web.pdf
  - T4b. Same maker, flyer *lighTram® 25 DC, vbl, Lucerne*, 2 pages, PDF dated 18 Sep 2018.
    https://www.hess-ag.ch/fileadmin/user_upload/Hess/Bus/lighTram/lighTram25/Flyer_lighTram25/Flyer_lighTram25DC_VBL_EN_Web.pdf
  - T4c. Basler Verkehrs-Betriebe (BVB), data sheet *lighTram® 25 OPP, Technical data 2022*, 1 page.
    https://www.bvb.ch/wp-content/bvb/Dokumente/Bilder_Fahrzeugpark/pdf/E/lighTram.pdf
  - T4d. OPmobility, press release *OPmobility continues to diversify into all forms of mobility by
    supplying HESS with batteries for buses and tram-buses*, 4 Sep 2025 (copy on finanzwire.com).
- **Evidence basis.** F for all four (T4a both pages rendered).
- **Findings.**
  - T4a: 9 lighTram 19 DC (18.74 m) for VBZ line 83, a case-study line; in-motion charging under the
    overhead wire ("Dynamic Charging"), CCS 2 plug; energy storage "Ja, inkl. Stromspitzen-Glättung"
    (yes, including peak smoothing). No capacity, no chemistry.
  - T4b: 27 lighTram 25 DC for Lucerne; energy storage on axles 1 and 4; no capacity, no chemistry.
  - T4c: lighTram 25 OPP (24.4 m, opportunity charging by roof pantograph at 450 kW): "8 modules with a
    capacity of 533 kWh"; "Usable capacity: 185 kWh (lifetime extension)"; tare 25.3 t. No chemistry.
    My computation: the usable share is 185/533 = 0.35, a narrow SOC window.
  - T4d: OPmobility will supply "several hundred battery packs" of a modular line to HESS, for new
    trolleybuses and TOSA buses (tram-buses). No chemistry, no cell maker.
- **Result.** The chemistry of the lighTram batteries is not confirmed by any document read. The
  Winterthur presentation of the HESS double-articulated trolleybus could not be read (section 5).

### T5. BYD Europe, two press releases on the Blade Battery in buses (2022, 2023)

- **References.**
  - T5a. BYD Europe, *BYD Innovating eMobility at IAA Transportation 2022*, 19 Sep 2022.
    https://bydeurope.com/article/434
  - T5b. BYD Europe, *BYD Introduces a Double Entry of New eBus Innovation at Busworld 2023*,
    11 Oct 2023. https://bydeurope.com/article/461
- **Evidence basis.** F for both (web text).
- **Findings.**
  - T5b: the 12 m BYD eBus B12 "integrates the ultra-safe Lithium Iron Phosphate Blade Battery within the
    chassis structure"; "maximum capacity of 500kWh", range 600 km; more than 4,200 BYD eBuses in
    operation or on order in Europe.
  - T5a: the Blade Battery uses "CTP (cell to pack) technology"; the design saves 50 % of space.
- **Not given.** Cycle life, warranty, mass, price, repair options.
- **My reading.** Cell-to-pack means no modules between cells and pack, so a module exchange is not
  possible; the smallest exchangeable unit is a pack. The releases do not say how many packs a bus has.

### T6. Volvo Buses, web page *Batteries* (LFP and NCA packs of one maker)

- **Reference.** Volvo Buses, *Batteries designed and assembled by Volvo*,
  https://www.volvobuses.com/en/why-volvo/e-mobility/batteries.html (not dated; read 11 Dec 2026).
- **Evidence basis.** F (web text).
- **Findings.**
  - Three pack types: cube pack NCA, 90 kWh, 535 kg; flat pack NCA, 94 kWh, 600 kg; flat pack LFP,
    "44 or 39 kWh", "263 or 234.5 kg". LFP packs "typically offer high thermal stability and long life
    cycles in operations with frequent charging".
  - "Usable energy commitment": a guaranteed minimum usable energy over the contract period; new
    vehicles carry more capacity than agreed, "to create a margin for wear and ageing". Corrective
    actions include "replacing components in the battery system".
  - Batteries can be "refurbished to as good as new", repurposed or recycled.
- **My computation.** Mass per kWh: LFP flat pack 5.98-6.01 kg/kWh (166-167 Wh/kg); NCA flat pack
  6.38 kg/kWh (157 Wh/kg); NCA cube pack 5.94 kg/kWh (168 Wh/kg). For this maker, LFP packs are not
  heavier per kWh than the NCA packs.
- **Not given.** Cycle life, EOL, price, warranty years. Volvo uses NCA (lithium nickel cobalt
  aluminium oxide), not NMC.

### T7. Solaris Bus & Coach, two press releases and one web page

- **References.**
  - T7a. *Zero-emission vehicle retrofit – Solaris expands service offering*, 1 Dec 2025.
    https://www.solarisbus.com/en/press/zero-emission-vehicle-retrofit-solaris-expands-service-offering-2380
  - T7b. *Solaris delivers the world's first electric bus with a battery passport*, 17 Dec 2024.
    https://www.solarisbus.com/en/press/solaris-delivers-the-world-s-first-electric-bus-with-a-battery-passport-2257
  - T7c. *NMC, LFP, LTO – find out the abbreviations for the battery types*, eCity web page (not dated).
    https://ecity.solarisbus.com/en/e-mobility/battery-types
- **Evidence basis.** F for all three (web text).
- **Findings.**
  - T7a: "post-warranty battery replacement in 20 buses" for MPK Kraków (17 Urbino 12 electric, 3 Urbino
    18 electric); more orders from Berlin, Hamburg, Paris and Warsaw. Replacement batteries "based on
    LFP, NMC, or LTO technologies"; the choice weighs "expected battery lifespan, charging and usage
    methods, [...] daily [energy], and of course, cost". No price.
  - T7b: Urbino 18 electric for BVG Berlin with "Solaris High Energy batteries with a capacity of about
    700 kWh"; chemistry not stated.
  - T7c: general text. "By not using elements such as cobalt or nickel to build the cells, LFP batteries
    are able to be more competitively priced"; NMC offers "very high energy density". No numbers.
- **Relevance.** Battery replacement after the warranty is an offered and ordered service in European
  fleets; the chemistry of the replacement is a choice of the operator.

### T8. Interact Analysis (via Sustainable Bus), bus battery pack prices 2021-2023

- **Reference.** Fox, J. (Interact Analysis). *It looks like battery pack prices have peaked*, Sustainable
  Bus, 14 Apr 2023. https://www.sustainable-bus.com/components/battery-prices-2023-packs-peak/
- **Evidence basis.** F (web text). A trade-press contribution of a market analyst; the underlying report
  was not read.
- **Findings.** "In 2021 we saw NMC battery pack prices of $253/kWh in buses"; projected $269/kWh for 2022,
  "probably nearer $278/kWh" in reality. "These NMC prices exclude the value of BMS and thermal/cooling
  for the battery pack. LFP prices are slightly lower." Prices at the start of 2023 similar to the end of
  2022.
- **Relevance.** The only bus-specific pack price read; 2021-2022, US dollars, without BMS and cooling.

### Carried entries (not re-read here; basis as stated in the file named)

From `component_battery.md` (CB), used here by type:

- **CB B1** (Daimler Buses, eCitaro, F there): NMC in every generation, NMC1 to NMC4; NMC3 packs of
  98 kWh, NMC4 packs of 111 kWh; Akasol "assumes 4,000 charging cycles" (NMC3); NMC4 guarantee of ten
  years, optional up to 15; modular packs "can be repaired and overhauled"; NMC1 packs reconditioned.
  No B1 document names LFP for the eCitaro.
- **CB B2** (ICCT 2024, ten Chinese operators, F there): batteries replaced in the third to seventh
  year, at 15-40 % capacity lost; a replacement costs "30%-50% of the purchase cost" of the bus (p. 5).
  Chemistry not stated.
- **CB B6** (Göhlich et al. 2018, F there): system prices of 2017, NMC 800 EUR/kWh, LFP 430 EUR/kWh
  (Table 7); catalogue cycle life at 100 % DOD, LFP 3,000, NMC 1,000-5,000 (Table 2); opportunity-charged
  buses use a window of about 40 %, depot-charged buses 85-90 % (§2.4).
- **CB B7** (Smith et al. 2017, NREL, Kokam 75 Ah NMC, F there): DOD multiplier of the square-root fade,
  1.41 at DOD 0.4 and 4.6 at DOD 0.8 (my computation there from Eq. 5).
- **CB B9** (Xu et al. 2022, F there): one LFP bus, 242 kWh, 3.6 % fade in one year and 46,380 km.
- **CB B10** (Simão et al. 2022, F there): 105 European buses, 2.4 % or 7.1 % fade per 100,000 km by
  two methods; chemistry not named.
- **CB B11** (BNEF 2025, press release, F there): pack prices 2025, LFP $81/kWh, NMC $128/kWh, all
  segments; Europe 56 % above China.
- **CB B12** (FTA Report 0253, F there): battery warranties of 3-14 years in 23 US agencies, 12 years at
  7 of them (p. 43).
- **CB C1** (Malozyomov et al. 2026, carried there): CV 0.29 of the yearly fade over 110 trolleybuses;
  chemistry not stated.
- **CB C2** (Li et al. 2025, carried there): nine LFP buses in China; SOH about 70 % after four years for
  one pack type, about 80 % for another, above 90 % after three years for a third.
- **CB C5** (Kollegger et al. 2020, carried there): EOL at 80 % "by market definition"; NMC typical for
  opportunity charging, LFP for depot charging (Figure 11, p. 39).
- **CB C6** (Eudy and Jeffers 2020, carried there): BYD LFP 324 kWh; warranty of 70 % of a base capacity
  for 12 years, the base being 80 % of 324 kWh (p. 3).
- **CB C7** (World Bank 2021, carried there): Shenzhen, most BYD K8 batteries replaced after 2-2.5 years;
  makers often replaced "only some cells" (p. 60).
- **CB C8** (ThEGA 2025, carried there): planned life 6-8 years and 4,000 cycles; probable life 8-12 years
  at a minimum remaining capacity of 70 % (pp. 9-10); mixed fleet, chemistry not stated.

From `bus_types.md` (read in full by the other agent, 10 Nov 2026):

- **V2** (MAN brochure, 03/2026): Lion's City 12 E and 18 E, NMC, on the roof (p. 20); each pack holds
  12 exchangeable modules (p. 10); battery-repair workplaces in selected MAN workshops (pp. 18, 21). The
  VBZ buses of 2022 are of an older generation, 480 kWh (12 E) and 640 kWh (18 E).
- **V4** (ASTRA, Swiss type approvals, dataset counted): 90 approvals of electric buses; "No approval for
  BYD, Ebusco or Yutong buses"; Volvo has 2.

## 3. Table per type

"Evidence": F = read in full here; CB = carried from `component_battery.md`; V = carried from
`bus_types.md`; M = my computation or my choice. Rates are at 25 °C and 50 % SOC unless stated.

### 3.1 Type N: NMC

| Item | Value | Unit | Source and location | Evidence | Note |
|---|---|---|---|---|---|
| Calendar fade, 25 °C, 50 % SOC | 2.3e-5 (range 0.43e-5 to 3.8e-5) | per day | median of four large NMC cells, secant over 10 years: T1b-T1e | F, M | Keil NMC 18650: about 2.2e-5 at 3 years (T2, chart); CB central 2.7e-5 |
| Calendar fade on depot and idle days | the same rate: it runs every day | per day | calendar fade is storage fade (T2 p. A1872: "independent of charge-discharge cycling") | F | no source says it stops on idle days |
| Calendar, temperature factor | 0.27-0.48 at 10 °C; 0.64-0.80 at 20 °C; 1.23-1.59 at 30 °C; 1.50-2.56 at 35 °C | × rate at 25 °C | T1b-T1e | F, M | about 3.6 at 50 °C (T2, chart) |
| Calendar, SOC factor | 0.58-0.76 at 30 %; 1.20-1.49 at 70 %; 1.58-2.92 at 90 % | × rate at 50 % | T1b-T1d; plateaus with a step near 60 % SOC: T2 p. A1874 | F, M | T1e has no SOC rise (0.86-0.94) |
| Cycle fade per EFC, 25 °C, 0.3C | 2.5e-5 at DOD 0.4; 3.6e-5 at DOD 0.6; 5.1e-5 at DOD 0.8 | per EFC | medians of T1b-T1e, secant over 3,000 EFC | F, M | ranges 0.55e-5-5.4e-5; 2.5e-5-6.9e-5; 3.2e-5-8.7e-5 |
| Cycle, DOD effect | DOD 0.4 gives 0.13-0.63 times the fade of DOD 0.8 | - | T1b-T1e; CB B7 (Kokam NMC): ×1.41 at DOD 0.4, ×4.6 at 0.8 | F, CB | below DOD 0.8 an extrapolation, except T1e |
| Cycle, C-rate and temperature | sign differs by cell; 10 °C: 0.76-1.67 × the fade at 25 °C | - | T1b-T1e | F, M | no cell tested at bus fast-charging rates of 1C and more at low temperature |
| Spread between buses | CV 0.29 | - | CB C1 (chemistry not stated) | CB | no NMC-specific spread found |
| EOL used by makers or operators | 80 % SOH "by market definition"; MAN "Reliable Range" implies at most 72 % if DOD may reach 90 % | SOH | CB C5 p. 26; T3d and my reading | CB, F, M | MAN states no SOH threshold |
| Maker life claims | Akasol 4,000 cycles (eCitaro NMC3); MAN 1,000,000 km over up to 14 years; MAN 18 E range "over the entire service life" | - | CB B1a; T3d; T3a | CB, F | |
| Warranty | eCitaro NMC4: 10 years, optional up to 15 | years | CB B1c | CB | MAN: none stated |
| Pack price | $253/kWh (2021), about $278/kWh (2022), bus NMC packs without BMS and cooling | USD/kWh | T8 | F | all-segment NMC 2025: $128/kWh, Europe +56 % (CB B11) |
| Replacement cost of a pack | about 230 (range 150-430) | EUR/kWh | CB central 60,000 EUR / 264 kWh (CB section 1) | CB, M | 60,000 EUR for 264 kWh; scales with E_nom |
| Modularity and repair | MAN: 12 exchangeable modules per pack, packs of 89 kWh in parallel at system voltage (500-785 V); battery-repair workplaces; factory repair and remanufacturing. eCitaro: repairable modular packs, reconditioning | - | V2 pp. 10, 18, 21; T3b pp. 2-3, 5, 7; CB B1c, B1d | V, F, CB | "in parallel": my inference from the pack voltage |
| Pack mass | 6.7-7.0 (144-150 Wh/kg) | kg/kWh | MAN 89 kWh pack, 595-620 kg without coolant and underbody protection: T3b p. 7 | F, M | |
| Usable share | MAN 65-90 %; HESS 25 OPP 35 % | of installed | T3d; T4c | F, M | |
| Charging regime | depot (MAN, CCS up to 150 kW) or opportunity (eCitaro line 759; up to 300 kW) | - | T3a; CB B1 | F, CB | NMC typical for opportunity charging (CB C5) |

### 3.2 Type L: LFP

| Item | Value | Unit | Source and location | Evidence | Note |
|---|---|---|---|---|---|
| Calendar fade, 25 °C, 50 % SOC | 1.0e-5 (range 0.9e-5 to 2.7e-5) | per day | large LFP cell, secant over 10 years: T1a; upper end: A123 LFP 18650, √t through the chart, marginal at 3 years: T2 Figure 5f | F, M | one large cell only; T2 shows a small LFP cell as fast as NMC |
| Calendar fade on depot and idle days | the same rate: it runs every day | per day | T2 p. A1872 | F | |
| Calendar, temperature factor | 0.37 at 10 °C; 0.72 at 20 °C; 1.37 at 30 °C; 1.85 at 35 °C | × rate at 25 °C | T1a | F, M | about 4 at 50 °C (T2, chart; LFP slope 0.2 points per month at 25 °C, 0.5 at 50 °C, p. A1875) |
| Calendar, SOC factor | 0.74 at 30 %; 1.19 at 70 %; 1.52 at 90 % | × rate at 50 % | T1a; step above 70 % SOC, no extra fade toward 100 %: T2 pp. A1874, A1877 | F, M | |
| Cycle fade per EFC, 25 °C, 0.3C | 4.0e-5 (3.9e-5 at DOD 0.4; 4.2e-5 at DOD 0.8) | per EFC | T1a, secant over 3,000 EFC | F, M | marginal 3.5e-5 at 3,000 EFC (DOD 0.8) |
| Cycle, DOD effect | DOD 0.4 gives 0.94 times the fade of DOD 0.8 | - | T1a | F, M | not tested below DOD 0.8 |
| Cycle, C-rate | 1.32 at 0.5C; 2.10 at 1C | × fade at 0.3C | T1a | F, M | charge tested only up to 0.65C; the fit found "nearly identical" rates for all cells |
| Cycle, temperature | 1.48 at 10 °C; 0.79 at 35 °C | × fade at 25 °C | T1a | F, M | the docstring warns of "very poor extrapolations" outside 10-45 °C |
| Field fade (check) | 3.6 % in the first year (one bus); SOH 70-90 % after 3-4 years (nine buses) | - | CB B9; CB C2 | CB | China; faster than the cell model (section 4) |
| Spread between buses | CV 0.29 | - | CB C1 (chemistry not stated) | CB | C2: "the three buses age differently", no number |
| EOL used by makers or operators | 80 % SOH; BYD warranty floor 70 % of 80 % of nominal = 56 % | SOH | CB C5 p. 26; CB C6 p. 3 | CB, M | |
| Maker life claims, warranty | BYD: 12 years (US warranty); Volvo: usable-energy commitment over the contract; "long life cycles in operations with frequent charging" | - | CB C6; CB B12 p. 87; T6 | CB, F | no LFP bus cycle count read; catalogue LFP 3,000 cycles at 100 % DOD (CB B6 Table 2) |
| Pack price | about 0.6 × the NMC price ($81 against $128/kWh, all segments 2025; 430 against 800 EUR/kWh, systems 2017); for buses "slightly lower" | ratio | CB B11; CB B6 Table 7; T8 | CB, F, M | 0.63 and 0.54 |
| Replacement cost of a pack | about 140 (range 80-260) | EUR/kWh | 0.6 × the type-N value | M | 36,000 EUR for 264 kWh |
| Modularity and repair | BYD Blade: cell-to-pack, so pack exchange only (my reading); Volvo: small packs of 39-44 kWh, "replacing components in the battery system"; Solaris: post-warranty replacement of the whole battery | - | T5a; T6; T7a | F, M | no module exchange found for an LFP bus |
| Pack mass | 6.0 (166-167 Wh/kg) | kg/kWh | Volvo LFP flat pack, 44 kWh 263 kg and 39 kWh 234.5 kg: T6 | F, M | Volvo NCA flat pack 6.4 kg/kWh: no mass penalty for LFP here |
| Charging regime | mostly depot charging | - | CB C5 Figure 11; CB B6 §2.4 | CB | |
| Example bus | BYD B12, LFP Blade, up to 500 kWh, 600 km | - | T5b | F | no Swiss approval for BYD (V4) |

## 4. Parameters for the model

The increment of `scoping.tex` (Eq. `eq:cs_battery`): μ = t_k c_cal + k_EFC L e_j / E_nom. E_nom and e_j
belong to the bus, not to the battery type. "Source" = a value read in a source; "our estimate" = my
derivation, given in one line.

| Parameter | Type N (NMC) | Type L (LFP) | Status and derivation |
|---|---|---|---|
| c_cal [per day] | 2.3e-5 (0.43e-5-3.8e-5) | 1.0e-5 (0.9e-5-2.7e-5) | our estimate: N = median of four NMC cells, L = one LFP cell, secant over 10 years at 25 °C, 50 % SOC (T1); L upper end from T2 |
| c_cal factor for the depot SOC | ×1.2-1.5 at 70 %, ×1.6-2.9 at 90 % | ×1.2 at 70 %, ×1.5 at 90 % | our estimate from T1; use it when buses stand fully charged |
| c_cal factor for the temperature | ×0.27-0.48 at 10 °C, ×0.64-0.80 at 20 °C | ×0.37 at 10 °C, ×0.72 at 20 °C | our estimate from T1; for depot periods in a cold garage |
| k_EFC [per EFC] | 3.6e-5 at DOD 0.6 (depot charging); 2.5e-5 at DOD 0.4 (opportunity charging); 5.1e-5 at DOD 0.8 | 4.0e-5 at any DOD 0.4-0.8 | our estimate: secant over 3,000 EFC at 25 °C, 0.3C (T1); N = median of four cells |
| c (CV between buses) | 0.29 | 0.29 | source CB C1; no chemistry-specific value |
| τ | 0.20 (alternative 0.28) | 0.20 (alternative 0.30) | source CB C5 for 0.20; N alternative: our reading of MAN "Reliable Range", 1 − 0.65/0.90 (T3d); L alternative: CB C8 (70 %, in scoping) |
| β = 1/(c² τ) | 60 (42 at τ = 0.28) | 60 (40 at τ = 0.30) | our computation |
| ρ, one pack of n in parallel | 1/n: 0.25 (n = 4), 0.20 (n = 5), 0.17 (n = 6) | 1/n: for example 0.11 for 9 Volvo packs of 44 kWh (about 400 kWh) | our estimate: replacing k of n equally aged parallel packs leaves (n − k)/n of the fade (CB section 2.4); n of a BYD bus not found |
| ρ, one module of a series string | about 0.03 (1 of 50); about 0.1 (6 of 50) | not available (cell-to-pack, T5a) | our estimate, CB section 2.4; MAN: 12 modules per pack (V2) |
| ρ, reconditioning | not known | not known | eCitaro NMC1 reconditioning "significantly increases the capacity", no number (CB B1d) |
| C_rep [EUR] | about 230 EUR/kWh × E_nom; 60,000 for 264 kWh (40,000-110,000) | about 140 EUR/kWh × E_nom; 36,000 for 264 kWh (22,000-69,000) | N: CB central; L: our estimate, N × 0.6 (CB B11: 0.63; CB B6: 0.54) |
| C_R [EUR per unit of fade] | C_rep/D: 400,000 at D = 0.15 | C_rep/D: 240,000 at D = 0.15 | our derivation: a pack costs C_rep/n and removes D/n, so C_R = C_rep/D for any n; labour not included (no source) |
| μ_new, v_new | 0, 0 | 0, 0 | a new pack |
| Mass per kWh | 6.7-7.0 kg/kWh | 6.0 kg/kWh | source T3b p. 7, T6; the difference for a 445 kWh bus is about 0.4 t, about 3 % of a 14.5 t bus (our computation): keep one e_j for both types |

Checks (my computation, `scripts\type_checks.py`):

- **Weekday increments** with the EFC per weekday of `scoping.tex` (1.02 on line 31, 0.50 on line 83):

  | Type and use | μ per weekday, line 31 / 83 | Years to τ = 0.20, line 31 / 83 |
  |---|---|---|
  | N, depot charging, DOD 0.6 | 6.0e-5 / 4.1e-5 | 9.2 / 13.4 |
  | N, opportunity charging, DOD 0.4 | 4.9e-5 / 3.6e-5 | 11.3 / 15.4 |
  | L | 5.1e-5 / 3.0e-5 | 10.8 / 18.3 |
  | CB central (scoping) | 6.8e-5 / 4.7e-5 | 8.1 / 11.6 |

- **MAN claim** (1,000,000 km in 14 years, T3d): at 1.0-1.1 kWh/km and 445 kWh this is 2,250-2,470 EFC;
  type N (DOD 0.6) then gives a fade of 0.20-0.21 after 14 years. At 356 kWh: 0.22-0.23. So the claim
  matches EOL at about 80 % SOH; MAN does not state the threshold.
- **Akasol claim** (4,000 cycles, CB B1a): over ten years, type N gives a fade of 0.18 (DOD 0.4), 0.23
  (DOD 0.6) or 0.29 (DOD 0.8).
- **Field LFP bus** (CB B9: 242 kWh, 46,380 km, one year, 3.6 %): at 0.8-1.2 kWh/km (CB B2 p. 8) this is
  153-230 EFC. Type L, linear, gives 1.0-1.3 %; the power law of T1a gives 2.2-2.6 %. So the field fade
  is 1.4-3.7 times the type-L rates in the first year. Part of this is the front-loaded power law, and
  part the cold city (CB B9). The type-L values are low-fade choices, as the type-N values are against
  the upper B10 value (CB B10).
- **Reading.** With these values LFP ages slower on light lines (calendar-dominated, line 83) and about
  as fast as NMC on heavy lines (cycle-dominated, line 31). The ranking rests on one LFP cell (T1a); the
  small cells of T2 show no calendar advantage for LFP.

## 5. Could not obtain

Sources I could not read (none of their content is used):

- **Winterthur, HESS presentation of the double-articulated lighTram trolleybus**, 30 Aug 2022,
  https://stadt.winterthur.ch/stadtbus/medien/praesentation-unseres-neuen-doppelgelenktrolleybusses/dokumente/hess-dgtb-lightram_20220830_pomi3.pdf:
  the server returned an HTML page instead of the PDF. Worthwhile because it is the maker's own
  presentation and may name the battery chemistry of the lighTram. Can you retrieve it?
- **Gasper et al. 2023**, J. Energy Storage, https://doi.org/10.1016/j.est.2023.109042: the test data
  behind T1a-T1d. ScienceDirect, not tried (human-verification policy). To fetch.
- **Smith et al. 2021**, J. Electrochem. Soc. 168, 100530, http://dx.doi.org/10.1149/1945-7111/ac2ebd:
  the peer-reviewed source of T1e. Not tried for lack of time; the publisher (IOP) served T2 to a script.
- **Naumann et al. 2018** (J. Energy Storage, https://doi.org/10.1016/j.est.2018.01.019, LFP calendar
  ageing) and **2020** (J. Power Sources 451, 227666, LFP cycle ageing): ScienceDirect, not tried. To fetch.
- **CATL Tectrans Bus Edition** (September 2024): LFP bus pack; trade-press snippets give 175 Wh/kg, a
  life of 15 years or 1.5 million km and a warranty of 10 years or 1 million km. The CnEVPost copy did
  not download; no CATL document found. Worthwhile as the only LFP bus life claim seen.
- **Solaris and CATL LFP supply** (2022): trade press only; no Solaris document found.
- **BNEF battery price survey, full report**: clients only; the bus segment price is not in the press
  release (CB B11). **Interact Analysis bus battery report**: not read; only T8.

Values that no source read gives:

| Value | Status | How to fill it |
|---|---|---|
| Chemistry of the HESS lighTram batteries | not in T4a-T4d | the Winterthur presentation; ask HESS, OPmobility or VBZ |
| Measured fade per chemistry in European buses | none; CB B10 does not name the chemistry | BMS data of VBZ (MAN, NMC) and VBG (eCitaro, NMC) |
| Spread between buses per chemistry | only CB C1 (chemistry not stated) | per-bus SOH of the Zurich fleets; the figures of CB C2 for LFP |
| LFP cycle fade below DOD 0.8 and above 0.65C charge | not tested in T1a | Gasper et al. 2023; Naumann et al. 2020 |
| LFP bus cycle-life or warranty claim in Europe | none read (only the US BYD warranty, CB C6) | CATL, BYD Europe or Volvo documents |
| Price of a bus pack in Europe, per chemistry, and of a fitted replacement | only T8 (NMC, 2021-2022, without BMS and cooling) and ratios | operator tenders; the Solaris retrofit offers (T7a) |
| Labour and downtime of a pack or module exchange | none | MAN or Daimler service price lists; VBZ workshop records |
| Number of packs in a BYD B12 | not stated (T5b) | BYD data sheet |
| Gain of reconditioning | none (CB B1d) | Daimler Buses or MAN remanufacturing data |
| Depot temperature and SOC while parked | none | VBZ and VBG; it sets the c_cal factors of section 4 |
