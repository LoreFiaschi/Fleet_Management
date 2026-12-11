# Inverter types: silicon IGBT and silicon-carbide MOSFET power modules for city buses

Status: done (11 Dec 2026). Nine sources read: T1-T9 in full (T2, T5 and T7 without their figures). Section 2 compares the two types; Section 3 gives the model parameters; Section 4 lists the gaps and the documents not read.

This dossier adds a second inverter type to the case study. It does not repeat `component_inverter.md`, which holds the silicon IGBT reference type (sintered chips, Semikron SKAI 2 HV family), its calibration and its sources S1 to S13. A source of that file is cited here as "CI-S5" (source S5 of `component_inverter.md`) and is not read again, unless an entry below says so.

## Terms used

- **IGBT**: insulated-gate bipolar transistor, the silicon (Si) power switch of most traction inverters.
- **SiC**: silicon carbide, a semiconductor with a wider band gap than silicon.
- **MOSFET**: metal-oxide-semiconductor field-effect transistor; here the SiC power switch.
- **Power module**: a package that holds the chips (IGBT or MOSFET, and diodes), their bond wires, the die attach, a ceramic substrate and, in some families, a baseplate.
- **Die attach**: the layer that joins a chip to the substrate: solder, or sintered silver ("sintered chips").
- **Bond wire**: the wire (aluminium, Al; aluminium-copper, AlCu; or copper, Cu) that joins the top of a chip to the circuit.
- **Power cycling (PC)**: a test, or a use, in which the load current heats and cools the chips again and again.
- **ΔT_j**: the junction-temperature swing of one cycle, in K.
- **T_jm**: the mean junction temperature of one cycle; **T_j,max**, **T_j,min**: its highest and lowest value.
- **t_on**: the heating time of one cycle, in s.
- **N_f**: the number of cycles to failure at one (ΔT_j, T_jm, t_on).
- **EOL**: end of life, the failure criterion of a test (for example a 20 % rise of the forward voltage).
- **Miner sum**: the damage D = Σ n_i / N_f,i over the counted cycles (Palmgren-Miner rule).
- **Weibull shape k**: the spread parameter of a Weibull distribution of life; a larger k means less spread.
- **B10**: the life at which 10 % of the units have failed.
- **THB, H3TRB**: temperature-humidity-bias test; high-humidity, high-temperature reverse-bias test (85 °C, 85 % relative humidity, with a blocking voltage).
- **DC link**: the direct-current input of the inverter, fed by the traction battery.
- **R_DS(on)**: the on-state resistance of a MOSFET.
- **CIPS 2008 model**: the power-cycling model of Bayerer et al., presented at the conference CIPS 2008. **LESIT**: a German research project of the 1990s on the power cycling of IGBT modules, and the model fitted to its tests.
- **WLTC**: worldwide harmonised light vehicles test cycle, a car drive cycle. **HHDDT**: heavy heavy-duty diesel truck cycle.
- **PV**: photovoltaic. **DTC**: diagnostic trouble code, a fault code stored by a vehicle controller.
- **IP65, IP67**: ingress-protection ratings of an enclosure against dust and water (IEC 60529).
- **RPE**: retail price equivalent, the ratio of the price of a vehicle to its direct manufacturing cost.
- **ECPE**: European Center for Power Electronics. **AVIP**: the Avionics Integrity Program of the US Air Force. **ZVEI**: the German association of the electrical and electronic industry.
- **ρ, C_rep, C_R, τ, δ_stop, ΔT_ref, G_j, F_k**: the symbols of the scoping document, subsubsection "Component models", inverter item: repair efficiency, replacement cost, repair cost per unit of damage, damage threshold, damage per stop on a flat road, reference swing per stop, grade factor, coolant factor.
- **"Our estimate", "our computation"**: a value derived in this file from stated inputs; no number comes from an unread source.

## 1. Source entries

Sources are numbered T1, T2, ... in the order in which they were read.

### T1. Ceccarelli, L., Kotecha, R. M., Bahman, A. S., Iannuzzo, F., Mantooth, H. A., "Mission-Profile-Based Lifetime Prediction for a SiC MOSFET Power Module Using a Multi-Step Condition-Mapping Simulation Strategy", *IEEE Transactions on Power Electronics* 34(10), 9698-9708, 2019, DOI 10.1109/TPEL.2019.2893636

- What it is: a peer-reviewed journal paper (Aalborg University and University of Arkansas). Read in the accepted author manuscript of the Aalborg University repository, https://vbn.aau.dk/ws/files/308852879/Accepted.pdf (12 pages with the cover page; downloaded 11 Dec 2026). The manuscript has no journal page numbers, so the locations below are sections, tables and equations.
- Evidence basis: read in full (text layer; the equations are images, so Eq. (8) is known only from its description in the text; the figures were not rendered).
- Case: a 20 kW photovoltaic (PV) inverter, 800 V DC, 50 kHz, with one all-SiC module Wolfspeed CCS020M12CM2, 1.2 kV, 25 A (Table I). Not a vehicle.
- Findings:
  - The wire-bonding package of commercial SiC MOSFET modules "is, in fact, identical" to the one of Si IGBT modules; the same failure mechanisms were observed, and bond-wire damage and die-attach degradation are "still the predominant cause" of thermal failure (Sec. I).
  - SiC chips are smaller and carry a higher power density, so they "can undergo a considerably heavier thermal stress" (Sec. I). The abstract states that higher current density and higher thermal conductivity give higher temperature variations in SiC devices than in Si devices "rated at the same power".
  - Life model: the authors apply the Si IGBT model of Bayerer et al. (CIPS 2008, their ref. [24]) to the SiC bond wires, because "the modules used in the accelerated testing have rating and technology comparable" (Sec. III-E, Eq. (8)). No SiC-specific parameter is given. Damage is summed with Miner's rule (Eq. (9)).
  - Only bond-wire damage is computed; solder and die-attach wear are left out (Sec. III).
  - Result: bond-wire damage of the MOSFETs after one year, 2.6 % (Arizona profile) and 1 % (California profile); diodes below 0.01 % (Table III).
  - The authors state that absolute life prediction "is hard and involves a great number of uncertainties"; the results are an indicator for comparing designs (Sec. IV).
- Use here: one peer-reviewed practice of applying a Si power-cycling model unchanged to a SiC MOSFET module, and a statement that the failure modes are the same. It shows a practice, not an established SiC model. The claim that SiC chips see larger swings holds at equal power rating and equal cooling; it is the opposite of the car result of `component_inverter.md`, S11 (CI-S11), where the SiC modules saw smaller swings. Both can hold, because the swing depends on the chip area chosen by the designer (our reading).

### T2. Yesgat, A., *Active Thermal Control of Power Semiconductor for High Power Electric Drive Applications*, master's thesis, Chalmers University of Technology, 2024

- What it is: a master's thesis (82 pages), simulation only. URL: https://odr.chalmers.se/bitstreams/48cb3138-fa65-4ef2-95ad-5b564a28e953/download (downloaded 11 Dec 2026). It is the lead "Yesgat 2024" of `component_inverter.md`, Section 6.
- Evidence basis: read in full (text layer; the figures, including the junction-temperature plots of Figs. 4.1-4.9, were not rendered).
- Case: a heavy-duty truck on the HHDDT (heavy heavy-duty diesel truck) cycle, transient and cruise parts (Sec. 3.5); permanent-magnet machine 250 kW at 800 V DC (Secs. 3.7, 4.4.3); Infineon HybridPACK Drive G2 CoolSiC modules FS02MR12A8MA2B (eight chips) and FS03MR12A7MA2BA (six chips) (Secs. 1.1, 4.4.2). The thermal model is a first-order network with 0.1389 and 2.35, printed as ohm and farad, that is K/W and J/K in the thermal analogy (Sec. 3.2).
- Findings:
  - Six life models are applied (Sec. 3.4, Eqs. (3.16)-(3.18)): the model of Bayerer et al. (CIPS 2008) with a "Si" and a "SiC" parameter set (K = 3.19e12 and 1.31e10; ΔT_j exponent -4.4 and -3.775; current exponent -0.926 and -0.387), the LESIT model for Si bond wires and solder, and a "HybridPACK SiC" model for bond wires (ΔT_j exponent -13.83, E_a = 1.10 eV) and solder (exponent -7.29, E_a = 0.35 eV), attributed to an Infineon tutorial (Thoben, their ref. [9]).
  - The CIPS 2008 paper (read for `component_inverter.md`, CI-S4) gives no SiC parameter set, so the origin of the "SiC" set is not traceable from the thesis (our reading).
  - Lives without control, eight-chip module: 1.6e6 h (Si set, Table 4.1), 1.37e5 h (SiC set of CIPS 2008, Table 4.6), 3.98e7 h (SiC bond wires) and 2.92e6 h (SiC solder) (Tables 4.9-4.10). The text gives no value of ΔT_j.
  - Failure modes of SiC MOSFETs (Sec. 2.1): chip-level (gate oxide, body diode) and package-level (bond wires, solder layer); bond-wire lift-off is the most frequent bond-wire failure (Sec. 2.1.2, after a review, their ref. [11]).
- Use here: none for the numbers. The thesis gives no swing per cycle in its text, and its SiC parameters have no traceable source. It confirms only that traction SiC modules of the HybridPACK Drive G2 family exist and are simulated on a heavy-vehicle cycle.

### T3. Yu, S., Wang, J., Zhang, X., Liu, Y., Jiang, N., Wang, W., "The Potential Impact of Using Traction Inverters With SiC MOSFETs for Electric Buses", *IEEE Access* 9, 51561-51572, 2021, DOI 10.1109/ACCESS.2021.3069268

- What it is: a peer-reviewed open-access journal paper (CC BY 4.0), Hefei University of Technology. Downloaded from IEEE Xplore, arnumber 9388705 (12 pages, 11 Dec 2026).
- Evidence basis: read in full (text layer; pages 51562-51564 and 51566 rendered for Tables 1-5 and Figs. 3-4).
- Case: a SiC inverter prototype for an electric bus, 620 V, 120 kW rated, 200 kW peak, 8 kHz, two-level three-phase, maximum 350 A per phase (Table 1, p. 51562). Six discrete Wolfspeed C3M0016120K SiC MOSFETs (TO-247) in parallel per switch, against six Infineon IKQ75N120CS6 Si IGBTs (Table 2, p. 51563). The reference bus has 6,000 kg, gear ratio 6.2 and 50.4 kWh (Table 4, p. 51566), so it is a light bus, not a 12 m city bus.
- Findings:
  - **Cost of the inverters** (Table 3, p. 51564), production cost of a very small batch of prototypes, in US$: SiC inverter: power devices 1,875 (36 devices, unit price 52 as printed), capacitor module 56, control and drive board 225, heatsink 150, busbar 37, housing 169; IGBT inverter: power devices 756 (36 at 21), the other parts the same. Our sums: **2,512 US$ (SiC) and 1,393 US$ (Si IGBT)**, a ratio of 1.8. The power devices are 74.6 % (SiC) and 54.1 % (Si) of the inverter cost (Fig. 4, p. 51564). The paper itself states that the breakdown "is based on the production cost of a very small batch of prototypes" (p. 51563).
  - Device price per piece at 1200 V rises with the current rating, from about 3 to 58 US$ for SiC and 3 to 14 US$ for Si (Fig. 3, p. 51563; our reading of the plot; manufacturer web prices of Nov 2020).
  - Energy use, Si / SiC, kWh/100 km: Manhattan cycle (20 stops, 10.98 km/h mean) 55.9 / 52.0; WVUSUB 35.4 / 33.7; INDIAHW 36.6 / 35.6 (Table 5 and Fig. 8, p. 51566). The SiC gain is largest at partial load and low speed (pp. 51566-51567).
  - Reliability is not analysed. The authors state that SiC reliability "can meet commercial needs at this stage", citing Aichinger and Schmidt 2020 on gate oxide (p. 51568), and that reliability studies "should still be conducted" (p. 51570).
- Use here: the only source read that prices a SiC and a Si traction inverter of a bus side by side. It gives a ratio (about 1.8 for the parts, at prototype cost), not a market price of a 12 m bus inverter. It gives no junction-temperature swing and no life.

### T4. Ziemann, T., Grossner, U., Neuenschwander, J., "Power Cycling of Commercial SiC MOSFETs", *2018 IEEE 6th Workshop on Wide Bandgap Power Devices and Applications (WiPDA)*, pp. 24-31, 2018, DOI 10.1109/WiPDA.2018.8569138

- What it is: a peer-reviewed conference paper (ETH Zurich, Advanced Power Semiconductor Laboratory, and Empa). Read in the accepted version of the ETH Research Collection, https://www.research-collection.ethz.ch/bitstreams/ed18466d-24a0-4581-8895-f82b7fa55043/download (9 pages with the cover page; downloaded 11 Dec 2026). The manuscript has no page numbers, so the locations are sections and tables.
- Evidence basis: read in full (text layer; Figs. 5-9 not rendered, the numbers come from the text and Table III).
- Case: discrete 1200 V, 80 mΩ SiC MOSFETs in TO-247 packages from three makers (Cree C2M0080120D, Rohm SCT2080KE, ST SCT30N120), and a Si IGBT reference (Infineon IGW25T120) (Sec. II-C, Table I). Power cycling at ΔT_j = 125 K (25 to 150 °C), t_on = 5 s, t_off = 10 or 15 s (Sec. II-D, Table II). Failure criterion: a 20 % rise of ΔT_j (Sec. II-F).
- Findings:
  - Cycles to failure (Table III): type A 8,638 to 200,000 (one not failed); type B 74,174 to 81,009 (first set) and 28,111 to 40,004 (second set); type C 2,001 to 140,042 (first set) and 21,002 to 55,313 (second set).
  - The spread within one type reaches a factor of 25 (type A) and 70 (type C); only a factor of about 3.4 is explained by the different ΔT_j of the samples (Sec. III-B).
  - The three Si IGBTs reached 200,000 cycles "without signs of degradation", and the test was stopped (Sec. III-B).
  - Failure modes differ by maker: bond-wire failure (type A), degradation of the die itself with higher R_DS(on), gate leakage and lower breakdown voltage (type B), reversible R_DS(on) rise (type C); no die-attach (solder) damage was found in any type (Sec. III-C, Table III).
  - Three samples per set "do not allow quantitative statistical evaluation" (Sec. II-C). The authors conclude that the SiC MOSFETs "are not as mature as Si IGBTs" (Sec. IV).
- Use here: evidence that SiC MOSFET life under power cycling had a much larger spread than Si IGBT life in 2018, at one large swing, in discrete packages. No Weibull shape can be fitted from three samples (the authors' statement). Discrete TO-247 devices are not traction modules, so the numbers do not transfer to a bus inverter (our reading).

### T5. Wang, H., Liserre, M., Blaabjerg, F., "Toward Reliable Power Electronics: Challenges, Design Tools, and Opportunities", *IEEE Industrial Electronics Magazine* 7(2), 17-26, 2013, DOI 10.1109/MIE.2013.2252958

- What it is: a peer-reviewed magazine article (Aalborg University). Read in the accepted manuscript held in the project: `literature/WangLiserreBlaabjerg2013 - Toward reliable power electronics.pdf` (36 pages: text on pp. 1-18 of the manuscript, one figure per page after).
- Evidence basis: text read in full; Figs. S2a and S2b rendered (manuscript pp. 33-34); the other figures not rendered.
- Findings:
  - Temperature, vibration and humidity are "the three major" stressors of power electronic components; a US Air Force (AVIP) investigation of the 1980s, carried by a ZVEI handbook of 2008, gives the failure sources of electronic equipment as temperature (steady and cyclic) 55 %, vibration and shock 20 %, humidity and moisture 19 %, contaminants and dust 6 % (Callout 2 and Fig. S2b, manuscript pp. 14 and 34).
  - In one survey, the failures of power electronic components split into capacitors 30 %, printed circuit boards 26 %, semiconductors 21 %, solder joints 13 %, connectors 3 %, others 7 % (Fig. S2a, manuscript p. 33; their ref. [S7], an ECPE tutorial of 2007).
  - For IGBT modules, fatigue from temperature cycling is the dominant mechanism, at the baseplate solder, the chip solder and the wire bonds (Sec. III-D, manuscript p. 8).
- Use here: one peer-reviewed statement that humidity is a real stressor of power electronics, next to temperature cycling. The shares are for electronic equipment in general, from the 1980s, and say nothing on a parked vehicle. They give no rate of ageing per day at rest.

### T6. Drexhage, P., Puukko, J. (Semikron Danfoss), *Effect of Humidity and Condensation on Power Electronics Systems*, Application Note AN 16-001, revision 03, 18 Nov 2026

- What it is: a maker's application note, from the maker of the reference IGBT inverter. URL: https://assets.danfoss.com/documents/latest/444206/AB501642557477en-000201.pdf (25 pages; downloaded 11 Dec 2026).
- Evidence basis: read in full (text layer; the plots of Figs. 10-17 not rendered, their conclusions are in the text).
- Findings:
  - Power modules are not hermetic; water diffuses through the silicone gel (Sec. 3.1, p. 7).
  - Two effects of humidity: a lower blocking voltage, and corrosion of the chip-edge passivation. The corrosion acts "with applied voltage and humidity" and is "a long-term aging effect", tested by H3TRB and HV-H3TRB (80 % of the rated blocking voltage) (Sec. 3.1, p. 7).
  - The resulting failures "are usually catastrophic". Signs of a humidity failure include failure at no or low load, failure in the morning or evening, and failure "during start-up after long periods of downtime" (Sec. 3.1, p. 7).
  - "Many power electronic systems have long periods of standby operation where a high voltage is present on the DC link"; discharging the DC link in standby "could improve lifetime" where this corrosion occurs (Sec. 5.8, p. 20).
  - Recommendation: for a system that has been inoperative for more than 8 hours, apply coolant at least 5 °C above the ambient air for 1 hour before the high voltage (above 50 V DC) is applied (Sec. 5.3, p. 18).
  - Sealed enclosures (IP65 or higher) can reach a high relative humidity inside when the temperature changes (Sec. 4.3, p. 9).
  - An additional junction-temperature swing of 10 °C "reduces the module power cycling ability by a factor of 4 to 5" (Sec. 5.1, p. 16).
  - The note gives **no rate** of humidity ageing (per day, per hour at rest) and no failure rate.
- Use here: the maker's own account of the ageing of a module at rest. Corrosion needs humidity and a voltage on the DC link; condensation risk is highest after long downtime. So a bus parked with its high-voltage system switched off does not accumulate this corrosion, while a bus whose DC link stays charged in the depot (for example during charging, if the inverter is not disconnected) can (our reading). Neither case gives a number for the damage model; a humidity failure is a sudden event, not a share of the Miner sum (our reading).

### T7. Ricardo (for the ICCT), *E-Truck Virtual Teardown Study, Final Report*, 11 Jun 2021 (published by the ICCT in Jan 2022)

- What it is: a consultancy study in slides (Ricardo Strategic Consulting, project C023095) for the International Council on Clean Transportation (ICCT): cost and weight of a Class 8 battery-electric truck tractor in the USA, from Ricardo's databases, supplier quotes and 16 interviews (slides 3, 6). URL: https://theicct.org/wp-content/uploads/2022/01/Final-Report-eTruck-Virtual-Teardown-Public-Version.pdf (62 slides; downloaded 11 Dec 2026). The lead "ICCT/Ricardo eTruck teardown" of `component_inverter.md`, Section 6.
- Evidence basis: read in full (text layer; the charts were not rendered, the numbers come from the slide text).
- Findings:
  - **No inverter-only price.** The electric drive unit (motor, inverter, transmission; one inverter, one permanent-magnet motor) of 350 kW continuous costs 65 / 82 / 100 US$ per kW (low / average / high), that is 22,750 / 28,700 / 35,000 US$, as a supplier price to the truck maker; cooling, brackets and installation not included (slide 42).
  - Inverters "are predominantly Si today [2021]. It will be a mix of Si and SiC in 2025, but by 2030 almost all will be SiC" (slide 58, industry expert opinion).
  - The electric drive price is expected to fall by about 57 % by 2025 (slides 8, 58).
  - Retail price equivalent (RPE) multiplier of heavy trucks: 1.36 to 1.42 on the direct cost (slide 11).
- Use here: a bound on the price of a heavy-vehicle drive, not of its inverter alone. It shows a practice (one consultancy's estimate), not an established price. It confirms the shift from Si to SiC in heavy vehicles as an expectation of 2021.

### T8. MAN Truck & Bus, press release *More flexible, more efficient, safer: MAN eBuses to feature new batteries from in-house production from 2025*, Busworld Europe, Oct 2025

- What it is: a maker's press release (Word file of the Busworld press area), file name dated 3 Oct 2025. URL: https://brussels.busworld.org/sites/europe/files/2025-10/03_251003_MAN_BW_eBus_Model_Year_2025_EN%5B1%5D.docx (downloaded 11 Dec 2026).
- Evidence basis: read in full (2 pages of text).
- Findings:
  - Almost 3,000 Lion's City E buses produced since 2019, over 100 million km; 670 sold in the first half of 2025 (p. 1).
  - Model year 2025: MAN batteries from Nuremberg; 356 or 445 kWh for the 12 m bus (p. 1).
  - "The electric motor and transmission come from the TRATON GROUP"; the electronics platform of model year 2024 comes from MAN's trucks; "all important components" now come from within the group (p. 2).
  - The release names **no** inverter, no inverter maker and no semiconductor type.
- Use here: the inverter type of the MAN Lion's City E is not stated in this source (negative claim for this release only, read in full).

### T9. Allison Transmission, Service Information Letter SIL 01EP15 Rev. E, *Replacing SKiM Module and GATE Drive Card Inside the Dual Power Inverter Module 2 (DPIM2)*, October 2017 (filed with the US NHTSA as MC-10123188)

- What it is: a maker's service document for the hybrid bus drive H 40/50 EP, filed with the US National Highway Traffic Safety Administration (NHTSA). URL: https://static.nhtsa.gov/odi/tsbs/2017/MC-10123188-9999.pdf (52 pages; downloaded 11 Dec 2026). Revisions A (Feb 2016) and C (Jun 2017) of the same letter were downloaded but not read.
- Evidence basis: read in full (text layer; the photos not rendered).
- Findings:
  - The DPIM2 holds two inverters (A and B); each phase of each inverter has one Semikron SKiM 5 module, an IGBT module, with its gate-drive card (p. 2, Table 1; component overview in the attachment after p. 52).
  - The service kit (P/N 29556119) for one SKiM module and its gate-drive card "eliminates the need for a complete DPIM2 replacement under certain failure conditions" (p. 1).
  - The module is replaced after a diagnosis: fault codes (DTC 7730, 8001) or saturation faults of one IGBT, and resistance and diode checks out of specification (pp. 3-5). The repair is approved by the maker's service engineering (p. 3).
  - The inverter must be removed from the bus before the module is replaced; the repair is excluded if there is smoke or water damage (p. 4). After the repair, the cooler circuit is leak-tested (pp. 24-26, 33-34).
  - The letter gives **no** cost, no labour time and no failure rate.
- Use here: evidence of one practice: module-level exchange of a failed IGBT module in a bus inverter, as a corrective repair. It shows that a module exchange exists for at least one bus drive; it does not show it as general practice (our reading). The exchanged module is new; the other modules keep their damage.

## 2. The two types

Type **Si-IGBT**: silicon IGBT power modules with sintered chips, as in the Semikron SKAI 2 HV inverter (the reference type of `component_inverter.md`). Type **SiC-MOSFET**: silicon-carbide MOSFET power modules, as in the two inverters of the ZF AxTrax 2 LF axle of the 2026 eCitaro.

"CI-Sn" is source Sn of `component_inverter.md`; "Tn" is an entry of Section 1 of this file.

| Item | Si-IGBT | SiC-MOSFET |
|---|---|---|
| Power-cycling life model | N_f of the maker's model, sintered-chip set: A0 = 2.05e11, A1 = 60, T0 = 38 K, λ = 17 K, α = -4.3, E_a = 2.54e-20 J, C = 1.44, γ = -1.21, k_thickness = 1; curves at 15 % failure probability, EOL at +20 % forward voltage (CI-S5, Table 3 and Secs. 1.2, 2.1; read in full) | The same model with k_thickness = 0.33 "for SiC devices up to 1200 V" (CI-S5, Sec. 2.5; read in full). One peer-reviewed study applies a Si model (CIPS 2008) unchanged to a SiC module (T1, Sec. III-E; read in full): a practice, not an established SiC model |
| Range of the test data | ΔT_j 30-63 K in inverter tests, 50-120 K in DC tests (CI-S5, Sec. 1.4) | The same data base includes SiC devices (CI-S5, Sec. 1.4); the record of CI-S5 gives no separate range for them |
| Failure mode described | Chip-solder (die-attach) fatigue, bond-wire heel crack or lift-off, top metallization; not baseplate solder (CI-S5, Sec. 1) | The package is "identical" to that of Si IGBT modules, with the same bond-wire and die-attach failures (T1, Sec. I). Discrete SiC MOSFETs also failed by degradation of the die (R_DS(on) rise, gate leakage), with no die-attach damage (T4, Sec. III-C). Chip-level mechanisms: gate oxide, body diode (T2, Sec. 2.1; master's thesis) |
| Swing per stop of a bus or heavy vehicle | No source read. The maker gives 51 K for one hard acceleration and braking of a vehicle that is not a bus (CI-S12) | No source read. A car study found 3.4-7.8 K for SiC MOSFETs against 11.2 K for a Si IGBT on WLTC (CI-S11, Table 5.1). At equal power rating, SiC chips are smaller and can see larger swings (T1, abstract and Sec. I) |
| Damage of SiC against Si | - | 19 to 62 times less damage per run of a car drive cycle (our computation from CI-S11, Tables 5.1-5.2). At equal swing, the maker's model gives 3 times more damage (CI-S5, Sec. 2.5) |
| Weibull shape k of module life | 13.5-24 for one industrial module at 81 K (our computation from CI-S6, Table IV); about 4-5 from the spread of the maker's tests at 30 K (our reading of CI-S5, Fig. 3) | No source read gives k. Discrete SiC MOSFETs spread by a factor of 1.1 to 70 within sets of three at 125 K (our computation from T4, Table III); Si IGBTs did not fail by 200,000 cycles (T4, Sec. III-B). Too few samples for a fit (T4, Sec. II-C) |
| Ageing at rest (idle or depot) | Humidity corrodes the chip passivation only "with applied voltage and humidity"; failures are "usually catastrophic"; the risk is highest at start-up after long downtime (T6, Secs. 3.1, 5.3, 5.8; read in full). No rate given (T6). Humidity is 19 % of the failure sources of electronic equipment in a survey of the 1980s (T5, Fig. S2b) | The same package and gel (T1, Sec. I), so the same mechanism applies (our reading). No SiC-specific rate found |
| Price of an inverter | Prototype parts of a 120 kW bus inverter with Si IGBTs: 1,393 US$ (our sum of T3, Table 3; production cost of a very small prototype batch, paper of 2021). Heavy-truck drive (motor, inverter, transmission), 350 kW: 65-100 US$/kW (T7, slide 42; 2021) | Prototype parts of the SiC version of the same inverter: 2,512 US$, 1.8 times the Si version (our sum of T3, Table 3) |
| Repair options | Exchange of one failed IGBT module (Semikron SKiM) and its gate-drive card inside a hybrid-bus inverter, as a corrective repair (T9, pp. 1-4; read in full). No cost given | No source read on a module exchange. The ZF axle has two stand-alone inverters (CI-S7, p. 2), so one inverter can be exchanged (our reading) |
| Buses that use it | SKAI 2 HV in "tens of thousands" of commercial vehicles, mainly city buses (CI-S2), and in more than 50,000 inverters for Chinese city buses (CI-S13); no bus model named. Allison H 40/50 EP hybrid buses (DPIM2 with SKiM IGBT modules, T9). Heavy-truck inverters "predominantly Si" in 2021 (T7, slide 58) | eCitaro 12 m and G, 2026 data sheet, with the ZF AxTrax 2 LF axle and its two 800 V SiC inverters (CI-S1, p. 6; CI-S7, pp. 2, 5-7). Heavy-truck inverters "almost all" SiC by 2030, an expert expectation (T7, slide 58) |
| Not stated | The inverter type of the MAN Lion's City E (T8, read in full) and of the eCitaro with the older ZF AVE 130 axle (CI-S1, limits: a lead only) | Same |

## 3. Parameters for the model

The symbols are those of Eq. (cs_inverter), μ_jk = δ_stop G_j s_j L_jk F_k, and Eq. (cs_inv_tau) of the scoping document. The conditions of the scoping document hold for both types: two cycles per stop, T_j,min = 60 °C, t_on = 10 s, x_j = g θ↑_j / a with a = 1.0 m/s². The script `case_study/scripts/inverter/sic_params.py` computes the values. It evaluates Eq. (cs_nf) with the parameters of the table below; we checked that it gives N_f(40 K) = 5.59e6 and δ_stop = 3.58e-7 for the Si type, as in the scoping document. From G_j = 1.76 (line 31) and 1.30 (line 83) at 40 K, it recovers x_31 = 0.229 and x_83 = 0.144, and recomputes G_j at the SiC swing.

| Parameter | Si-IGBT | SiC-MOSFET | Mark and derivation |
|---|---|---|---|
| N_f parameters | Sintered set, k_thickness = 1 | Sintered set, k_thickness = 0.33 | Source: CI-S5, Table 3 and Sec. 2.5. The sintered set for SiC is our choice: the note gives no SiC module family |
| ΔT_ref (swing per stop, flat road) | 40 K | Central 22.6 K (range 21.3-24.0 K); conservative case 40 K | Si: our estimate of the scoping document (calibrated to 60,000 h, CI-S2). SiC central: our estimate, the swing at which one SiC stop takes 34 times less damage than one Si stop (34 = geometric mean of 19 and 62, CI-S11); the range matches 62 and 19. SiC conservative: equal swing, the direction of T1 |
| δ_stop = 2 / N_f(ΔT_ref) | 3.58e-7 | Central 1.05e-8 (5.8e-9 to 1.9e-8); conservative 1.09e-6 | Our computation |
| G_j, line 31 / line 83 | 1.76 / 1.30 | Central 3.50 / 1.93; conservative 1.76 / 1.30 | Our computation; the curve is steeper at small swings, so the grade matters more for SiC |
| F_k per ±10 K of coolant | 1.15 / 0.86 | 1.16 / 0.85 (central); 1.15 / 0.86 (conservative) | Our computation with E_a of CI-S5 |
| Mean increment per weekday, line 31 / line 83 | 4.32e-4 / 1.39e-4 | Central 2.5e-5 / 6.1e-6; conservative 1.31e-3 / 4.21e-4 | Our computation: the scoping values times (δ_stop G_j)_SiC / (δ_stop G_j)_Si |
| Weibull shape k | 5 (13.5 as alternative) | 3 (5 as alternative) | Si: scoping document (CI-S5, CI-S6). SiC: our estimate; T4 found a larger spread for SiC than for Si, so a smaller k than for Si |
| τ (1 % unit failure on the 15 % curve) | 0.573 (k = 5); 0.814 (k = 13.5) | 0.395 (k = 3); 0.573 (k = 5) | Our computation with Eq. (cs_inv_tau) |
| Days to τ at the weekday rate, line 31 / line 83 | 1,330 / 4,120 (τ = 0.573) | Central about 15,600 / 65,000 (τ = 0.395), that is never within a bus life; conservative 300 / 940 (τ = 0.395) | Our computation |
| Idle increment (depot days) | 0 | 0 | Our choice: no source gives a rate (T6); humidity failures are sudden, not a share of the Miner sum (T6, Sec. 3.1) |
| ρ (repair) | 0 | 0 | Our estimate. The only repair found is the corrective exchange of a failed module (T9); it does not lower the damage of the other modules, so it is not a proportional repair |
| Replacement | New inverter, or all its power modules; μ_new = 0 | New inverter; μ_new = 0 | Si: T9 shows module exchange in one bus drive. SiC: no source on module exchange |
| C_rep (inverters of one bus, 360 kW) | About 5,700-8,600 US$ | About 10,200-15,400 US$ | Our estimate: prototype parts per kW of T3 (11.6 and 20.9 US$/kW) times 360 kW (the eCitaro's continuous power, CI-S1, p. 6) times a price multiplier of 1.36 (heavy trucks) to 2.05 (cars) (T7, slides 11-12). Without labour and downtime; prices of 2020-2021 |
| C_R | - | - | No repair |
| Support b of the increment | 1.725 μ | 1.74 μ (central); 1.725 μ (conservative) | Scoping document: worst day with 1.5 times the stops and a coolant 10 K warmer, so b = 1.5 F_k(+10 K) μ (our computation for SiC) |

Notes on the table:

- **The SiC level is the least certain number in the file.** At the central swing the weekday increment is 17 (line 31) to 23 (line 83) times below the Si level; at the conservative swing it is 3 times above. The two cases rest on two sources that point in opposite directions (CI-S11: smaller swings for SiC in a car; T1: larger swings at equal power rating). We recommend the central case for the SiC buses of the case study, and the conservative case as the sensitivity case in which the SiC inverter limits the schedule.
- **The central SiC swing lies below the lowest swing of the maker's tests (30 K, CI-S5, Sec. 1.4)**, so the low-swing extension of the model is extrapolated there; downhill stops (swing 17-19 K) are further below.
- **The C_rep values are an order of magnitude.** They rest on the parts cost of a 120 kW prototype (T3), not on a market price of a bus inverter. No source read gives the price of a bus inverter or of its power module.

## 4. Could not obtain

### 4.1 Values that no source read gives (11 Dec 2026)

| Missing value | Why it matters | How to fill it |
|---|---|---|
| Junction-temperature swing per stop of a bus inverter, Si or SiC | Sets the level of the damage; for SiC the two cases of Section 3 differ by a factor of 50 to 70 | A bus mission-profile simulation with the module data of the actual inverter; or the inverter's temperature log (ZF Data Solutions, CI-S7) |
| Weibull shape of SiC traction modules | Sets τ of the SiC type (0.395 at k = 3, 0.573 at k = 5) | Maker qualification data; the PCIM 2024 study below |
| Price of a bus inverter or of its power module, and the labour and downtime of an exchange | Sets C_rep; the values of Section 3 are an order of magnitude | Quotes from ZF, Daimler Buses or Semikron Danfoss service; operator workshop records |
| Rate of ageing at rest (humidity, DC link live in the depot) | Would give a depot-day increment | Whether the DC link of the eCitaro stays charged during depot charging (Daimler Buses); maker H3TRB data |
| Inverter type of the MAN Lion's City E and of the eCitaro with the ZF AVE 130 axle | Assigns a type to these buses | Ask MAN and ZF; T8 and CI-S1 do not state it |

### 4.2 Documents not read

| Document | Status | Why it looks worthwhile |
|---|---|---|
| Hanf et al., power cycling of 3.3 kV SiC MOSFETs and humidity-induced degradation, *Solid State Phenomena* 360, 195, https://www.scientific.net/SSP.360.195.pdf | Could not read: HTTP 403 to the download and to the fetch tool (11 Dec 2026). Authors and year not checked; the details come from a search snippet only | The snippet says an earlier study found Si IGBTs lasting up to five times longer than 1.2 kV SiC MOSFETs in identical packages. That would check the factor 0.33 of CI-S5. Can you retrieve it? |
| "Power Cycling of 1.7kV Multi-Chip Power Modules – SiC MOSFETs vs Silicon IGBTs", PCIM Europe 2024, https://vde-verlag.de/proceedings-en/566262269.html | Not attempted (VDE Verlag sells the proceedings) | Modules, not discrete devices, SiC against Si at 80-100 K, with the spread between samples: a source for the Weibull shape of SiC modules |
| "Benefits of Using the New 1200V Si IGBT and SiC MOSFET Modules for E-Bus Applications", PCIM proceedings, https://vde-verlag.de/proceedings-en/565822271.html | Not attempted (VDE Verlag) | A comparison of Si and SiC modules for e-buses; it may give junction temperatures on a bus cycle |
| "Reliability and reliability investigation of wide-bandgap power devices", *Microelectronics Reliability*, 2018, DOI 10.1016/j.microrel.2018.07.001 | To fetch: ScienceDirect answers with a human-verification check, not passed. Authors not checked | A review of SiC reliability, likely with power-cycling results against Si |
| "Degradation assessment of 1.2-kV SiC MOSFETs and comparative study with 1.2-kV Si IGBTs under power cycling" (journal not checked) | Not attempted | A direct SiC-Si comparison under power cycling |
| NREL technical reports fy18osti/70550 and fy18osti/71331 | Could not read: the host www.nrel.gov did not resolve (11 Dec 2026). Titles not checked | They appeared in searches on SiC power-cycling life models |
| Toshiba, PCIM 2021 paper, https://toshiba.semicon-storage.com/content/dam/toshiba-ss-v2/master/en/company/technical-review/pdf/PCIM2021_1_en.pdf | Could not read: HTTP 403 (11 Dec 2026). Title not checked | A maker paper on module power cycling |
| Wolfspeed application note PRD-06379, *Environmental Considerations for Power Electronics*; Mitsubishi Electric, *Robust High Voltage IGBT Power Modules against Humidity and Condensation* (2019); Leppänen et al., *Microelectronics Reliability* 2021 (humidity failure of power diodes) | Not attempted | Further maker and peer-reviewed evidence on ageing by humidity, for the idle question |
| Wang, H., Blaabjerg, F., "Power electronics reliability" (2021), in `literature/` | Not read | A review that may quantify humidity and other stressors |
| Allison SIL 01EP15, revisions A (Feb 2016) and C (Jun 2017) | Downloaded, not read; revision E (T9) was read | Earlier versions of the same procedure; no new content expected |
