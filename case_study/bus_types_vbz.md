# The three battery-electric bus types of VBZ: data for the component models

Status: done (11 Dec 2026). Sections 1-5 filled: 16 source entries (B1-B16), the data per type, the
parameters for the model and the items not obtained. Next, if more work is wanted: the items of
section 5 (inverter of all three types; Hess battery; the Eurotransport test). Downloads of 11 Dec 2026
(folders `01`-`46`) are not kept in the repository; the scripts are in `case_study/scripts/bus_types/`.

This file gives the data of the three battery-electric city bus types of VBZ (Verkehrsbetriebe Zürich),
so that each type can enter the degradation models of the traction battery, the tires and the inverter.
It adds to `bus_types.md` and does not repeat it: a fact already there is cited as "bus_types.md, V2"
(and so on).

The three types, as VBZ lists them (VBZ page *Batteriebusse*, read 9 Nov 2026 and again 11 Dec 2026;
source B1 below):

1. HESS lighTram 10 Plug, 10.80 m, 15 buses;
2. MAN Lion's City 12 E (VBZ: "12CE"), 12.20 m, 480 kWh, 22 buses;
3. MAN Lion's City 18 E (VBZ: "18CE"), 18.10 m, 640 kWh, 22 buses.

## Terms used

- **VBZ**: Verkehrsbetriebe Zürich, the city transport operator of Zurich.
- **BEB**: battery-electric bus, a bus that runs on its traction battery only.
- **NMC**: lithium nickel manganese cobalt oxide, a cathode chemistry of lithium-ion cells.
  **LTO**: lithium titanate, an anode material of other lithium-ion cells.
- **Pack**: a battery housing with its own cooling and electronics; it holds several **modules**, and
  each module holds several **cells**.
- **Nominal (installed) energy**: the energy of the new battery between full and empty, as the maker
  states it. **Usable energy**: the part that the battery management lets the bus use.
- **DoD** (depth of discharge): the share of the nominal energy taken out between two charges.
- **SoC** (state of charge): the energy left in the battery, as a share of the nominal energy.
- **IGBT** (insulated-gate bipolar transistor): the silicon power switch of most traction inverters.
  **SiC**: silicon carbide, a semiconductor for power switches with lower losses than silicon.
- **Inverter**: the power converter that turns the battery's direct current into the alternating
  current of the traction motor, and back when the bus brakes.
- **PSM** (permanent-magnet synchronous motor).
- **Regenerative braking**: the motor works as a generator and charges the battery when the bus brakes.
- **HVAC**: heating, ventilation and air conditioning. **Heat pump**: a device that moves heat from the
  outside air into the bus with less electric energy than a resistive heater.
- **SORT** (Standardised On-Road Test cycles of UITP, the International Association of Public
  Transport): three standard driving cycles for buses; SORT 1 is heavy urban, SORT 2 easy urban,
  SORT 3 suburban.
- **CCS** (Combined Charging System): the European charging plug for direct current (DC).
- **M3**: the vehicle class of buses with more than 8 passenger seats and a gross mass above 5 t.
- **ECE R100**: the UN regulation on the electrical safety of battery vehicles.
- **HVO** (hydrotreated vegetable oil): a renewable diesel fuel.
- **ZVV** (Zürcher Verkehrsverbund): the public-transport authority of the canton of Zurich.
- **BFE** (Bundesamt für Energie): the Swiss Federal Office of Energy. **BFH**: Bern University of
  Applied Sciences.
- **Empty mass** (German *Leergewicht*): in the Swiss register, the ready-to-use vehicle with a driver of
  75 kg (bus_types.md, V8). **Gross mass**: the largest mass with which the bus may run.
- **Swiss register** (IVZ, *Informationssystem Verkehrszulassung*): the Swiss vehicle stock data
  (bus_types.md, V7; extract in `data/best_ebus_rows.tsv`). **Type approval** (TG,
  *Typengenehmigung*): the Swiss approval of a vehicle type (bus_types.md, V4).
- **Evidence basis**: *read in full*, *read in part* (with the pages), or *not read*.
- "Source" in section 4 means a value that a document read here states; "our estimate" means a value
  that we derive or assume.

## 1. Summary

### 1.1 Main values

| | HESS lighTram 10 Plug | MAN Lion's City 12 E | MAN Lion's City 18 E |
|---|---|---|---|
| Buses at VBZ; garage | 15; Hardau | 22; Hardau | 28 (VBZ page: 22); Hardau |
| Empty mass, registered (driver included) | 12,350-12,450 kg | 14,750-14,900 kg | 22,400-22,600 kg |
| Places (VBZ / register total) | 60 / 83 | 67 / 76-78 | 103 / 112-113 |
| Battery | 333 or 349 kWh, chemistry n/a | 480 kWh NMC, 6 packs; 312 kWh usable | 640 kWh NMC, 8 packs (ours); 416 kWh usable (ours) |
| Motor | Siemens PSM, 230 kW | central PSM, 160 / 240 kW | two central motors, 267 kW continuous |
| Inverter | n/a | n/a | n/a |
| Tires | 275/70R22.5 or 305/70R22.5 | 275/70R22.5 | 275/70R22.5 |
| HVAC | heat pump | heat pump, electric heaters, diesel heater | as 12 E |
| Measured energy use | none | 1.59 kWh/km (VBZ, winter); 0.66 kWh/km (Munich, spring) | none |

Sections 3 and 4 give every value with its source.

### 1.2 Is the HESS lighTram 10 Plug usable?

- **Verdict: usable only with our estimates of the battery chemistry and of the nominal energy, and with
  the pack count unknown; it is the least documented of the three types.**
- **Documented:** size, registered empty mass, approved axle loads, places, tire sizes, motor power,
  heat pump, charging, garage and first lines (sections 3.1, 4.1).
- **Not documented:** battery chemistry, pack layout, usable energy, cell maker, inverter, and any
  measured energy use. The battery energy itself has two values (333 and 349 kWh) and the sources do not
  say whether either is installed or usable energy.
- **For comparison:** the inverter is undocumented for all three types, so the Hess is not worse there.
  The gap that matters is the battery: chemistry, pack count and usable energy are sourced for the MAN
  12 E and missing for the Hess.

### 1.3 Proposed alternative, if the battery model must rest on sources

**MAN Lion's City 10 E** (10.5 m), as the third type instead of the Hess. Reasons:

- It is the same MAN platform as the two other VBZ types: bus_types.md, V6 says that it is built from
  "Baukasten des Lion's City 12 E" (the kit of the Lion's City 12 E). So one battery family (80 kWh NMC
  packs of model 36.26615-6007, about 550 kg each) and one drive family cover all three types.
- Its data are sourced: length 10,575 mm, 320 or 400 kWh NMC on the roof, 160 kW continuous and 240 kW
  maximum, technical gross mass 20,000 kg, at most 33 seats (B11 p. 21); 4 or 5 packs (bus_types.md, V6);
  Swiss approval 2MA448 with wheelbase 4,395 mm, axle limits 6,300-8,000 and 11,600-13,000 kg, tires
  275/70R22.5 (B7, addendum).
- It runs in Switzerland: 25 buses registered on 1 Nov 2026, 13,140-13,800 kg empty, among them 13 in
  canton BS (Basel) (`data/best_ebus_stats.txt`, approval 2MA448).
- Limits: it does not run at VBZ; its inverter and energy use are as undocumented as those of the 12 E;
  buses registered from 2025 may carry the later 89 kWh packs (bus_types.md, V2; not checked per bus).

The type that `bus_types.md` ranks first, the Mercedes-Benz eCitaro 12 m, has the most complete battery
data, but it is a 12 m bus, it does not run at VBZ, and its inverter in Swiss service is also
undocumented (bus_types.md, section 2.3). So for a VBZ case study we recommend: **keep the Hess if the
real VBZ fleet mix matters, with the estimates of section 4.1; otherwise use the MAN Lion's City 10 E.**

## 2. Source entries

Sources are numbered B1, B2, ... Downloads were kept during the session in one folder per
download, `research_bus\NN`; they are not in the repository.

### B1. VBZ, web page *Batteriebusse* (battery buses), modified 1 Sep 2025

- **Reference.** Verkehrsbetriebe Zürich, https://www.stadt-zuerich.ch/vbz/de/die-vbz/fahrzeuge/busse/batteriebusse.html
  (page metadata "lastModified": 1 Sep 2025). Downloaded 11 Dec 2026 (`research_bus\01`, 26,839 bytes).
  In the project bibliography as `VBZ2025Batteriebusse`.
- **Evidence basis.** Read in full. The page holds one table "Technische Daten" (technical data) per
  type; the tables sit in the page source as data attributes, so a plain text extract shows only the
  headings. Script `case_study/scripts/bus_types/stzh_tables.py`.
- **Nature.** The operator's own fleet page. No battery chemistry, mass, tires, motor power or energy use.

| Item | HESS lighTram 10 Plug | MAN Lion's City 12CE | MAN Lion's City 18CE |
|---|---|---|---|
| Year built ("Baujahr") | 2022 | 2022 | 2022 |
| Number ("Stückzahl") | 15 | 22 | 22 |
| Fleet numbers | 340-354 | 636-657 | "500-503 / 474 - 497" |
| Length; height; width | 10.80 m; 3.30 m; 2.55 m | 12.20 m; 3.32 m; 2.55 m | 18.10 m; 3.32 m; 2.55 m |
| Maximum speed | 80 km/h | 85 km/h | 85 km/h |
| Drive ("Antrieb") | "elektrischer Antriebsmotor Siemens" (electric traction motor, Siemens) | "elektrischer Antriebsmotor" (maker not named) | same as 12CE |
| Battery | not stated | "Batteriekapazität 480 kWh" | "Traktionsbatterie 640 kWh" |
| Charging | depot charger, 100 kW, CCS type 2 socket | depot charger, 100 or 150 kW, CCS type 2 | same as 12CE |
| Charging stations | Siemens AG | Siemens AG | Siemens AG |
| Doors; wheelchair places | 2; 1 | 3; 2 | 3; 2 |
| Places "(kundenoptimale Auslastung)" (at the load that is best for the customers) | total 60: 26 seats, 34 standing | total 67: 31 seats, 36 standing | total 103: 43 seats, 60 standing |
| Climate | "Vollklimaanlage automatisch geregelt" (full air conditioning, automatic control) | same | same |

- **Remarks.**
  - The fleet numbers of the 18CE are 4 + 24 = 28 numbers for "22" buses. The Swiss register has 28
    Lion's City 18 E in the city of Zurich (bus_types.md, V7). The count 22 on the page is probably out
    of date (our reading); section 3 uses 28.
  - The page does not say whether 480 and 640 kWh are installed or usable energy. B9, B10 and B11 show
    that they are the installed energy.
  - The capacity is stated at the "kundenoptimale Auslastung", not at the legal maximum; the page does
    not give the standing density behind it.

### B2. Carrosserie HESS AG, brochure *lighTram Plug. Electric buses unlike any other*, V13, 25 Sep 2023

- **Reference.** Carrosserie HESS AG, Bellach, English brochure, version "V13/25092023/MIB" (p. 7), 7 PDF
  pages (pp. 2-6 are double pages).
  https://www.hess-ag.ch/fileadmin/user_upload/Hess/Bus/lighTram/E-Bus/HESS_lighTram_Brochure_V13.0_EN_25092023MIB_Web.pdf
  (linked from the Hess page *lighTram*, https://www.hess-ag.ch/services/buses/lightram.html?L=2;
  downloaded 11 Dec 2026, 3,318,176 bytes, `research_bus\03`; the web page in `research_bus\02`).
- **Evidence basis.** Read in full: text layer of all 7 pages; the table on p. 6 also from a rendering,
  because the text layer jumbles its columns. The web page *lighTram* was read in full too: it has no
  technical data, only a short text per length and links to videos and to this brochure.
- **Nature.** Maker brochure of the battery-bus range "lighTram Plug" (10, 12, 18 and 19 m), one year after
  the VBZ buses were built. It describes the range, not the VBZ order.

Values for the lighTram 10 Plug (table "A lighTram Plug for every route", p. 6, right half):

| Item | lighTram 10 Plug | Location |
|---|---|---|
| Total capacity | "56 (+2)"; the other lengths are given at "6 P/m²" (6 standing persons per m²), the 10 Plug without a density | p. 6 |
| Length; width; height | 10.7 m; 2.55 m; 3.3 m | p. 6 |
| Doors | 1-2 or 1-2-2 | p. 6 |
| Bus body | aluminium system CO-BOLT (bolted, not welded) | p. 6; p. 5 |
| Motor | "Permanent magnet motors, liquid-cooled"; traction on axle 2 only | p. 6 |
| Battery | options from 300 kWh (minimal) to 510 kWh (maximal); all high-voltage batteries on the roof | p. 6; p. 5 |
| Charging | CCS2, 150 kW, 200 A DC; options: OppCharge pantograph 450 kW | p. 6 |
| Heating and cooling | heating 100 % electrical; cooling by an electric heat pump with refrigerant R407c (basic), CO2 (option) | p. 6 |
| Steering | electrohydraulic | p. 6 |
| Energy management | on-board energy management (standard); "Energy management plus", a self-learning route optimisation (option) | p. 4; p. 6 |
| Service offer | "Full-life (20-year) warranties on all vehicles"; service contracts of 10, 15 or 20 years; "Battery repair and replacement"; "Refurbishment after 10 years" | p. 6; p. 5 |

- **Not in the brochure.** Battery chemistry, cell maker, pack or module layout, usable energy, empty and
  gross mass, axle loads, tire size, motor power, inverter maker or semiconductor, energy use per km.
- **Limit.** The brochure gives a range of battery sizes, not the battery of the VBZ buses.

### B3. VBZ media releases on the battery-bus orders and deliveries, 2019-2024

- **References.** Verkehrsbetriebe Zürich, media releases on
  https://www.stadt-zuerich.ch/vbz/de/die-vbz/medien/medienmitteilungen/ + the path below + `.html`
  (all downloaded 11 Dec 2026, `research_bus\11` to `\16` and `\07`; the date is the one printed on the
  page):
  - B3a. 25 Sep 2019, *VBZ beschaffen Elektrobusse für Quartierlinien*, `2019/09/vbz-beschaffen-elektrobusse-fuer-quartierlinien`;
  - B3b. 20 Oct 2020, *Grünes Licht für Beschaffung von Batterie-Quartierbussen*, `2020/10/gruenes-licht-fuer-beschaffung-von-batterie-quartierbussen`;
  - B3c. 17 Mar 2021, *Erste Batterie-Gelenkbusse für die VBZ*, `2021/03/batterie-gelenkbusse`;
  - B3d. 6 Jul 2021, *VBZ beschaffen Elektro-Standardbusse*, `2021/07/vbz-beschaffen-elektro-standardbusse`;
  - B3e. 7 Apr 2022, *Die neuen Batterie-Quartierbusse der VBZ sind da*, `2022/04/die-neuen-batterie-quartierbusse-der-vbz-sind-da`
    (the same text is also served under `2022/04/batterie-quartierbusse`);
  - B3f. 4 Jun 2024, *VBZ testen mit «Swiss eBus plus» einen neuen Batterie-Elektrobus*, `2024/06/vbz-testen-mit--swiss-ebus-plus--einen-neuen-batterie-elektrobus`.
- **Evidence basis.** All six read in full (web text).
- **Nature.** Official releases of the operator. They give the order history, the battery size as
  ordered, and the first lines of each type.

| Release | Type | Findings |
|---|---|---|
| B3a | 8 neighbourhood buses (type not named) | First VBZ order of battery buses; use from 2021 on the "Quartierbuslinien" (neighbourhood lines) 35, 38, 39 and 73. Each bus is charged in the garage Hardau with up to 150 kW. |
| B3b | 8 neighbourhood buses | The buses are midibuses "des Typs «e.City Gold» des portugiesischen Herstellers Caetano", 10.7 m, sold in Switzerland by Carrosserie HESS AG; traction battery of **349 kWh**; lines 35, 38, 39, 73 from end of 2021; saving over 150,000 litres of diesel and about 400 t of CO2 per year. |
| B3c | 4 MAN Lion's City 18 E | First battery articulated buses, in service from early 2022 on the regional lines **161 and 165** (to Kilchberg and Rüschlikon); battery **640 kWh**; range "200 bis 270 Kilometern" (200 to 270 km) per charge; charged in the garage Hardau. |
| B3d | 15 MAN Lion's City 12 E | Service from autumn 2022 on the standard lines **66, 77, 78 and 99**; options for 29 more 12 E and 80 more articulated buses from MAN Truck & Bus Schweiz AG; battery size not stated; charged in Hardau. |
| B3e | 8 Hess neighbourhood buses; MAN | The eight buses, "von Carrosserie HESS AG in der Schweiz produziert" (produced by Carrosserie HESS AG in Switzerland), enter service on lines **35, 38, 39, 73 and partly 40**. Hardau gets 45 Siemens chargers in a first step: 30 of 100 kW, 15 of 150 kW; room for 75 battery buses. Four MAN articulated buses run on lines 161 and 165 since spring 2022; 15 MAN 12 m buses planned from autumn 2022; 21 more articulated buses to follow. |
| B3f | Swiss eBus plus (Hess) | A demonstration battery bus of the project "Swiss eBus plus" (Hess, VBZ, ETH Zürich, Bern University of Applied Sciences; funded by the Swiss Federal Office of Energy, BFE, until 2026) runs from September 2024 on the neighbourhood lines 35, 38, 39, 40, 42, 64 and 73. VBZ uses battery buses "Auf Quartier-, Standard- und Gelenkbuslinien" (on neighbourhood, standard and articulated-bus lines). The demonstration bus has no fossil auxiliary heater. |

- **Remarks.**
  - B3b names the Caetano e.City Gold. B4 names the Hess lighTram 10 Plug, and B3e says that Hess
    produced the buses, for what is the same order by every feature: 8 buses, 10.7 m, lines 35, 38, 39
    and 73, end of 2021, and the same saving (150,000 litres, 400 t CO2). No source read says how the two
    names relate: a change of the ordered type, or a Hess bus built on Caetano parts. The bodies differ
    in width (B15), so the delivered bus is not the Caetano as sold elsewhere (our reading). The battery
    size differs too: 349 kWh in B3b, 333 kWh in B5a.
  - The releases give the lines of the first deliveries. They do not say on which lines the later
    buses run (VBZ has 15 lighTram, 22 Lion's City 12 E and 28 Lion's City 18 E, B1 and bus_types.md, V7).

### B4. Carrosserie HESS AG, press release *HESS delivers battery-operated district buses to Zurich*, 16 Apr 2021

- **Reference.** Press release "HESS/16.04.2021/MIB", English, 2 pages.
  https://www.hess-ag.ch/fileadmin/user_upload/Hess/NEWS/Medienmitteilungen/Text_EN_HESS_News_HESS_liefert_Batterie-Quartierbusse_nach_Zuerich_16042021MIB.pdf
  (downloaded 11 Dec 2026, 299,987 bytes, `research_bus\06`).
- **Evidence basis.** Read in full.
- **Findings.** VBZ ordered eight "lighTram 10 Plug" district buses, 10.7 m, in service from end of 2021,
  charged in the garage Hardau when not in operation (p. 1). Saving of more than 150,000 litres of
  diesel and about 400 t of CO2 per year (p. 1). The release gives no battery size, mass, drive or
  tire data.

### B5. Urban Transport Magazine, two web articles on the Hess buses for VBZ, 2021 and 2022

- **References.**
  - B5a. Editorial UTM, *HESS will supply battery-powered midi buses to Zürich*, 19 Apr 2021,
    https://www.urban-transport-magazine.com/en/hess-will-supply-battery-powered-midi-buses-to-zurich/
    (`research_bus\09`).
  - B5b. C. Marquordt, *Hess LighTram electric buses for Grenchen and Zurich*, 12 Apr 2022,
    https://www.urban-transport-magazine.com/en/hess-lightram-electric-buses-for-grenchen-and-zurich/
    (`research_bus\08`).
- **Evidence basis.** Both read in full (web text). Trade web magazine, not peer-reviewed. B5a repeats
  the Hess release (B4) and adds the battery size and the routes without naming their source.
- **Findings.**
  - B5a: the "HESS lighTram 10Plug" buses have "traction batteries with a capacity of **333 kWh**",
    charged overnight in Hardau; routes "35, 38, 39, 40, 64, 73, 79 and 307".
  - B5b: the VBZ buses are "LighTram 10 Plu[g]", 10.7 m, on the district lines 35, 38, 39, 73 and partly
    40 (the text of B3e). Photo captions: VBZ bus no. 340, and a lighTram 10 Plug in the garage Hardau.
    The technical data in the article are those of the 12 m lighTram 12 Plug of Grenchen, not of the
    10 Plug.
- **Limit.** Among the sources read, the value 333 kWh appears in this trade article only; VBZ (B3b)
  gives 349 kWh. Neither says whether the value is installed or usable energy.

### B6. Swiss Federal Office of Energy (BFE), *Viel Komfort und wenig Strom beim Busfahren*, Sep 2023

- **Reference.** B. Vogel, for the BFE, research article "Stand: September 2023", 6 pages, German.
  https://pubdb.bfe.admin.ch/de/publication/download/11512 (downloaded 11 Dec 2026, 3,106,039 bytes,
  `research_bus\05`).
- **Evidence basis.** Read in full.
- **Findings.** HVAC can use as much electricity as the drive on cold winter days (p. 3). An ETH model
  (project ISOTHERM of the Institute for Dynamic Systems and Control, IDSC) gives 40-60 % less HVAC energy with a heat pump than with an electric heater
  (p. 5). The follow-up project "Swiss eBus Plus" (ETH Zürich, Bern University of Applied Sciences, Hess,
  VBZ) is to build by 2026 a long-range neighbourhood battery bus whose HVAC runs on the battery all
  year, "ohne die heute oft noch erforderliche Dieselzusatzheizung" (without the diesel auxiliary heater
  that is often still needed today) (p. 6).
- **Use here.** No data on the three VBZ types; it supports the remark that battery buses in Zurich may
  carry a diesel auxiliary heater.

### B7. ASTRA type approvals 2HB207, 2MA386, 2MA398 and 2MA453, all fields

- **Reference.** The file of bus_types.md, V4 (`TG-Automobil.txt`, ASTRA open data, last modified
  30 Jul 2026), downloaded again on 11 Dec 2026 (322,893,637 bytes, 210,673 records, `research_bus\24`).
  Every non-empty field of the four records printed with `case_study/scripts/bus_types/tg_records.py`
  (output `research_bus\24\tg_vbz_types.txt`).
- **Evidence basis.** The four records read in full (224 columns each). bus_types.md, V4 summarised
  them; the rows below are the facts that V4 does not give. One of them corrects V4.
- **Correction of bus_types.md, V4.** V4 says that the axle loads of the Lion's City 18 E (2MA398) are
  "not filled". The axle fields are empty, but remark 54 gives them: "A1= 7245 - 8000 kg; A2= 11500 -
  13000 kg; A3= 12500 - 13000 kg".

| Field | HESS lighTram BT-N1D (2HB207, 22 Apr 2022) | MAN Lion's City 12C electric (2MA386, 30 Apr 2020, extended 31 May 2023; 2MA453, 31 Oct 2023) | MAN Lion's City 18C electric (2MA398, 9 Feb 2021, extended 10 Aug 2022) |
|---|---|---|---|
| Kind; maker | bus, class M3; HESS AG, Bellach | bus chassis ("Fahrgestell") with factory body; MAN Truck & Bus, München | articulated bus; MAN Truck & Bus |
| Motor (field 25, 28, 29) | Siemens "1DB20* / 1CS2*"; 230 kW at 1,000/min; 3,000 Nm | Scania/MAN MG4115-1; 245 kW (2MA386) or 240 kW (2MA453) at 1,200/min | Scania/MAN MG4115-1, two motors: "160kW (A2) + 240kW (A3) = 400kW" |
| 30-minute power (remark 28) | 176 kW | 160 kW | 267 kW (107 + 160 kW) |
| Driven axle; gear ratio (fields 17, 18) | rear axle; one-speed, ratio 5.00-10.00 | rear axle; one-speed, 5.12 | axles 2 and 3; one-speed, 5.12-6.19 |
| Continuous brake (field 23) | "Rekuperation durch Elektromotor" (regeneration by the electric motor) | "Elektromotor im Generatorbetrieb" (motor as generator) | same as 12C |
| Length; width; height (fields 40-42) | 9,500-13,500 mm; 2,300-2,550 mm; 2,500-3,600 mm | not filled | 18,060 mm; 2,550 mm; 2,875-3,340 mm |
| Wheelbase (fields 44, 45) | 4,590-5,845 mm | 6,005 mm | 5,200 mm + 6,680 mm |
| Gross weight approved (field 53) | 21,200 kg | 17,900-20,000 kg | 30,000-31,000 kg |
| Axle loads approved | front 8,200 kg; rear 13,000 kg (field 54) | front 6,300-8,000 kg; rear 11,500-13,000 kg (field 54) | A1 7,245-8,000; A2 11,500-13,000; A3 12,500-13,000 kg (remark 54) |
| Tires; rims (fields 69, 70) | 275/70R22.5 on 22.5x7.50, or 305/70R22.5 on 22.5x8.25; rolling radius 465-476 mm | 275/70R22.5 on 7.50x22.5 or 8.25x22.5; rolling radius 460-479 mm | as 12C |
| Axles / wheel positions (field 14) | "2/4" | "2/4" | "3/6" |
| Empty mass (field 52) | 9,500-16,000 kg (range of the approval) | not filled: fixed at the inspection of each bus (remark 07/36/37/51) | not filled (same remark) |
| Wheelchair places (remark 37) | not stated | up to 2 | up to 3 |

- **Not in the records.** Battery (no field), inverter, HVAC, places (field 37 is 0 in all four).
- **Also read: 2MA448, MAN Lion's City 10C electric (5 Jan 2023)**, for the alternative type of section 1
  (output `research_bus\24\tg_2ma448.txt`): Scania/MAN MG4115-1, 240 kW at 1,200/min, 30-minute power
  160 kW; one-speed, ratio 5.12; regeneration by the motor; wheelbase 4,395 mm; gross weight
  17,900-20,000 kg; front axle 6,300-8,000 kg, rear axle 11,600-13,000 kg; tires 275/70R22.5.

### B8. Swiss register: the VBZ buses of the three types (extract of bus_types.md, V7)

- **Reference.** `data/best_ebus_rows.tsv` (one row per registered battery bus, ASTRA stock of
  1 Nov 2026; bus_types.md, V7). Rows with canton ZH and postcode "80.." (city of Zurich) counted with
  `case_study/scripts/bus_types/vbz_rows.py` on 11 Dec 2026.
- **Evidence basis.** Dataset counted (all 1,185 rows scanned). The register names no operator; that
  these rows are the VBZ buses is an inference (bus_types.md, V7), which the counts below support: 15,
  22 and 28 buses, the numbers of B1 (with 28 fleet numbers for the 18CE).

| Type | Buses (city of Zurich) | First registration | Registered empty mass (driver of 75 kg included) | Registered gross mass | Power | "Sitzplätze" / "Stehplätze" |
|---|---|---|---|---|---|---|
| HESS lighTram BT-N1D | 15 | 8 in 2022; 7 in 2024 | 12,350 kg (2022 buses); 12,450 kg (2024 buses) | 18,600 kg | 230 kW | 83 / 56 |
| MAN Lion's City 12C electric (2MA386) | 22 | 15 in 2022; 7 in 2023 | 14,900 kg (2022); 14,750 kg (2023) | 20,000 kg | 245 kW | 76 / 44 (2022); 78 / 46 (2023) |
| MAN Lion's City 18C electric (2MA398) | 28 | 4 in 2021-2022; 24 in 2023-2024 | 22,400 kg (4 first buses); 22,600 kg (24 later buses) | 30,000 kg (4 first); 31,000 kg (24 later) | 400 kW | 112 / 68 (4 first); 113 / 70 (24 later) |

- **The places fields: our reading.** bus_types.md, V7 reads the two numbers as seats plus standing
  places. That reading cannot hold: 113 seats would be twice the 60 seats that MAN gives as the maximum
  for the 18 m bus (bus_types.md, V2). The first number is probably the total of places and the second
  the standing places. Then the seats are the difference: 113 − 70 = 43 for the 18CE, 76 − 44 = 32 for
  the 12CE, 83 − 56 = 27 for the lighTram, against 43, 31 and 26 seats in B1 (the extra seat is
  probably the driver's). The ASTRA code table of the stock data (`Codetabelle_d-f-i.xlsx`, state
  2 Oct 2022, read in full, `research_bus\23`) defines codes only, not the places fields, so this
  reading is not confirmed by a definition.
- **Two batches per type.** The masses and places differ by batch: the first buses of each order and the
  buses delivered later (options of the MAN contract, B3d; a second Hess batch of 7 in 2024).
- **Side finding on trolleybuses.** The same code table lists the vehicle kinds "Trolleybus" (code 023)
  and "Gelenktrolleybus" (024). The stock file of 1 Dec 2026 (`BEST_ANDERE.txt`, streamed on 11 Dec 2026
  and counted by its column "Fahrzeugart", `research_bus\25`) holds no record of either kind; its bus
  kinds are only "Gesellschaftswagen" (7,916) and "Gelenkbus" (2,317). So the caution of
  bus_types.md, V7 stands: the stock data do not separate trolleybuses from battery buses.

### B9. Konzept, Hitz, Reick (2025), energy model of a battery bus checked on VBZ data

- **Reference.** A. Konzept, A. Hitz, B. Reick, "Development of a Simulation Model for Predicting
  Energy Consumption of Battery-Electric Buses", *SNE Simulation Notes Europe* 35(1), 49-53, 2025,
  DOI 10.11128/sne.35.sn.10728 (project key `Konzept2025`; entry T7 of `simulation_tools.md`). The copy
  read is the earlier download (scratchpad `downloads\sim\25`), copied to `research_bus\26`.
- **Evidence basis.** Read in full (5 pages, text layer); Table 1 and Figure 2 also from a rendering of
  p. 4. Peer-reviewed short note.
- **Findings for the MAN Lion's City 12 E of VBZ.**
  - "Only limited information is available about the battery installed in the MAN Lion's City, though it
    is known to be an **800 V system with 65 % of the 480 kWh battery capacity usable**" (Sect. 1.1).
    So VBZ's 480 kWh is the installed energy, and the usable energy is 0.65 × 480 = 312 kWh (our
    arithmetic).
  - "As the specific motors installed in the MAN bus are not known, the map of an asynchronous electric
    motor with similar power data is used" (Sect. 1). The authors did not have the motor data.
  - The VBZ monitoring records GPS position (5.3 samples per minute, no altitude), speed, outside
    temperature, heat-pump power, drivetrain power, auxiliary energy and state of charge (Sects. 1, 1.2).
  - The buses carry a heat pump and a diesel heater: "the installed diesel heater was often recorded
    as active (activated at temperatures below 7 °C)" (Sect. 1.2), in the winter data.
  - **Measured energy, winter, one round trip of 44 km** (line not named) (Table 1, "Real data"):
    drivetrain 57.07 kWh, HVAC (heat pump) 0.84 kWh, auxiliaries 11.98 kWh. Our arithmetic: 69.89 kWh in
    total, so **1.59 kWh/km** at the battery, of which 1.30 kWh/km for the drivetrain and 0.27 kWh/km for
    the auxiliaries; the diesel heater's energy is not included.
  - The model's state of charge deviates at most 1.4469 % from the measured one (Sect. 1.2, Figure 2).
- **Limits.** One trip, one season, line and passenger load not stated. Self-discharge and ageing are
  not modelled (Sect. 1.1).

### B10. TÜV SÜD Auto Service, *Confirmation of the MAN eBus Efficiency Run on 18/05/2021*, report 21-00140-CC-GBM-00

- **Reference.** TÜV SÜD Auto Service GmbH, Garching, report no. 21-00140-CC-GBM-00 for MAN Truck & Bus SE,
  signed Munich, 19 May 2021, 8 pages, English text (the file name ends in "_DE").
  https://www.man.eu/ntg_media/media/hr/content_medien/doc/bw_master/bus_1/TUeV_Bestaetigung_MAN_eBus_Efficiency_Run_DE.pdf
  answers HTTP 404 today (as in bus_types.md, section 4). The copy read is the Internet Archive snapshot
  of 12 Oct 2024:
  http://web.archive.org/web/20241012195026/https://www.man.eu/ntg_media/media/hr/content_medien/doc/bw_master/bus_1/TUeV_Bestaetigung_MAN_eBus_Efficiency_Run_DE.pdf
  (downloaded 11 Dec 2026, 517,896 bytes, `research_bus\29`).
- **Evidence basis.** Read in full: text layer of the 8 pages; the weather chart (p. 5) from a rendering.
  The map (p. 3) and the timetable picture (p. 7) were not read as images; the stop list of p. 8 was read.
- **Nature.** A confirmation by a technical inspection body, ordered and published by the maker. It
  confirms the distance and the energy; it is not a standard test cycle.
- **Test vehicle** (section 3, p. 2): MAN Lion's City 12 E, built 2021 (identification number
  WMA12CZZ7MF015313); class M3, two-axle low-floor bus.

| Item | Value | Location |
|---|---|---|
| Motor | GE21F1, "electric MAN central motor"; 160 kW continuous, 240 kW maximum | p. 2 |
| Gearbox; rear-axle ratio | single-stage MAN adapter gearbox; 5.12 | p. 2 |
| Length; width; height | 12,185 mm; 2,550 mm; 3,320 mm | p. 2 |
| Tires; pressure | Pirelli MC:01 e-Urban 275/70 R 22.5; 8.8 bar front and rear | p. 2; p. 4 |
| Mass | "Dead weight: 14,560 kg (with measuring equipment but without driver)"; tested weight 15,600 kg with 14 simulated passengers of 68 kg (water-filled dummies), the equipment and the driver | p. 2; p. 4 |
| Battery | "MAN Li-ion battery, Model 36.26615 – 6007"; "Nominal energy capacity installed: 6 x 80 kWh = 480 kWh"; water cooling | p. 2 |
| Route | Munich lines 176 and X80, 39.6 km per trip, stopping at every stop; altitudes 495 m (start) and 521 m (Puchheim station); asphalt; day and night, normal traffic | pp. 2-3, 8 |
| Weather | forecast of 17 May 2021 for Karlsfeld: 8-13 °C, rain around midday | p. 5 |
| Result | 550.8 km in 24 h (04:00 to 04:00) without charging, "until it reached the lowest battery charge level that can be achieved in customer operations" | pp. 2, 4, 6 |
| Energy at the battery | **363.3 kWh**: 311.0 kWh for propulsion, 52.3 kWh for auxiliary units; "efficient driving style by a professional MAN ProfiDrive driver" | p. 6 |

- **Our arithmetic.** 363.3 / 550.8 = **0.66 kWh/km** at the battery (propulsion 0.56, auxiliaries
  0.095 kWh/km). The energy used is 363.3 / 480 = 76 % of the installed energy; the report does not
  state the state of charge at the start.
- **Relevance for VBZ.** Same battery generation as the VBZ 12CE: 6 packs of 80 kWh = 480 kWh installed,
  the value VBZ states (B1) and that B9 calls the battery capacity. The pack model number is the one of
  bus_types.md, V6 (550 kg per pack). The run is a best case: flat route, mild weather, light load, a
  trained driver. It is about 2.4 times lower than the VBZ winter trip of B9 (1.59 kWh/km).

### B11. MAN Truck & Bus, brochure *Elektromobilität mit Mehrwert. MAN Lion's City E*, edition 2023 (MAN Switzerland)

- **Reference.** MAN Truck & Bus SE, document "D112.596/d · pe07232" (p. 22), German, 22 pages; PDF
  created 1 Aug 2023 (internal title "LionsCityE_Broschuere_2023_3"). Served by MAN Switzerland as
  `br_lionscity_e_2024.pdf`:
  https://www.man.eu/ntg_media/media/de/content_medien/doc/bw_switzerland/broschueren/stadtbusse_1/br_lionscity_e_2024.pdf.
  The copy read is the Internet Archive snapshot of 28 Jul 2025:
  http://web.archive.org/web/20250728040251/https://www.man.eu/ntg_media/media/de/content_medien/doc/bw_switzerland/broschueren/stadtbusse_1/br_lionscity_e_2024.pdf
  (downloaded 11 Dec 2026, 10,906,585 bytes, `research_bus\39`).
- **Evidence basis.** Read in full: text layer of the 22 pages; pp. 11, 12 and 21 also from renderings
  (graphic, cut-away drawing, data table).
- **Nature.** Maker brochure of the battery generation with **80 kWh packs**, which VBZ received in
  2022: its pack options give exactly 480 kWh (12 E) and 640 kWh (18 E). bus_types.md, V2 is the later
  edition (03/2026) for the 89 kWh packs of 2025.

| Item | Lion's City 12 E | Lion's City 18 E | Location |
|---|---|---|---|
| Length; width; height | 12,200 mm; 2,550 mm; 3,320 mm | 18,100 mm; 2,550 mm; 3,320 mm | p. 21 |
| Technical gross mass | 20,000 kg | 30,000 kg | p. 21 |
| Seats, maximum | 45 ("ohne Klimatisierung", without air conditioning) | 60 (same) | p. 21 |
| Installed battery energy | 320, 400 or **480 kWh** | 480, 560 or **640 kWh** | p. 21; p. 10 |
| Battery | NMC, on the roof; "vier bis acht Batteriepacks, die jeweils 30 austauschbare eigenständige Module beinhalten" (four to eight packs of 30 exchangeable modules each); minimum four packs; each pack left out lowers the range by about 16 % (12 E) or 12 % (18 E) | same | p. 21; p. 12 |
| Usage strategies | "Reliable Range": a charge window limited to **65 %**, which keeps the same range of 200-270 km over the whole service life. "Maximum Range": a wider window (80 % in the graphic), up to 350 km | same | p. 11 |
| Battery ageing | "sinkt die Kapazität der Batterien im Laufe des Fahrzeuglebens und macht eventuell einen Batteriewechsel erforderlich" (the capacity falls over the bus's life and may make a battery replacement necessary); 90 % of a replaced battery recyclable | same | p. 12 |
| Charging | depot, CCS plug, up to 150 kW DC; charge time < 3 h | same; < 4 h | p. 21 |
| Motor | one electric central motor; 160 kW continuous, 240 kW maximum | two driven axles, two central motors; 267 kW continuous, **320 kW maximum** | p. 21 |
| Gearbox | single-stage adapter gearbox | one per axle, "elektronische Synchronisierung" of the two driven axles | p. 21 |
| Running gear | front axle with independent suspension; rear low-floor portal axle | same | p. 21; p. 12 |
| HVAC | "elektrische Dachklimatisierung mittels Wärmepumpe und elektrischen Heizelementen" (electric roof unit with heat pump and electric heating elements); heat pump with CO2 refrigerant available; auxiliary heater with alternative fuels (biodiesel, HVO) | same | p. 21; p. 12 |
| Inverter | the cut-away drawing marks two "Wechselrichter" (inverters): one at the rear beside the central motor, one on the roof; no maker, no semiconductor | | p. 12 |
| Regeneration | "Aufgrund der hohen Rekuperation ist der MAN Lion's City E hochefﬁzient"; the 18 E recovers more braking energy with two driven axles | | p. 12 |

- **Not in the brochure.** Empty mass, axle loads, tire size, cell maker, warranty in years, energy use
  per km, inverter maker or semiconductor.
- **An open point of bus_types.md, V2 settled.** V2 notes that VBZ's 480 and 640 kWh equal the 90 %
  usable values of the 2026 packs and leaves open whether VBZ quotes installed or usable energy. With
  this edition, B9 and B10, they are installed energy: 6 packs of 80 kWh for the 12 E (B10), and, by our
  inference, 8 such packs for the 18 E.
- **Two discrepancies.** The maximum power of the 18 E is 320 kW here and in B12, but 400 kW in the type
  approval (B7: 160 + 240 kW) and in bus_types.md, V2. The 2026 edition (V2) gives 12 modules per pack
  and 90 % for "Maximum Range"; this edition gives 30 modules and 80 %. Both are edition differences;
  for the VBZ buses this edition applies.

### B12. MAN Truck & Bus, data sheets *MAN Lion's City 18 E* and *MAN Lion's City 12 E* (one page each)

- **References.** `20201110_Bus_Datenblatt_18E.pdf` and `man_datenblatt_lionscity_12e.pdf`, German, on
  `https://www.man.eu/ntg_media/media/de/content_medien/doc/bw_master/bus_1/datenblaetter/` (HTTP 404
  today; bus_types.md, section 4 lists the 12 E sheet as not readable). Copies read: Internet Archive
  snapshots of 28 May 2025 (18 E) and 27 May 2025 (12 E), served gzip-compressed and decompressed here
  (`research_bus\35`, `\36`). Both PDFs were created on 6 Mar 2025 (metadata), although the 18 E file
  name carries the date 10 Nov 2020.
- **Evidence basis.** Both read in full (one page each, text layer and rendering).
- **Values.** 18 E: two driven axles, two central motors; NMC; "Bis zu 640 kWh"; 267 kW continuous,
  320 kW maximum; 3,500 Nm; single-stage adapter gearbox; 3 or 4 doors; at most 60 seats; 18,100 / 2,550 /
  3,320 mm; overhang 2,775 / 3,405 mm; wheelbase 5,200 / 6,680 mm; range 350 km under favourable
  conditions. 12 E: NMC; "Bis zu 445 kWh" (the 89 kWh packs of 2025, so not the VBZ battery); 160 kW
  continuous, 240 kW peak; 2,100 Nm; 2 or 3 doors; at most 45 seats; 12,200 / 2,550 / 3,320 mm;
  wheelbase 6,005 mm; range 380 km.
- **Use here.** The 18 E sheet confirms B11 (640 kWh, 320 kW) and gives the motor torque. The 12 E sheet
  describes the later battery generation; only its drive and dimensions apply to the VBZ buses.

### B13. Eurotransport, *Fahrbericht MAN Lion's City 12 E: Grüner Zeitgeist mit voller Ladung*, 15 Sep 2021

- **Reference.** eurotransport.de, 15 Sep 2021 (photos: T. Wagner; the author is not named in the part read),
  https://www.eurotransport.de/fahrzeuge/lkw/fahrbericht-man-lion-s-city-12-e-gruener-zeitgeist-mit-voller-ladung/
  (downloaded 11 Dec 2026, `research_bus\41`). Trade magazine, not peer-reviewed.
- **Evidence basis.** Read in part: the free opening (about 500 words). The rest of the test, which
  announces a "harten Stadtbus-Test" (hard city-bus test), is behind a subscription and was not read.
- **Findings (opening only).**
  - The six battery packs on the roof weigh "rund 3,3 Tonnen" (about 3.3 t), so about 550 kg per pack,
    as in bus_types.md, V6.
  - MAN fitted 480 kWh to the 12 E and 640 kWh to the 18 E from the group's battery range; the next
    battery generation from Volkswagen was announced for 2024.
  - Depth of discharge: MAN first limited it to 65 %, "nutzte also nur 312 von 480 verfügbaren kWh"
    (so used only 312 of 480 kWh); on customer request it is now raised to 80 %, or 384 kWh. The TÜV run
    (B10) used the higher depth of discharge.
  - Payload "ziemlich genau fünf Tonnen" (almost exactly 5 t), enough for 73 persons at 68 kg instead of
    the stated "bis zu 88 Personen" (up to 88 persons).
- **Not read.** Any measured energy use of the test (see section 5).

### B14. Carrosserie HESS AG, flyer *lighTram 10 Plug. Verkehrsbetriebe Zürich (VBZ)*, May 2022

- **Reference.** Two-page flyer, German and English editions, PDFs created 12 May 2022:
  https://www.hess-ag.ch/fileadmin/user_upload/Hess/Bus/lighTram/lighTram10/Flyer_lighTram10/Flyer_lighTram10_Plug_VBZ_DE_Web.pdf
  and the same path ending `_EN_Web.pdf` (downloaded 11 Dec 2026, `research_bus\42`, `\43`). Not linked
  from the Hess pages read; found by the file-name pattern of the other Hess flyers.
- **Evidence basis.** Both editions read in full (text layer; p. 2 also from a rendering).
- **Nature.** The maker's own sheet of the VBZ order, so it describes the VBZ buses, not the range.

| Item | Value (VBZ lighTram 10 Plug) |
|---|---|
| Vehicles | 8 (the first batch) |
| Capacity | "Total 83, davon sind 26+1 Sitzplätze" (83 in total, of which 26 + 1 seats) |
| Body; steering | aluminium system CO-BOLT; electrohydraulic |
| Drive | "Elektrisch, PM Permanent Magnet Motoren, flüssigkeitsgekühlt" (permanent-magnet motors, liquid-cooled) |
| Heating and cooling | fully automatic heating and air conditioning "(Wärmepumpe)" (heat pump) |
| Length, width, height | about 10.79 m, 2.55 m, 3.3 m |
| Approval; charging | battery vehicle type-approved to ECE R100; plug CCS 2 |

- **Not in the flyer.** Battery energy or chemistry, masses, tires, motor power, inverter.
- **Use here.** The capacity "83, of which 26 + 1 seats" equals the register entry "83 / 56" (B8): 27
  seats (26 for passengers and, probably, the driver's) and 56 standing places. This confirms the
  reading of the register fields in B8 for this type.

### B15. CaetanoBus, brochure *CAETANO | e.City Gold. The 100% electric bus for your city*, English, Nov 2021

- **Reference.** CaetanoBus S.A., Vila Nova de Gaia (Portugal), 12 pages; PDF created 8 Nov 2021
  (internal title "CB_Brochura E.CITY GOLD_Desenvolvimento_ENGLISH_2021-11-04").
  https://caetanobus.pt/wp-content/uploads/2022/03/EN_e.City-Gold_CaetanoBus.pdf. A direct download was
  refused (HTTP 403); the copy read is the file that the web-fetch tool saved (6,331,114 bytes), copied
  to `research_bus\22`.
- **Evidence basis.** Read in full (text layer of the 12 pages; the data table of p. 11 also from a
  rendering).
- **Why it is here.** VBZ first announced the eight neighbourhood buses as Caetano e.City Gold 10.7 m,
  sold by Hess (B3b); the delivered buses are Hess lighTram 10 Plug (B4, B14), produced by Hess (B3e). The sources read do
  not say how the two relate. The width differs (Caetano 2,500 mm, p. 11; Hess and VBZ 2.55 m, B1, B14),
  so the bodies are not the same. The values below are therefore a reference for a bus of the same
  size class, **not data of the VBZ buses**.
- **Values (10.7 m version, p. 11).** Length 10,740 mm; width 2,500 mm; height 3,320 mm with overnight
  batteries. "Motor - 180 kW - Siemens (permanent-magnet synchronous)", direct drive, no gearbox.
  Batteries "NMC (lithium manganese cobalt oxide) – up to 420 kWh" or "LTO (lithium titanate oxide) – up to
  100 kWh (pantograph application)", on the roof (p. 8); "Potential lifespan of up to 15 years depending
  on the usage profile" (p. 7). CCS type 2 up to 150 kW. Front axle ZF RL 82 EC, rear axle ZF AV 133
  portal axle. Regenerative braking ("ASR with regenerative braking"). Up to 64 passengers.
- **Not in the brochure.** Masses, tire size, inverter maker or semiconductor, energy use.

### B16. Zemo Partnership (UK), Low Emission Bus certificate entry *Caetano e.City Gold*, 10 Mar 2023

- **Reference.** https://www.zemo.org.uk/work-with-us/buses-coaches/low-emission-buses/certificates-hub/view,caetano-ecity-gold_4412.htm
  (page metadata: published 10 Mar 2023; downloaded 11 Dec 2026, `research_bus\19`). Zemo Partnership is
  the UK body (formerly the Low Carbon Vehicle Partnership) that certifies buses on the UK Bus Cycle
  (UKBC), a test cycle for buses.
- **Evidence basis.** Read in full (web page; the certificate itself is not attached).
- **Values (10.7 m, UK version).** Total passenger capacity 65, seated 31; **measured unladen weight
  13,195 kg**; battery 385 kWh; estimated range up to 331 km; **vehicle energy consumption 0.93 kWh/km**
  (UKBC average); grid-to-wheel (charging) efficiency 76 %; overall 1.22 kWh/km from the grid.
- **Use here.** A measured energy use on a standard cycle for a 10.7 m battery bus (whose motor, by B15,
  is a Siemens PSM; the page names no motor).
  It is a reference for our estimate of the lighTram 10 Plug, not a value of it (see B15). The UK test
  load and the HVAC setting are not given on the page.


## 3. Data per type

How to read the tables. "Source" names the entry of section 2 (B1-B16) or of `bus_types.md` (V1-V13,
C1-C6), with the page, table or field. "Basis" is the evidence basis of that source: *full* (read in
full), *part* (read in part; B13 only), *counted* (dataset counted: B7, B8, bus_types.md V4 and V7), or
*ours* (our inference or arithmetic from the sources named). "n/a" means that no source read gives the
value. Masses in the register include a driver of 75 kg (bus_types.md, V8).

### 3.1 HESS lighTram 10 Plug (VBZ fleet numbers 340-354)

| Item | Value | Source (location) | Basis |
|---|---|---|---|
| Number at VBZ | 15 (8 built 2022, 7 registered 2024) | B1; B8 | full; counted |
| Length; width; height | 10.80 m; 2.55 m; 3.30 m (Hess: about 10.79 m; range brochure: 10.7 m) | B1; B14; B2 p. 6 | full |
| Wheelbase | 4,590-5,845 mm (range of the approval, not one bus) | B7, field 44 | counted |
| Empty mass, registered | **12,350 kg** (8 buses of 2022); **12,450 kg** (7 buses of 2024) | B8 | counted |
| Gross mass | registered 18,600 kg; approved 21,200 kg | B8; B7, field 53 | counted |
| Axle loads (approved maximum) | front 8,200 kg; rear 13,000 kg; no middle axle | B7, field 54 | counted |
| Passengers, VBZ | 60 = 26 seats + 34 standing, at "kundenoptimale Auslastung" (the load best for the customers); standing density not stated | B1 | full |
| Passengers, maker and register | 83 in total, "davon sind 26+1 Sitzplätze" (26 + 1 seats), so 56 standing; register 83 / 56 | B14; B8 | full; counted |
| Passengers, Hess range brochure | "56 (+2)" for the 10 Plug; the other lengths at 6 persons per m² | B2 p. 6 | full |
| Battery chemistry | n/a | — | — |
| Battery energy | **333 kWh** (trade press, for the "lighTram 10Plug"); **349 kWh** (VBZ, for the order first announced as Caetano e.City Gold); installed or usable not stated | B5a; B3b | full |
| Battery range of the model | 300 kWh (minimal) to 510 kWh (maximal); all batteries on the roof | B2 pp. 5-6 | full |
| Pack and module layout; cell maker | n/a | — | — |
| Life or warranty claim | Hess offers "Full-life (20-year) warranties on all vehicles", service contracts of 10, 15 or 20 years, "Battery repair and replacement", "Refurbishment after 10 years"; nothing specific to the VBZ buses | B2 pp. 5-6 | full |
| Battery thermal management | n/a | — | — |
| Motor | Siemens (VBZ); type "1DB20* / 1CS2*"; 230 kW at 1,000/min, 3,000 Nm; 30-minute power 176 kW; permanent-magnet motor(s), liquid-cooled; drive on axle 2 | B1; B7, fields 25-29, remark 28; B14; B2 p. 6 | full; counted |
| Inverter maker; semiconductor | n/a | — | — |
| Regenerative braking | yes: "Rekuperation durch Elektromotor" | B7, field 23 | counted |
| Tires | 275/70R22.5 on 22.5x7.50 rims, or 305/70R22.5 on 22.5x8.25 (the record names no axle for either); which size VBZ fits is not stated; regroovable not stated | B7, fields 69-70 | counted |
| HVAC | "Vollautomatisches Heizen und Klimatisieren (Wärmepumpe)" (heat pump); range brochure: heating 100 % electric, heat pump with R407c (CO2 optional); auxiliary power n/a; a diesel auxiliary heater is not mentioned | B14; B2 p. 6 | full |
| Charging | depot, 100 kW, CCS type 2 | B1 | full |
| Measured energy use | n/a. References of other buses only: Caetano e.City Gold 10.7 m (UK), 0.93 kWh/km on the UK Bus Cycle at 13,195 kg (B16); Caetano e.City Gold 12 m on five Zurich lines, 0.74-0.91 kWh/km with a diesel heater (bus_types.md, C4) | B16; C4 | full |
| Where it runs | city of Zurich only (15 buses, postcode 80..); 4 "Hess BT - N1D" in canton AG (2021, 190 kW, 12,070 kg, 100 / 74 places) are another build | B8; `data/best_ebus_stats.txt` | counted |
| Garage and lines | garage Hardau; first eight buses on the neighbourhood lines 35, 38, 39, 73 and partly 40 (2022); plan of 2021 also named 64, 79 and 307 | B3e; B4; B5a | full |

### 3.2 MAN Lion's City 12 E ("12CE"; VBZ fleet numbers 636-657)

| Item | Value | Source (location) | Basis |
|---|---|---|---|
| Number at VBZ | 22 (15 built 2022, 7 in 2023) | B1; B8 | full; counted |
| Length; width; height | 12.20 m; 2.55 m; 3.32 m | B1; B11 p. 21 | full |
| Wheelbase | 6,005 mm | B7, field 44; B12 | counted; full |
| Empty mass, registered | **14,900 kg** (15 buses of 2022); **14,750 kg** (7 of 2023) | B8 | counted |
| Empty mass, test bus of 2021 | 14,560 kg "with measuring equipment but without driver" | B10 p. 2 | full |
| Gross mass | technical 20,000 kg; approved 17,900-20,000 kg; registered 20,000 kg | B11 p. 21; B7; B8 | full; counted |
| Axle loads (approved) | front 6,300-8,000 kg; rear 11,500-13,000 kg | B7, field 54 | counted |
| Passengers, VBZ | 67 = 31 seats + 36 standing ("kundenoptimale Auslastung") | B1 | full |
| Passengers, register | 76 total / 44 standing (2022 buses); 78 / 46 (2023 buses); our reading of the fields: 32 seats including the driver's | B8 | counted; ours |
| Passengers, maker | at most 45 seats (2023 edition) | B11 p. 21 | full |
| Battery chemistry | NMC | B11 p. 21; B12 | full |
| Nominal energy | **480 kWh = 6 packs × 80 kWh** ("Nominal energy capacity installed") | B10 p. 2; B1; B11 p. 21 | full |
| Usable energy | **65 % = 312 kWh** at VBZ ("800 V system with 65 % of the 480 kWh battery capacity usable"); MAN strategy "Reliable Range" = 65 % window; "Maximum Range" = 80 % (384 kWh), on customer request | B9 Sect. 1.1; B11 p. 11; B13 | full; part |
| Pack and module layout | 6 packs on the roof, each of 30 exchangeable modules; pack model 36.26615-6007; about 550 kg per pack (six packs about 3.3 t) | B11 p. 12; B10 p. 2; bus_types.md V6; B13 | full; part |
| Cell maker | Volkswagen packs and "battery cell technology developed by the Volkswagen Group"; no cell maker named | bus_types.md V6, V11; B13 | full; part |
| Life or warranty claim | "Reliable Range" keeps 200-270 km "über die gesamte Nutzungsdauer" (over the whole service life); "up to 12 years" (V6); no warranty in years | B11 p. 11; bus_types.md V6, V11 | full |
| Battery thermal management | water cooling; battery cooler on the roof | B10 p. 2; B11 p. 12 | full |
| Motor | one central PSM, MAN GE21F1 (approval: Scania/MAN MG4115-1); 160 kW continuous, 240 kW maximum (approval 245 kW at 1,200/min; 30-minute power 160 kW); 2,100 Nm; single-stage adapter gearbox, rear-axle ratio 5.12 | B10 p. 2; B7; B11 p. 21; B12 | full; counted |
| Inverter maker; semiconductor | n/a; the cut-away drawing marks two "Wechselrichter" (one at the rear beside the motor, one on the roof); 800 V system | B11 p. 12; B9 Sect. 1.1 | full |
| Regenerative braking | yes ("Elektromotor im Generatorbetrieb"; "hohe Rekuperation") | B7, field 23; B11 p. 12 | counted; full |
| Tires | 275/70R22.5 on 7.50x22.5 or 8.25x22.5 rims (approval); test bus: Pirelli MC:01 e-Urban 275/70 R 22.5 at 8.8 bar; regroovable not stated | B7, fields 69-70; B10 pp. 2, 4 | counted; full |
| HVAC | roof unit with heat pump (CO2 refrigerant available) and electric heating elements; auxiliary heater with alternative fuels; VBZ buses: diesel heater, active below 7 °C | B11 p. 21; B9 Sect. 1.2 | full |
| Auxiliary power | 52.3 kWh in 24 h (TÜV run, spring) = 2.2 kW mean; 11.98 kWh on the VBZ winter trip = 0.27 kWh/km | B10 p. 6; B9 Table 1 | full; ours |
| Charging | depot, 100 or 150 kW, CCS type 2; maker: up to 150 kW, under 3 h | B1; B11 p. 21 | full |
| Measured energy use | **1.59 kWh/km** at the battery, VBZ, winter, one 44 km round trip (drive 1.30, auxiliaries 0.27, heat pump 0.02; diesel heater energy not included). **0.66 kWh/km**, Munich lines 176 and X80, 550.8 km in 24 h, 8-13 °C, 14 simulated passengers, trained driver (propulsion 0.56, auxiliaries 0.095). No SORT value found | B9 Table 1; B10 p. 6 | full; ours |
| Where it runs | 42 registered in Switzerland: 22 city of Zurich, 8 GE (approval 2MA453), 5 SO, 5 VD, 1 GR, 1 LU | B8 (script output) | counted |
| Garage and lines | garage Hardau; first 15 buses on the standard lines 66, 77, 78 and 99 (from autumn 2022) | B3d | full |

### 3.3 MAN Lion's City 18 E ("18CE"; VBZ fleet numbers 474-497 and 500-503)

| Item | Value | Source (location) | Basis |
|---|---|---|---|
| Number at VBZ | 28 (4 built 2021-2022, 24 in 2023-2024); VBZ's page says 22 but lists 28 fleet numbers | B8; B1 | counted; full |
| Length; width; height | 18.10 m; 2.55 m; 3.32 m (approval: 18,060 mm; height 2,875-3,340 mm) | B1; B11 p. 21; B12; B7 | full; counted |
| Wheelbase; overhangs | 5,200 mm + 6,680 mm; front 2,775 mm, rear 3,405 mm | B7, fields 44-45; B12 | counted; full |
| Empty mass, registered | **22,400 kg** (4 first buses); **22,600 kg** (24 later buses) | B8 | counted |
| Gross mass | technical 30,000 kg; approved 30,000-31,000 kg; registered 30,000 kg (4 first) or 31,000 kg (24 later) | B11 p. 21; B7; B8 | full; counted |
| Axle loads (approved) | front (A1) 7,245-8,000 kg; middle (A2) 11,500-13,000 kg; rear (A3) 12,500-13,000 kg | B7, remark 54 | counted |
| Passengers, VBZ | 103 = 43 seats + 60 standing ("kundenoptimale Auslastung") | B1 | full |
| Passengers, register | 113 total / 70 standing (24 later buses); 112 / 68 (4 first); our reading: 43 seats | B8 | counted; ours |
| Passengers, maker | at most 60 seats | B11 p. 21; B12 | full |
| Battery chemistry | NMC | B11 p. 21; B12 | full |
| Nominal energy | **640 kWh** (VBZ; MAN option "480, 560 oder 640 kWh" with 80 kWh packs) | B1; B3c; B11 p. 21; B12 | full |
| Usable energy | n/a for the 18 E. Our inference: VBZ uses "Reliable Range" here too, because VBZ states the range of that strategy, 200-270 km (B3c, B11 p. 11); then 0.65 × 640 = **416 kWh**; "Maximum Range" would give 0.80 × 640 = 512 kWh | B3c; B11 p. 11 | ours |
| Pack and module layout | 8 packs of 80 kWh on the roof (our inference: 640 / 80; MAN gives four to eight packs), each of 30 modules | B11 pp. 12, 21 | full; ours |
| Cell maker; life claim; thermal management | as the 12 E (B11 describes one battery family for both lengths) | B11 pp. 11-12, 21 | full; ours |
| Motors | two central motors on axles 2 and 3, electronically synchronised. Approval: "160kW (A2) + 240kW (A3) = 400kW", 30-minute power 267 kW (107 + 160 kW); maker 2023: 267 kW continuous, **320 kW maximum**; bus_types.md V2 (2026): 400 kW peak; 3,500 Nm; one single-stage gearbox per axle, ratio 5.12-6.19 | B7, remark 28, field 18; B11 p. 21; B12 | counted; full |
| Inverter maker; semiconductor | n/a | — | — |
| Regenerative braking | yes; MAN: two driven axles raise the energy recovered in braking | B7, field 23; B11 p. 12 | counted; full |
| Tires | 275/70R22.5 on 7.50x22.5 or 8.25x22.5 rims, three axles ("3/6" wheel positions); twin tires not stated; regroovable not stated | B7, fields 14, 69-70 | counted |
| HVAC | as the 12 E (B11 covers both lengths); diesel auxiliary heater: stated for the VBZ 12 E only (B9) | B11 p. 21 | full |
| Charging | depot, 100 or 150 kW, CCS type 2; maker: under 4 h | B1; B11 p. 21 | full |
| Measured energy use | n/a; no source read measures the 18 E | — | — |
| Where it runs | 32 registered in Switzerland: 28 city of Zurich, 4 SO | B8 (script output) | counted |
| Garage and lines | garage Hardau; first four buses on the regional lines 161 and 165 (to Kilchberg and Rüschlikon) from spring 2022 | B3c; B3e | full |

### 3.4 Remarks across the three types

- **Lines of the case study.** The case study uses the Hardau lines 31, 89, 70, 67, 83, 99, 76 and 42
  (`zurich_depot_and_lines.md`, section 8). Of these, VBZ names a battery-bus type only for line 99
  (MAN 12 E, B3d). VBZ counts line 42 among its "Quartierbuslinien" (neighbourhood lines), where the
  Swiss eBus plus demonstration bus runs from September 2024 (B3f); so the lighTram 10 Plug, the VBZ
  neighbourhood battery bus, may run there too (our inference). The sources read do not say which type
  runs on the other six lines.
- **What no source gives for any of the three types:** the inverter maker and semiconductor; the cell
  maker by name; the static axle loads of the empty or loaded bus (only approved maxima); whether the
  drive axles carry twin tires; a SORT value.
- **VBZ fault reports in the press** (door, air conditioning, turn assistant and charging faults on
  about 50 MAN and 7 Hess e-buses, December 2024) are listed as a lead, not read, in
  `maintenance_focus_reports.md`; they were not read here either.

## 4. Parameters for the model

The values that the component models of `scoping.tex` (section "Component models": battery Eq.
cs_battery, tires Eq. cs_tire, inverter Eq. cs_inverter) need for each type. "Source" = a value that a
document read here states (section 3 gives the location); "our estimate" = derived or assumed by us,
with the reason.

### 4.1 HESS lighTram 10 Plug

| Parameter | Value | Status |
|---|---|---|
| Mass for energy and tire load | empty 12,350 kg (2022 buses) or 12,450 kg (2024 buses), driver included; plus 68 kg per passenger as in `scoping.tex`; at most 83 places | source (B8, B14) |
| Axle limits | front 8,200 kg; rear 13,000 kg | source (B7) |
| Nominal battery energy E_nom | 333 kWh (range 333-349 kWh): the value given for the lighTram 10 Plug; the two sources disagree and neither says installed or usable | our estimate (from B5a, B3b) |
| Usable share | not known; for a check, 65-80 % as at MAN | our estimate |
| Chemistry | NMC: the only chemistry the Caetano 10.7 m offers for depot charging (B15), and no source names another for the lighTram Plug | our estimate (low confidence) |
| Packs n (for a partial repair, ρ = k/n) | not known | n/a |
| Energy per km e_j | about 0.84 × the MAN 12 E value (ratio of empty masses 12,450 / 14,900), so about 0.55-1.35 kWh/km from spring to winter; the Caetano 10.7 m gives 0.93 kWh/km on the UK Bus Cycle (B16) | our estimate |
| HVAC | heat pump; no diesel heater named | source (B14) |
| Traction motor | 230 kW peak, 176 kW for 30 min, permanent magnet, one driven axle | source (B7, B14) |
| Inverter semiconductor; number | silicon IGBT; one traction inverter | our estimate (see 4.4) |
| Tire size; tire cells | 275/70R22.5 (approved with 305/70R22.5; the first size of the approval, and the size of every Swiss e-bus approval in bus_types.md, V4); steer axle n = 2, drive axle n = 4 (twin tires assumed, as in `scoping.tex`) | our estimate (from B7) |

### 4.2 MAN Lion's City 12 E

| Parameter | Value | Status |
|---|---|---|
| Mass for energy and tire load | empty 14,900 kg (2022 buses) or 14,750 kg (2023 buses), driver included; at most 76-78 places | source (B8) |
| Axle limits | front 6,300-8,000 kg; rear 11,500-13,000 kg | source (B7) |
| Nominal battery energy E_nom | 480 kWh (6 × 80 kWh) | source (B10, B1, B9) |
| Usable energy | 312 kWh (65 %, "Reliable Range") at VBZ | source (B9, B11) |
| Chemistry | NMC | source (B11, B12) |
| Packs n | 6 packs of 80 kWh, 30 modules each; so ρ = 1/6 for one pack | source (B10, B11); ρ is our computation |
| Energy per km e_j (checks) | 1.59 kWh/km, VBZ winter (diesel heater energy not included); 0.66 kWh/km, Munich spring best case | source (B9, B10) |
| HVAC power P_HVAC | heat pump plus electric heating, diesel heater below 7 °C at VBZ; auxiliaries 2.2 kW mean in spring (B10), 0.27 kWh/km in winter (B9) | source; the mean power is our arithmetic |
| Traction motor | one central PSM, 160 kW continuous, 240 kW maximum | source (B10, B11) |
| Inverter semiconductor; number | silicon IGBT; one traction inverter (one motor; the roof unit of the drawing is probably the inverter of the auxiliaries) | our estimate (see 4.4) |
| Tire size; tire cells | 275/70R22.5 | source (B7, B10) |
| | steer axle n = 2, drive axle n = 4 (twin tires assumed) | our estimate |

### 4.3 MAN Lion's City 18 E

| Parameter | Value | Status |
|---|---|---|
| Mass for energy and tire load | empty 22,600 kg (24 buses) or 22,400 kg (4 buses), driver included; at most 112-113 places | source (B8) |
| Axle limits | A1 7,245-8,000 kg; A2 11,500-13,000 kg; A3 12,500-13,000 kg | source (B7) |
| Nominal battery energy E_nom | 640 kWh | source (B1, B3c, B11) |
| Usable energy | 416 kWh (65 %), if VBZ uses "Reliable Range" as on the 12 E | our estimate (B3c, B11) |
| Chemistry | NMC | source (B11, B12) |
| Packs n | 8 packs of 80 kWh; so ρ = 1/8 for one pack | our estimate (640 / 80; B11) |
| Energy per km e_j | about 1.5 × the 12 E value (ratio of empty masses 22,600 / 14,900 = 1.52), so about 1.0-2.4 kWh/km from spring to winter; no measurement found | our estimate |
| HVAC | as the 12 E | source (B11); diesel heater our estimate |
| Traction motors | two central motors on A2 and A3: 160 + 240 kW (approval) or 320 kW maximum (maker); 267 kW for 30 min | source (B7, B11) |
| Inverter semiconductor; number | silicon IGBT; two traction inverters, one per motor | our estimate (see 4.4) |
| Tire size; tire cells | 275/70R22.5 | source (B7) |
| | steer axle n = 2; middle (driven) axle n = 4; rear (driven) axle n = 4 (twin tires assumed) | our estimate |

### 4.4 Why silicon IGBT for all three

No source read names the inverter or its semiconductor for any of the three types. The buses were built
in 2021-2024. In the sources of this case study, silicon-carbide drives for city buses appear only in
products announced in 2022 or later: the Solaris electric axle of 2022 (bus_types.md, V12) and the ZF
AxTrax 2 LF of 2026 (`component_inverter.md`, S7). The reference inverter of `scoping.tex` is a silicon
IGBT module (Semikron SKAI 2 HV). So silicon IGBT is our estimate for all three types. If one of them has
a SiC inverter, `scoping.tex` applies the factor 0.33 on the cycles to failure.

## 5. Could not obtain

| Item | What was tried (11 Dec 2026) | Why it looks worthwhile |
|---|---|---|
| Inverter maker and semiconductor of all three types | maker brochures and data sheets (B2, B11, B12, B14), type approvals (B7), web searches for MAN and Siemens drive documents: none names them | decides the factor 0.33 of a SiC inverter in the inverter model. VBZ or the makers could state it |
| Battery chemistry, packs, cell maker and usable energy of the lighTram 10 Plug | Hess brochure (B2), the VBZ flyer (B14), the lighTram 12 Plug flyer of Grenchen (read in full, no battery data), press (B4, B5): none gives them | would turn three estimates of section 4.1 into source values |
| Eurotransport road test of the Lion's City 12 E, 15 Sep 2021 (B13) | the test after the free opening is behind a subscription | a city-bus test of the 2021 build, probably with a measured energy use. Can you retrieve it? |
| Final report of the BFE project "Swiss eBus plus" (Hess, VBZ, ETH Zürich, BFH; project end 2026) | not found in the searches; the BFH project page and a BFH story (2025) give no data | may give the energy use of Hess neighbourhood buses on VBZ lines and the battery of the demonstration bus |
| Measured energy use of the Lion's City 18 E and of the lighTram 10 Plug; a SORT value of any of the three | searches of maker documents and trade tests | the energy step of the battery model has no measured value for two of the three types |
| The standing density behind VBZ's "kundenoptimale Auslastung" | VBZ pages, a search for a ZVV definition | converts the VBZ capacities into a load in kg |
| MAN brochure of 2021 (`man-bus-lionscity_e.pdf`, German) | Internet Archive copies end at 1 MiB (truncated) | the edition of the order year; the 2023 edition (B11) has the same battery options |
| CaetanoBus brochure of 2019 (`e.City-Gold_ENG.pdf`) | HTTP 403 | not needed: the 2021 edition (B15) was read |
