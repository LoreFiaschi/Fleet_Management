# Two tire types for a battery-electric city bus, and calendar ageing

Status: done (11 Dec 2026). Ten new sources read (T1-T10), in full or in the parts stated; CT-S1, CT-S5 and
CT-S8 used as recorded in `component_tires.md`. In progress: none. Next: the items of section 6, first the
CHF prices and the European retread depth.

Scope: two tire types for the 12 m battery-electric city bus of the case study (scoping.tex, subsubsection
"Component models", paragraph "Tires", Eq. cs_tire, Table cs_parameters), with the parameters of the model;
and whether a tire ages while the bus is parked. The current single type and its sources S1-S10 are in
`case_study/component_tires.md` ("CT" below); this file cites them as CT-S1 ... CT-S10 and does not repeat
them. New sources here are T1, T2, ...

## Terms used

- **BEB**: battery-electric bus.
- **C3**: the UNECE class of tires for heavy commercial vehicles (trucks and buses).
- **UNECE**: United Nations Economic Commission for Europe; its vehicle regulations are numbered (R54: new
  C2 and C3 tires; R109: retreaded C2 and C3 tires).
- **VTS**: Swiss Ordinance on the technical requirements for road vehicles (SR 741.41).
- **Steer axle / drive axle**: the front axle (2 single tires) and the rear driven axle (4 tires, twin).
- **Regrooving**: cutting new grooves into the rubber left under a worn tread.
- **Retreading**: putting a new tread on a worn casing (the tire body).
- **Casing**: the tire body without the tread.
- **Load index (LI)**: a code for the largest load per tire; for example LI 150 = 3,350 kg.
- **ARD-infinity**: the repair law of the model; a repair multiplies the damage by 1 - rho.
- **tau**: the damage threshold of the model, here the usable tread depth in mm.
- **r_l, f_BEB, q_j**: wear rate of axle set l, battery-bus factor, route factor (Eq. cs_tire).
- **eta**: the squared coefficient of variation of the inverse Gaussian model; **beta**: the rate of the
  Gamma model.
- **C_rep, C_R**: the cost of a replacement, and the cost per unit of damage removed by a repair.
- **CV**: coefficient of variation (standard deviation over mean).
- **ETRTO**: European Tyre and Rim Technical Organisation, the standards body of tyre makers.
- **TRL**: Transport Research Laboratory (UK). **DfT**: UK Department for Transport. **DVSA**: UK Driver and
  Vehicle Standards Agency. **BTMA**: British Tyre Manufacturers' Association.
- **StVO**: German road traffic regulation. **CFR**: US Code of Federal Regulations.
- **Pre-cured tread**: a tread strip vulcanised in advance and bonded to the casing (cold retreading).
- **EU label classes**: rolling resistance / wet grip / noise class of EU Regulation 2020/740.
- **VAT**: value added tax. **HL**: high load (a version with a higher load index).
- **Type N / type R**: the two types of this file (section 1).

## 1. Choice of the two types

**The pair.**

- **Type N: a new multi-life city-bus tyre, 275/70 R22.5, high-load version (load index 150-152).**
  Examples: Goodyear UrbanMax MCA 150/145J "High Load" (steer) and MCD Traction (drive) (T6); Conti Urban
  HA 5 152/148 J (T5); Michelin X InCity EV Z 152/149J (T7). Regroovable and retreadable. Both axles.
- **Type R: a retreaded city-bus tyre (UN Regulation 109) on a type-N casing, 275/70 R22.5, drive axle
  only.** Examples: ContiRe Urban HA3 or HA 5 (T5 p. 57); Michelin pre-cured urban treads (T7a). Regroovable
  (T5 footnote pp. 124-127; CT-S5 slide 7).

**Why this pair.**

- **Both types have measured wear rates from one fleet, one size and one axle.** CT-S1 Table 6 gives, for
  275/70 R22.5 on the rear axle, 1.6 mm per 10,000 km for new tyres and 1.9 mm for tyres retreaded once.
  No other pair of tyre products has measured wear in the sources read.
- **It is the practice of European bus operators.** Operators buy premium new tyres that must be
  retreadable at least twice and regroovable (T8, T9) or have at least 85 % cold-retreadable casings (T10).
  The Varese operator fits retreads on the rear axle only (CT-S1 §2). US law forbids retreads and regrooved
  tyres on the front wheels of a bus (T7b, quoting 49 CFR 393.75).
- **It fits the model.** A cell has one replacement cost and one replacement state. On the drive axle, the
  operator chooses between two policies, "replace by a new tyre" and "replace by a retread". Each policy is
  one cell type with its own tau, wear rate, repair and costs.
- **The battery bus sets the load version of type N.** The eCitaro front axle carries up to 7.5 t (CT-S6).
  A 275/70 R22.5 tyre of load index 148 carries at most 7,245 kg per single axle on an urban bus, even at
  9.0 bar; load index 150 needs 9.0 bar (7,705 kg); load index 152 needs 8.5 bar (7,795 kg) (T5 p. 17; our
  comparison). So the steer axle of a 12 m battery bus needs the high-load version. Makers sell it for
  electric buses: Michelin states "8 tons capacity on front axle to carry battery" (T7). The drive axle,
  13.0 t, is within the twin capacity of load index 145-148 at 8.0-9.0 bar (T5 p. 17).

**Pairs considered and not chosen.**

| Candidate type B | What the sources give | What is missing |
|---|---|---|
| 305/70 R22.5 city tyre (wider) | depth 19.4 mm (Goodyear MCS, T6 p. 38); regroove 2.5 mm (Conti Urban HA3 M+S, T5 p. 126); load index 156 single, 8,765 kg at 8.0 bar (T5 p. 17) | any wear rate on buses; it is not approved on the eCitaro (275/70 R22.5 on all axles, 315/60 R22.5 as a front option; `case_study/bus_types.md`, V4); it is approved on the Hess lighTram battery bus (same record) |
| 315/60 R22.5 front tyre (the eCitaro option) | depth 16.3 mm (Goodyear MCA, T6 p. 36); regroove 3.5 mm (Conti, T5 p. 126) | any wear rate on buses |
| EV-specific high-load tyre as a separate type | Michelin EV Z: 17.5 mm, LI 152 (T7) | any number for wear or life; it is a load version of type N, so it is folded into type N |
| Single-life (non-retreadable) budget tyre | lighter casing, "not suitable for retreading", "80 - 100,000 miles" casing life (BTMA opinion, T1 §5.1 pp. 36-37) | depth, wear rate and price of such a tyre; BTMA states that all tyres "generally have the same amount of tread to start with" (T1 p. 36) |

So the size or the compound would change tau and the wear rate only through our estimates. The new/retread
pair changes them through measured values.

**A note on the brief.** The brief states that 275/70 R22.5 and 305/70 R22.5 are both approved on the buses
of the case study. The Swiss type approvals recorded in `case_study/bus_types.md` (V4) list 275/70 R22.5 on
all axles and 315/60 R22.5 as a front option for the eCitaro; 305/70 R22.5 appears only for the Hess lighTram
battery bus (2HB207) and as a front option on the Hess articulated bus.

## 2. Source entries

### T1. TRL PPR904 (2019): tyre ageing, its effect on material properties and structural integrity

- **Reference.** Balderstone, P.; Livadeas, A.; Wilson-Law, A. (2019). *Tyre Ageing: Its effect on material
  properties and structural integrity.* TRL Published Project Report PPR904, final, 9 May 2019, for the UK
  Department for Transport (DfT), contract P4102035. 219 pages.
  https://assets.publishing.service.gov.uk/media/5d00ec9de5274a3cc2b749e6/tyre-ageing-its-effect-on-material-properties-and-structural-integrity.pdf
  An official research report (TRL is the UK Transport Research Laboratory). Downloaded 11 Dec 2026.
- **Evidence basis.** Read in part (text layer): Executive summary (pp. i-v), §2.3-2.4 (p. 6), §3.3-3.4
  (pp. 9-11), §3.7 (pp. 20-22), §3.11 (pp. 27-29), §4.2-4.3 (pp. 33-35), §5.1 to Table 6 (pp. 36-41), §9
  (pp. 85-87), §10 (pp. 88-89). Not read: §3.5-3.6, 3.8-3.10, 4.1, §6-8 (tyre selection, test methods and
  results, pp. 45-84), appendices.
- **Scope.** Truck and bus radial tyres 295/80 R22.5, first life (not retreaded), one maker, 3 to 19 years old,
  from UK service; 31 tyres tested, 26 of them from service (Executive summary p. ii; §9 p. 85).
- **Findings on ageing.**
  - Ageing occurs "whether a tyre is fitted or not, driven upon or not" (§3.3 p. 9). Mechanisms: oxidation,
    "the normal mode of ageing of tyre components", which hardens the rubber and depends strongly on the
    temperature; ozone, which cracks the surface under tensile strain, mainly in the sidewalls; makers add
    anti-ozone additives (§3.4.2-3.4.3 pp. 10-11).
  - Kataoka (2003), as carried by T1: deterioration grows with storage time and with mileage, and service
    accelerates it (§3.4.1 p. 10). These are car-tyre results.
  - The tyre industry guide for heavy vehicles (Tyre Industry Federation 2016, p. 8, quoted by T1):
    "Tyre ageing is not a function of the passage of time alone"; flexing in use spreads the protective
    additives to the surface, so tyres of vehicles "used infrequently" degrade more (§3.7.1 p. 20).
  - Test results: sidewall hardness rises with time; peel forces between the belts fall; "the majority of
    the changes appear to occur in the first three to four years", then continue at a "relatively flat or
    [...] less marked rate" (§9 p. 85). Steel-cord corrosion in 16 of 26 service tyres, in all tyres eight
    years or older, most often in the top belt; the authors relate it to cuts through the tread, not to age
    alone (§9 p. 86).
  - Limits stated by the authors: too few tyres for statistically valid conclusions; the service history was
    unknown, so the effect of age alone could not be separated from that of use (§9 p. 87). The project
    found no threshold in the material properties that would support or contradict a cut-off age (§10
    p. 88).
- **Findings on rules and recommendations** (carried by T1 from the primary documents named).
  - UK DVSA (Driver and Vehicle Standards Agency) guide of November 2018: tyres over 10 years old "should
    not be used except on a rear axle as part of a twin wheel arrangement" (§2.3 p. 6).
  - DfT recommendation: no tyre over 10 years old on the front axles of buses and coaches (§3.7.1 p. 20).
  - Michelin, *Technical Information: Truck and Bus Tyres*, edition 24, 2014: tyres 10 years or older
    "should be fitted only on Drive or Tag/Trailer axles"; Michelin UK trucks: tyres in use for 5 years or
    more should be inspected by a specialist at least annually (§3.7.4 p. 22). Continental and Uniroyal
    recommend replacing car tyres at 10 years (§3.7.3 p. 21).
  - TÜV recommends at most 8 years for car tyres and makes no recommendation for commercial tyres (§3.11
    p. 29).
  - Date code: the last four characters of the tyre identification number give the week and year of
    manufacture (§2.4 p. 6).
- **Findings on regrooving and retreading.**
  - Regrooving "generally involves the removal of 3-4mm of rubber"; a regroovable casing is marked at
    manufacture; Germany forbids regrooved tyres on the front axle of coaches approved for 100 km/h (Michelin
    2014, as carried by T1) (§4.2 pp. 33-34).
  - "Commercial vehicle tyres are often designed to be retreaded two or three times" (§4.3 p. 34). Retreads
    follow UN Regulation 109 (§4.3 p. 34).
  - Retreaders (BTMA, British Tyre Manufacturers' Association) accept casings up to 7 or 8 years, "none
    more than 10 years", mainly for economic reasons; conversion rate of casings into retreads about 52 %
    (Executive summary p. ii; §5.1 pp. 38-39; §9 p. 86).
  - Some truck and bus tyres are designed for a single life with a lighter casing and are "not suitable for
    retreading"; single-life casings last "80 - 100,000 miles", multi-life casings potentially over
    400,000 miles (§5.1 pp. 36-37; BTMA opinion, "not tested or researched").
  - T1 states that one acceptance criterion of UN Regulation 109 is an age of at most 10 years (§4.3 p. 35);
    the table it then gives (Table 6, p. 40) lists no age. Not checked against R109 itself (section 6).
- **Use here.** The main source on calendar ageing of heavy-vehicle tyres (section 4). The two-type choice
  uses its distinction between single-life and multi-life casings (section 1).

### T2. UK Statutory Instrument 2020 No. 1178: age limit for bus tyres on the front axle

- **Reference.** *The Road Vehicles (Construction and Use) (Amendment) Regulations 2020*, SI 2020/1178, made
  26 Oct 2020, in force 1 Feb 2021. https://www.legislation.gov.uk/uksi/2020/1178/pdfs/uksi_20201178_en.pdf
  (version as made; 4 pages). Official legal text. Downloaded 11 Dec 2026.
- **Evidence basis.** Read in full.
- **Findings.**
  - Reg. 2(4)(a)(iii), new paragraphs (1)(i)-(k) of regulation 27 of the 1986 Regulations: a tyre may not be
    used if its week of manufacture (or, for a retread, its week of retreading) "falls more than 10 years
    before the date on which the motor vehicle is used on the road", or if the date marking is missing or
    illegible (p. 2).
  - New paragraph (1A): the age rule applies only to tyres on "a front axle of a bus other than a minibus",
    on single wheels of a minibus, and on a front axle of a goods vehicle above 3,500 kg; a front axle is a
    steered axle forward of the chassis mid-point (p. 2).
  - No age limit for the drive axle of a bus.
- **Use here.** The only binding age limit for bus tyres found (section 4). It holds in Great Britain, not
  in Switzerland or the EU.

### T3. German road traffic regulation StVO, § 18 (motorways)

- **Reference.** Straßenverkehrs-Ordnung (StVO, German road traffic regulation) of 6 Mar 2013, § 18
  "Autobahnen und Kraftfahrstraßen". https://www.gesetze-im-internet.de/stvo_2013/__18.html, current version
  downloaded 11 Dec 2026. Official legal text (Federal Ministry of Justice portal).
- **Evidence basis.** Read in full (§ 18, paragraphs 1-11).
- **Findings.**
  - A bus may run at 100 km/h on motorways only if, among other conditions, it is "auf der vorderen
    Lenkachse nicht mit nachgeschnittenen Reifen ausgerüstet" (not fitted with regrooved tyres on the front
    steer axle) (§ 18 para. 5 no. 3 lit. f).
  - § 18 sets no age limit for bus tyres. (A six-year rule for tyres often quoted in Germany concerns trailers
    approved for 100 km/h under a separate exemption regulation; that regulation was not read.)
- **Use here.** Regrooved tyres are kept off the front axle of fast coaches in Germany; a city bus is not
  concerned. No age rule for buses.

### T4. Swiss VTS (SR 741.41), version of 1 October 2026: search for an age rule

- **Reference.** As CT-S4 (VTS, consolidated German version of 1 Oct 2026, Fedlex XML; same URL).
  Downloaded again 11 Dec 2026.
- **Evidence basis.** Read in part: Art. 58, 59, 60 and 61 in full. Keyword search of all 279 articles: every
  sentence that contains "Reifen" or "Pneu" was searched for "Alter", "Jahr", "alt", "Herstellungs" and
  "Datum".
- **Findings.**
  - No article sets an age limit for tyres. The only hit of the search is a test condition ("Bei Beginn der
    Prüfung müssen die Reifen kalt sein": the tyres must be cold at the start of the test).
  - Art. 58 para. 6bis: the maker, the load capacity and the speed index must be marked on the tyre; the VTS
    does not require a date marking itself (Art. 58 para. 7 requires an approval mark under international
    rules, which carries the date code; that link is our reading).
  - Regrooving and retreading rules as in CT-S4 (Art. 60 paras. 3, 5).
- **Use here.** In Switzerland, tread depth (1.6 mm, Art. 58 para. 4) is the only legal limit on a bus tyre's
  service; there is no age limit (section 4).

### T5. Continental: Truck, bus and van tyres, Technical Data Book, issue 01/2026

- **Reference.** Continental Reifen Deutschland GmbH (2026). *Truck, bus and van tyres. Technical Data Book*,
  issue 01/2026 (PDF created 27 Mar 2026), 97 PDF pages of two printed pages each (printed pp. 1-190).
  https://www.continental-tires.com/content/dam/conti-tires-cms/continental/market-content/pt/folhetos-e-brochuras/Continental%20-%20Livro%20T%C3%A9cnico%20%28TT%29.pdf.coredownload.pdf
  (English text, hosted in the Portuguese market folder). A maker document. Downloaded 11 Dec 2026.
- **Evidence basis.** Read in part (printed page numbers): pp. 2-9 (contents, general hints, designations),
  p. 17 (bus tyre fitment, read from the rendered page), pp. 56-57 (22.5-inch 70-series table, text layer),
  pp. 124-127 (urban regrooving tables, rendered), pp. 144-151 (maintenance and care, urban tyres). The rest
  was searched for "Urban", "275/70", "305/70", "315/60". The book gives no new tread depth for any tyre.
- **Findings.**
  - **Load of urban bus tyres** (p. 17, "Bus tyre fitment": urban and suburban buses with standing
    passengers, 15 % extra load over the nominal load). Maximum axle load, single fitment, 275/70 R22.5:
    LI 148: 7,245 kg at 9.0 bar; LI 150: 7,010 kg at 8.0 bar, 7,705 kg at 9.0 bar; LI 152: 7,430 kg at
    8.0 bar, 7,795 kg at 8.5 bar, 8,165 kg at 9.0 bar. Twin fitment, LI 148 D: 13,185 kg at 8.0 bar.
    305/70 R22.5, LI 156 single: 7,870 kg at 7.0 bar, 8,765 kg at 8.0 bar, 9,200 kg at 8.5 bar.
  - **Urban tyres in 275/70 R22.5** (p. 57): Conti Urban HA 5 152/148 J (EU label C/C/A, 71 dB), Conti Urban
    HA 5+ 152/150 J (B/B/A), Conti Urban HA3 152/148 J (D/C/A); retreads ContiRe Urban HA 5 152/148 J and
    ContiRe Urban HA3 150/145 J. In 305/70 R22.5: Conti Urban HA3 156/154 K (C/C/A) (p. 57). "HA" marks an
    all-position tyre of the highway (H) line for urban use; the label classes are rolling resistance / wet
    grip / noise class.
  - **Regrooving depth** (pp. 124-127): Conti Urban HA 5 / HA 5+ 275/70 R22.5: 3.0 mm, width 7 mm. Conti
    Urban HA3 275/70 R22.5: 3.5 mm, width 6-7 mm. Conti Urban HA3 M+S: 275/70 R22.5 2.8 mm; 305/70 R22.5
    2.5 mm; 315/60 R22.5 3.5 mm. "Regrooving depth for ContiRe tyres: 2.5 mm" (footnote, pp. 124-127).
  - **When to regroove** (p. 147): "usually when there are 2 or 3 millimetres of tread depth left", only on
    tyres marked "REGROOVABLE", by qualified experts.
  - **Ageing** (pp. 144, 147): stored tyres "may age more quickly and develop cracks if they are exposed to
    intense sunlight or extreme heat"; "Tyres age as a result of physical, mechanical and chemical processes";
    "Tyres, which are fitted to mainly stationary vehicles or those which are not used regularly, are
    particularly prone to premature ageing". The pages read give no age limit in years.
  - **Urban tyres** (p. 150): tyres marked "Urban" are for urban and suburban service, not for sustained
    high-speed use.
  - **Date code** (p. 7): the last four digits of the DOT number give the week and year of manufacture.
- **Use here.** Load capacity of the 275/70 R22.5 size against the front axle of a battery bus; regrooving
  depths per type; maker statements on ageing.

### T6. Goodyear Truck Tires Technical Data Book 2020-2021 (CT-S8), further pages

- **Reference.** As CT-S8. The file of CT-S8 was opened again on 11 Dec 2026.
- **Evidence basis.** Read in part. In addition to the pages of CT-S8: p. 7 (application map for buses,
  text layer), p. 21 (UrbanMax size lists, text layer), p. 36 (22.5-inch 60-series table, text layer),
  p. 38 (70-series table, rendered page read again).
- **Findings.**
  - UrbanMax MCA ("Regroovable and retreadable", steer or all position) is listed in 275/70R22.5 148/145J and
    150/145J, 305/70R22.5 152/148J and 315/60R22.5 152/148J; UrbanMax MCD Traction (drive) in 275/70R22.5
    148/145J (p. 21).
  - New tread depth (p. 38, 70 series): 275/70R22.5 MCA 148/145J 19.5 mm; MCA 150/145J "High Load"
    19.5 mm; MCD Traction 20.4 mm; 305/70R22.5 MCS 152/148J 19.4 mm (section width 301 mm against 271 mm
    for the 275/70 MCA); 295/80R22.5 MCA 19.5 mm. p. 36 (60 series): 315/60R22.5 MCA 152/148J 16.3 mm.
- **Use here.** New tread depth of the city-bus tyres per size and load version.

### T7. Michelin North America: X InCity EV Z, product page and product sheet

- **Reference.** (a) Michelin North America, product page "MICHELIN X INCITY EV Z",
  https://business.michelinman.com/tires/michelin-x-incity-ev-z (page copyright 2026; saved 11 Dec 2026).
  (b) Product sheet "The Michelin X InCity EV Z", 2 pages, file dated 2024-06 (print code 12/23),
  https://brand-hub.michelin.com/asset/dab8fe5b-3b2e-495b-9a99-2646bb5b14d3/2024-06_urb_michelin_x-incity-ev-z_product-sheet_en-us-pdf.pdf.
  Maker documents for the North American market.
- **Evidence basis.** (a) Read in full (the static text of the saved page). (b) Read in full.
- **Findings.**
  - Size 275/70R22.5, 152/149J; new tread depth 22/32 in = 17.5 mm; maximum load 3,550 kg single at
    9.0 bar (a; b p. 2).
  - "This tire is designed to accommodate the unique demands of electric vehicles, such as higher torque,
    weight distribution, and potential for increased rolling resistance" (a). "8 tons capacity on front axle
    to carry battery", against LI 148/145 of the standard X InCity Z, with the +15 % of the European tyre
    standards body ETRTO at an average speed of at most 40 km/h (a; b, note 2).
  - Wear: "optimized to maximize mileage for urban bus conditions"; no number in either document (a; b).
  - "Retreadable" (a); the retread offer for this size lists pre-cured urban treads of 24/32 to 27/32 in,
    that is 19.0-21.4 mm, 220-250 mm wide (a). No regrooving statement in either document.
  - US rule quoted by Michelin: "No bus shall be operated with regrooved, recapped or retreaded tires on the
    front wheels" (49 CFR 393.75) (b, note 1).
- **Use here.** The EV-specific high-load version of a city-bus tyre; retread tread depths; the US ban on
  retreads and regrooved tyres on the front wheels of a bus. No number for the battery-bus effect on wear.

### T8. APAM Esercizio (Mantova, Italy), 2024: tender for new bus tyres, specification

- **Reference.** APAM Esercizio SpA (2024). *Procedura aperta [...] per la fornitura biennale di pneumatici
  nuovi per gli autobus di APAM Esercizio SpA (CIG B13D63D384). Capitolato d'oneri* (terms of the contract),
  11 pages, file dated 15 Apr 2024.
  https://apam.acquistitelematici.it/tender/documenti/10823/20240415104542-CAPITOLATO-DONERI.pdf.
  The specification of a public tender of a city and regional bus operator. Downloaded 11 Dec 2026.
- **Evidence basis.** Read in part: pp. 1-6 (Art. 1-12: object, technical specification, value, mileage
  guarantee); Table A read from the rendered page 1. Not read: pp. 7-11 (penalties, guarantees, law).
- **Findings.**
  - Two-year quantity 610 tyres, of which 520 in 22.5-inch sizes (275/70R22.5: 150 steer 148/145 J, 100 steer
    148/145 M, 100 drive; 295/80R22.5: 160; 315/60R22.5: 10) (Art. 1, Table A, p. 1). Two-year value
    500,000 EUR without VAT (Art. 5, p. 3).
  - New tyres must be "ricostruibili per almeno 2 volte e riscolpibili garantendo una profondità di
    riscolpitura di almeno 2 mm" (retreadable at least twice, regroovable by at least 2 mm) (Art. 2, p. 2).
  - Minimum guaranteed mileage 130,000 km for 275/70R22.5 and 295/80R22.5 steer tyres (Art. 2, p. 2).
  - The date of manufacture may be at most one year before delivery (Art. 2, p. 2).
  - In the mileage test a tyre counts as worn out at a tread depth of 3 mm or less; an unfinished test is
    extrapolated linearly: PE = km_test (Mb_new - 3) / (Mb_new - Mb_residual), with Mb the tread depth in mm
    (Art. 12, pp. 5-6). The price falls in proportion when the measured mileage is 60-90 % of the guarantee.
- **Derived here.** Mean budget per tyre 500,000 / 610 = 820 EUR without VAT (2024). This is an upper
  estimate of the price of a 22.5-inch bus tyre: the budget is a ceiling, and 90 of the 610 tyres are smaller.

### T9. APAM Esercizio, 2018: tender for new bus tyres, specification

- **Reference.** APAM Esercizio SpA (2018). *Procedura aperta per l'affidamento della fornitura biennale di
  pneumatici nuovi per gli autobus di APAM Esercizio SpA (CIG 7684634895). Capitolato d'oneri*, 8 pages;
  notice in the EU Official Journal GU/S 2018/S 228-522705 of 27 Nov 2018.
  https://www.apam.it/uploads/bandi/1543310464_CAPITOLATO%20ONERI.pdf. Downloaded 11 Dec 2026.
- **Evidence basis.** Read in part: pp. 1-3 (Art. 1-5).
- **Findings.**
  - Two-year quantity 604 tyres, of which 496 in 22.5-inch sizes (Table A, p. 1); value 340,000 EUR without
    VAT for two years (Art. 4, p. 2).
  - Same requirements as T8, but regroovable by at least 3 mm; 130,000 km minimum for 275/70R22.5 and
    295/80R22.5 steer tyres; date of manufacture at most one year before delivery (Art. 2, p. 2).
- **Derived here.** 340,000 / 604 = 563 EUR without VAT per tyre (2018), an upper estimate as in T8.

### T10. TPER (Bologna, Italy): technical specification for new bus and truck tyres

- **Reference.** TPER SpA. *Capitolato tecnico per la fornitura di pneumatici nuovi per autocarri, veicoli
  trasporto leggero e autobus M2 e M3*, with annexes 2-4, 17 pages, undated (it cites the Italian procurement
  code D.Lgs. 50/2016, so 2016-2023). https://www.tper.it/sites/tper.it/files/Capitolato%20tecnico%20e%20All.%202-3-4_0.pdf.
  Downloaded 11 Dec 2026.
- **Evidence basis.** Read in part: pp. 1-6 (requirements, value, award criteria) and p. 8 (§6.2, mileage
  monitoring). The lot table (Table 1) was not found in the text layer and was not read.
- **Findings.**
  - Date of production at most 8 months before the order (Art. 1, p. 1).
  - Urban tyres must have an extra rubber layer on the sidewalls with wear indicators (Art. 1, p. 2).
  - The declared mileage is that of a new tyre down to the legal limit of 1.6 mm, without regrooving or
    retreading (Art. 5, p. 4). At 50 % of the wear a tyre must have run at least 40 % of the declared
    mileage, and at 100 % at least 90 %; worked example of the text: a tread of 19.6 mm (Art. 6.2, p. 8).
  - At least 85 % of the casings must be retreadable by cold retreading (Art. 5, pp. 4-5).
- **Use here.** Operator practice: wear is expected to be close to linear in km; casings are bought to be
  retreaded; new tyres are bought young (8-12 months, T8-T10).

## 3. Table per type

Basis: "full" = read in full; "part" = read in part (pages in the entry); "CT" = taken from the record
`component_tires.md`, with the location it gives, not opened again. "Ours" = our estimate or computation.

### 3.1 Type N: new multi-life city-bus tyre, 275/70 R22.5, load index 150-152

| Quantity | Value | Unit | Source and location | Basis |
|---|---|---|---|---|
| New tread depth, steer | 19.5 (MCA 150/145J High Load); 17.5 (Michelin EV Z, US) | mm | T6 p. 38; T7a, T7b p. 2 | part; full |
| New tread depth, drive | 20.4 (MCD Traction) | mm | T6 p. 38 (= CT-S8 p. 38) | part |
| Legal minimum (CH) | 1.6 | mm | VTS Art. 58 para. 4 (T4, CT-S4) | part |
| Operator minimum | about 2 (Varese); 3 (APAM, end of wear life in the mileage test) | mm | CT-S1 §2 p. 4; T8 Art. 12 p. 5 | CT; part |
| Wear rate, steer (diesel, regional) | 0.15 | mm per 1,000 km | CT-S1 Table 6 | CT |
| Wear rate, drive (diesel, regional) | 0.16 | mm per 1,000 km | CT-S1 Table 6 | CT |
| Cross-check | APAM requires at least 130,000 km to 3 mm for steer tyres, so at most (19.5 - 3) / 130 = 0.127 mm per 1,000 km if met | mm per 1,000 km | T8 Art. 2 p. 2, Art. 12 p. 5; ours | part |
| Spread of the wear rate | CV 0.30 within a set, 0.19 between sets | - | CT-S1 §3.2 pp. 5-6 | CT |
| Regroove depth restored | 3.0 (Conti Urban HA 5); 3.5 (Conti Urban HA3); at most 3 (Goodyear); 3-4 (Michelin) | mm | T5 pp. 124-125; CT-S8 p. 44; CT-S5 slide 4 | part; CT |
| Regroove: when, how often | at 2-3 mm left (Continental) or 3-6 mm left (Goodyear); once per tread life | - | T5 p. 147; CT-S8 pp. 44-45; CT-S5 | part; CT |
| Regroove: conditions | tyre marked "REGROOVABLE" (CH law; Continental); APAM requires at least 2 mm (2024) or 3 mm (2018) | - | T4 Art. 60 para. 3; T5 p. 147; T8, T9 Art. 2 | part |
| Regroove on the steer axle | allowed in CH if marked; not on 100 km/h coaches in Germany; forbidden on bus front wheels in the US; Goodyear: "usually" on rear axles | - | T4; T3 § 18 para. 5 no. 3 lit. f; T7b note 1; CT-S8 p. 44 | part; full; full; CT |
| Retreading allowed | yes: "Regroovable and retreadable" (Goodyear); "Retreadable" (Michelin); APAM requires at least 2 retreads | - | T6 p. 21; T7a; T8 Art. 2 p. 2 | part; full; part |
| Retreads per casing | "often designed to be retreaded two or three times" | - | T1 §4.3 p. 34 | part |
| Casing age for retreading | at most 7-10 years (UK retreaders) | years | T1 §5.1 pp. 38-39 | part |
| Price of a new tyre | at most about 563 (2018) and 820 (2024), mean budget per tyre of an Italian operator | EUR, without VAT | T9 Art. 1, 4; T8 Art. 1, 5; ours | part |
| Price of a regroove | about 12 % of a new tyre (about 25 GBP, 2011) | - | CT-S5 slide 7 | CT |
| Battery-bus effect | no number for this type; makers design EV versions for "higher torque, weight distribution" | - | T7a | full |

### 3.2 Type R: retreaded city-bus tyre (UN R109) on a type-N casing, 275/70 R22.5, drive axle

| Quantity | Value | Unit | Source and location | Basis |
|---|---|---|---|---|
| Tread depth of the retread | 19.0-21.4 (pre-cured urban treads 24/32-27/32 in, US offer) | mm | T7a (retread offer) | full |
| European retread depth | not found | mm | section 6 | - |
| Legal minimum (CH) | 1.6 | mm | T4, CT-S4 | part |
| Operator minimum | about 2 | mm | CT-S1 §2 p. 4 | CT |
| Wear rate, drive (diesel, regional) | 0.19 (retreaded once, rear) | mm per 1,000 km | CT-S1 Table 6 | CT |
| Paired comparison | retreads within 15 % of new tyres, and lower | - | CT-S1 §3.3, Table 4 | CT |
| Spread | no own source; CT-S1 pools new and retreaded tyres | - | - | - |
| Axle | rear only in Varese; any axle in CH law; not on bus front wheels in the US | - | CT-S1 §2; T4 Art. 60 para. 5; T7b | CT; part; full |
| Regroove depth restored | 2.5 (ContiRe); Goodyear remould at most 3 | mm | T5 footnote pp. 124-127; CT-S8 p. 45 | part; CT |
| Regroove allowed | yes: "Remix" retreads can be regrooved; Michelin's "4 lives" include a regrooved retread | - | CT-S5 slide 7 | CT |
| Further retreads | "tyres in the right condition are frequently retreaded more than once" | - | T1 §5.1 p. 38 (BTMA) | part |
| Casing age | at most 7-10 years from manufacture; the UK age rule for front axles counts from the week of retreading | years | T1 §5.1 pp. 38-39; T2 reg. 2(4) | part; full |
| Price of a retread | about 50 % of a new tyre (Michelin Remix, 2011) | - | CT-S5 slide 7 | CT |
| Price of a regroove of the retread | about 12 % of a new tyre | - | CT-S5 slide 7 | CT |
| Battery-bus effect | no source | - | - | - |

## 4. Calendar ageing

**Conclusion first.** Calendar ageing is not relevant as an increment of the damage of the model (tread depth
lost). The model should add no increment on depot or idle days. Ageing matters for two other decisions: the
age of a casing that may still be retreaded (7-10 years), and the inspection of tyres older than 5 years.

**What the sources say.**

| Item | Rule or rate | Applies to | Source |
|---|---|---|---|
| Mechanism | oxidation (hardening, "the normal mode of ageing"), ozone cracking under strain, mainly in sidewalls; it occurs whether a tyre is "driven upon or not" | material, not tread depth | T1 §3.3-3.4 pp. 9-11 |
| Measured change, truck and bus tyres 295/80 R22.5, 3-19 years | hardness up, peel forces between belts down; "the majority of the changes appear to occur in the first three to four years", then "relatively flat"; belt corrosion in all tyres of 8 years or more, related to cuts through the tread | casing integrity | T1 §9 pp. 85-86 |
| Effect of use | flexing in use spreads the protective additives; tyres of vehicles "used infrequently" degrade more (tyre industry guide, carried by T1); "Tyres, which are fitted to mainly stationary vehicles [...] are particularly prone to premature ageing" | low-use vehicles | T1 §3.7.1 p. 20; T5 p. 147 |
| Swiss law | no age limit; only the 1.6 mm tread depth | all vehicles | T4 (VTS, keyword search of all articles) |
| German law | no age limit for buses in StVO § 18; no regrooved tyres on the front axle of 100 km/h coaches | coaches | T3 |
| UK law, since 1 Feb 2021 | no tyre older than 10 years (from manufacture, or from retreading) on the front axle of a bus; date code must be legible | front axle of buses | T2 reg. 2(4) |
| UK guidance | over 10 years only on a rear axle in a twin fitment | buses, coaches | T1 §2.3 p. 6 (DVSA 2018) |
| Maker recommendation | 10 years or older: drive or trailer axles only; in use 5 years or more: inspection by a specialist at least annually (Michelin, carried by T1) | truck and bus tyres | T1 §3.7.4 p. 22 |
| Retreaders | casing at most 7-10 years old, "largely for economic reasons" | retreading | T1 §5.1 pp. 38-39 |
| Operators' purchase | new tyre at most 12 months (APAM) or 8 months (TPER) old at delivery or order | purchase | T8, T9 Art. 2; T10 Art. 1 |

No source read gives a loss of tread depth per day of storage or parking. The test programme of T1 could not
separate age from use, because the service history of the tyres was unknown (T1 §9 p. 87).

**Comparison with tread wear (our computation).**

- Tread life of type N to tau: about 85,000 km (CT section 2.3, life check). At 50,000-90,000 km per year
  this is 0.9-1.7 years. A regroove adds about 20-25 % (rho about 0.2), so 1.1-2.1 years per tread life.
- A steer tyre is replaced after 1-2 years. The UK limit of 10 years and the 5-year inspection threshold are
  never reached in this service.
- A drive casing has one new life and up to two retreads (section 5 values, with one regroove per life):
  - new life: (18.4 + 3.5) mm / 0.216 mm per 1,000 km = 101,000 km, so 1.1-2.0 years;
  - each retread life: (17.0 + 2.5) mm / 0.257 mm per 1,000 km = 76,000 km, so 0.8-1.5 years;
  - in all 2.8-5.0 years in service, plus up to one year from manufacture to delivery (T8, T9): the casing
    is 2.8-6.0 years old when its second retread is worn out. So the casing age limit of retreaders (7-10
    years) does not bind for two retreads, and a third retread would still be accepted by age. The limit
    can restrict the number of retreads in buses with fewer km; it does not change the wear.
- The material changes of T1 happen mostly in the first 3-4 years and concern the casing. In 1-2 years of
  tread life, they do not change the groove depth, which is the damage of the model.

**Use in the model.** No increment on idle days. A schedule that keeps a bus idle for months (a reserve bus)
falls outside the sources' city-bus use; an inspection rule fits it better than an increment.

## 5. Parameters for the model

Model: Eq. cs_tire, mu_ljk = r_l f_BEB L_jk q_j, one cell per axle set, the cell modelling one tyre of the
set (scoping.tex, paragraph "Tires"). "Source" = a value read; "ours" = our estimate or computation, with
its derivation. Prices: P = price of a new type-N tyre.

| Parameter | N, steer (2 tyres) | N, drive (4 tyres) | R, drive (4 tyres) | Mark and derivation |
|---|---|---|---|---|
| New depth h0 | 19.5 mm | 20.4 mm | 19.0 mm | N: source (T6 p. 38). R: ours, the lower end of the US pre-cured treads, 19.0-21.4 mm (T7a) |
| tau | 17.5 mm | 18.4 mm | 17.0 mm | ours: h0 - 2 mm (operator limit, CT-S1). To 3 mm (T8): 16.5, 17.4, 16.0 mm |
| r_l | 0.15 | 0.16 | 0.19 | source: mm per 1,000 km, CT-S1 Table 6 (diesel, regional). R range 0.14-0.19: Table 4 of CT-S1 finds retreads within 15 % and lower |
| f_BEB | 1.35 (1.3-1.8) | 1.35 | 1.35 | ours (CT, scoping); no source gives it per type |
| q_j | 1 | 1 | 1 | as scoping |
| Rate on a battery bus | 0.203 | 0.216 | 0.257 | ours: r_l f_BEB, mm per 1,000 km |
| Mean increment per weekday, line 31 / line 83 | 0.049 / 0.027 mm | 0.052 / 0.028 mm | 0.062 / 0.033 mm | N: scoping Table cs_parameters. R: ours, the N drive values times 0.19 / 0.16 |
| Life to tau | 86,000 km | 85,000 km | 66,000 km | ours: tau / rate |
| Family | inverse Gaussian | inverse Gaussian | inverse Gaussian | as scoping; no source fits a process to tyre data (CT section 2.1) |
| eta | 0.09 | 0.09 | 0.09 | ours: c^2 with c = 0.30 (CT-S1 §3.2). R: no own spread, same c assumed |
| beta (Gamma alternative) | 0.635 per mm | 0.604 per mm | 0.654 per mm | ours: 1 / (c^2 tau) |
| rho of a regroove (ARD-infinity) | 0.2 (0.16-0.26) | 0.2 (0.16-0.26) | 0.15 (0.15-0.19) | ours: restored depth / damage at the regroove. N: 3.0-3.5 mm (T5) at 2-3 mm left gives 0.16-0.21; Michelin's 3-4 mm at 3-4 mm left (CT-S5) gives up to 0.26. R: 2.5 mm (T5) at 2-3 mm left gives 0.15-0.16; 3 mm (Goodyear, CT-S8) gives 0.19 |
| Regrooves allowed | one per tread life | one per tread life | one per tread life | source (CT-S5, CT-S8); the ARD-infinity law of the model allows more (scoping, paragraph "Tires") |
| P, price of a new tyre | about 700 EUR | about 700 EUR | - | ours: between the mean budgets per tyre of 563 EUR (2018) and 820 EUR (2024) without VAT (T9, T8); both are upper estimates |
| C_rep, per set | 2 P = 1,400 EUR | 4 P = 2,800 EUR | 4 x 0.5 P = 1,400 EUR | price share source (CT-S5 slide 7, 2011); P ours. Labour, downtime and the value of the casing excluded |
| C_R, per mm removed, per set | 2 x 0.04 P = 56 EUR | 4 x 0.04 P = 112 EUR | 4 x 0.048 P = 134 EUR | ours: regroove 0.12 P (CT-S5) over the restored depth, 3 mm (N) or 2.5 mm (R) |
| Initial state mu_0 | uniform on [0, tau), mean tau/2; or the last reading | same | same | as scoping (stationary renewal; our derivation there) |

**Remarks.**

- **Type R needs casings.** Each retread uses a casing of an earlier tyre, normally a type-N tyre of the same
  fleet. The model does not track casings; their number limits how many drive cells can be of type R.
- **Cost per km, drive set (ours).** With one regroove per life (4 x 0.12 P = 336 EUR): type N
  (2,800 + 336) EUR / 101,000 km = 0.031 EUR per km; type R (1,400 + 336) EUR / 76,000 km = 0.023 EUR per km
  (life with the regroove, section 4). Type R is cheaper per km even with its faster wear, before labour,
  downtime and the casing.
- **Steer axle.** Only type N, in its high-load version: load index 152 at 8.5 bar or more, or 150 at
  9.0 bar, for the 7.5 t front axle of the eCitaro (section 1).
- **Calendar ageing.** No increment on idle days (section 4).

## 6. Could not obtain

| Item | What happened (11 Dec 2026) | Why it looks worthwhile |
|---|---|---|
| UN Regulation 109 (retreaded C2 and C3 tyres), EU publication 2026/308 on EUR-Lex | the PDF link returned 0 bytes; the HTML page returned no text | to check T1's statement that R109 limits the casing age to 10 years (T1 p. 35), which its own Table 6 does not show; and whether R109 sets a tread depth for retreads |
| Swedish VTI survey on tyre wear of electric vehicles (core.ac.uk/works/136216984) | HTTP 403 | a search summary (not evidence) reports 28 professional users, among them bus companies, and causes "acceleration and weight"; a lead for f_BEB |
| Svensk Kollektivtrafik (2024), *Elektrifieringens ekonomiska påverkan på upphandlad busstrafik* (economic impact of electrification on procured bus services) | connection closed by the server | may give tyre costs of battery and diesel buses in Swedish tenders |
| Conti Urban HA 5 technical factsheet, UK, 2024 | HTTP 404 | maker statements on the e-bus version of type N |
| Michelin Truck Tire Data Book 2026 (US), linked from T7a | not tried | regrooving data of the X InCity range |
| Primary documents carried by T1: Tyre Industry Federation guide (2016) p. 8; Michelin *Technical Information: Truck and Bus Tyres*, ed. 24 (2014) | not tried | T1 carries them with locations (official report); the primaries would confirm the wording |
| Prices in CHF of a new tyre, a retread and a regroove of 275/70 R22.5 | two searches found only euro prices on German retail pages (search summaries, not read, not used); no Swiss price page found | C_rep and C_R in CHF; a Swiss tender on simap.ch or a supplier quote would give them |
| Tread depth of a European city-bus retread (ContiRe Urban, Michelin Remix) | not found in T5 or in the searches | h0 of type R rests on a US tread offer (T7a) |
| Wear rates of 305/70 R22.5 and 315/60 R22.5 on buses | none found | needed for a size-based pair (section 1) |
| Measured battery-bus factor per tyre type | none found (CT gap G1) | f_BEB is the same estimate for both types |
