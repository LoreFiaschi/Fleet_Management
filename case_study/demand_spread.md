Status: done on 14 Dec 2026 (searches and reading of that day). Sources S1 to S12 in section 3; options for the simulator in section 4; sources that could not be read in section 5. Section 6 (14 Dec 2026): the Hardbrücke counts (S3) downloaded and the day-to-day spread measured; script `scripts/loads/hardbruecke_spread.py`, table `data/hardbruecke_spread_by_hour.csv`. Next: the user decides on the split of sigma proposed in section 6.5.

# Spread of the passenger load of a city bus (evidence for the simulator)

Scope: how much the load of one planned bus trip varies between days around its mean, and how to draw it in the simulator (`spec/simulator_spec.tex`, Step 5, block "Passenger load"). The hourly profile itself is in the VBZ means (`line_loads.md`, section 7). CV means coefficient of variation, the standard deviation divided by the mean. APC means automatic passenger counter.

## 1. Summary

The VBZ open data give only means per planned trip and stop segment, with the number of measurements behind each mean; no Zurich source found gives the spread between days of one trip. One Zurich stop, Hardbrücke (served by line 83), has boardings counted every 5 minutes since 2020, which could measure a day-to-day spread in Zurich. The published APC evidence (Portland, Montreal, Uppsala, Espoo and the US planning guidance of TCRP, the Transit Cooperative Research Program) points to a CV of about 0.3 for the load of one timetable trip across weekdays. Values from 0.2 to 0.5 appear when the trips of one period are pooled, or when loads are small. Part of the spread comes from irregular headways. No source fits a distribution shape to the loads of one trip across days. The negative binomial, a Poisson count whose mean is scaled by a gamma "day factor", is the standard count model with these two features: it is positive, and its relative spread falls as the mean grows. Energy studies of electric buses use fixed mean loads, uniform draws from empty to full, or a resampling of measured runs.

## 2. Findings

| Quantity | Value | Setting | Source and location | Basis |
|---|---|---|---|---|
| What the VBZ data hold per trip and segment | means of boardings, alightings and load; number of measurements; no standard deviation, percentile, daily value or single measurement | Zurich, VBZ, 2014-2025 | S1, record fields `Einsteiger`, `Aussteiger`, `Besetzung`, `Anzahl_Messungen` | record read in full |
| Counting rule | each timetabled trip counted at least 20 times a year (ZVV rule); means per day type | Zurich, VBZ | S2 | read in full |
| Zurich counts per day | persons boarding and alighting per 5 minutes, per platform, all lines of the stop together | Zurich, stop Hardbrücke (bus 33, 72, 83, tram 8), from 2020 | S3, record | record read in full; data not opened |
| Day-to-day CV of one timetable trip | 0.3 (planning value, "conservative", for trip passenger-miles; our reading: equal to the CV of the trip's length-weighted mean load) | US transit agencies, weekdays | S5, Section 9.2.2, p. 65 | read in part |
| CV between the timetable trips of a route | 0.9 | as above | S5, Section 9.2.2, p. 65 | read in part |
| CV of the load at the peak load point, peak hour, trips and days pooled | 0.29-0.42 (AM, mean 0.35); 0.27-0.37 (PM, mean 0.32); mean loads 27-45 | Portland, Tri-Met, 10 routes, weekdays Dec 2001-May 2002 | S4, Table 1, p. 27; text p. 10 | read in full |
| Effect of headway delay on the peak load | +2.6 (AM) and +2.0 (PM) persons per minute; R² of the load models 0.01-0.40 | as above | S4, p. 13; Table 2, pp. 28-29 | read in full |
| CV against headway | smaller CV of peak loads on trips with longer scheduled headways | as above | S4, p. 15 | read in full |
| Same departure across weekdays | busiest links: maximum over 17-29 days 1.3-1.9 times the mean; average standard deviation 0.46 passengers per seat (about 22 passengers on 47 seats); our rough conversion: CV 0.18-0.45 | Uppsala, city buses, morning peak, Jan-May 2018 | S7, pp. 14-18 | read in full |
| CV of boardings plus alightings per trip segment, within a time-of-day period | mean 0.48 (route 67: 0.45; route 467: 0.50); mean 32.5 per segment | Montreal, STM, routes 67 and 467, weekdays 2007-2011 | S6, Table 2, p. 13 | read in part |
| Spread of the run-average load | mean 6.1 (measured) and 6.42 (synthetic); standard deviation 2.38, so CV 0.37; run means 2.3-12.1 | Espoo, line 11, 37 runs by hand count, 2016-2017, a quiet line | S9, Section 3.1, Table 3 | read in part |
| Mass of a passenger | 68 kg (US Federal Transit Administration bus testing) | energy study | S9, Section 3.1 | read in part |
| Energy effect of mass | about 0.05 kWh/km per 1000 kg for a battery-electric bus on the reference cycle | Espoo, simulation | S9, Section 3.3 | read in part |
| Payload in energy uncertainty studies | uniform from empty to full: total mass uniform on [8500, 15000] kg; or uniform 0 to 40 passengers | Espoo (simulation); GTFS routes (simulation) | S8, Table 1, Section 3.3; S10, Section II-B1 | read in part |
| Demand in transit simulation | Poisson arrivals at stops with fixed rates; no day factor | Stockholm, BusMezzo | S11, Eq. 5, p. 10; Section 4.3 | read in part |
| Negative binomial as Poisson-gamma mixture | E = μ, var = μ(1 + σ²μ), σ² the variance of a mean-one factor | statistics | S12, Section 2, pp. 3-4 | read in full |
| APC counting error | random error about 0.5 passengers per stop (CV 0.37); bias +4.24 % (ons) and +5.37 % (offs) on one bus type | Portland, Tri-Met | S5, Section 8.1, p. 55 | read in part |
| Shape of the distribution of one trip's load across days | no empirical fit found | - | - | - |

## 3. Sources read

### 3.1 Zurich and Swiss data

**S1. VBZ, "Fahrgastzahlen VBZ" (passenger counts of the VBZ), open-data portal of the city of Zurich.** Record https://data.stadt-zuerich.ch/api/3/action/package_show?id=vbz_fahrgastzahlen_ogd, read in full on 14 Dec 2026 (description, remarks, all 34 field definitions, 22 resources). Basis: the record read in full; no data file opened for this dossier (the 2025 file is described in `line_loads.md`).

- Values: "berechnete Jahreswerte" (computed yearly values) and "berechnete Mittelwerte einzelner Fahrplanfahrten" (computed means of single timetable trips).
- `Einsteiger`, `Aussteiger`, `Besetzung`: each is the "Mittelwert ... aus den berücksichtigten Messungen" (the mean over the measurements used); estimated when `Anzahl_Messungen` = 0.
- `Anzahl_Messungen`: "Anzahl Messungen welche für diese Fahrt berücksichtigt worden sind" (number of measurements used for this trip).
- No field gives a standard deviation, a percentile, a minimum or maximum, a count per day, or the single measurements. The only measure of the sample is `Anzahl_Messungen`.
- The other fields are keys, times, distances, extrapolation days (`Tage_DTV`, `Tage_DWV`, `Tage_SA`, `Tage_SO`, night network) and vehicle capacities (`SITZPLAETZE`, `KAP_1m2` to `KAP_4m2`: all seats plus 1 to 4 persons per m² of standing area, file `GEFAESSGROESSE.csv`).
- Consequence: the spread between days of one trip cannot be computed from this dataset. With `Anzahl_Messungen` per trip, the standard error of the mean could be computed only if a coefficient of variation is assumed from elsewhere.

**S2. VBZ blog post "Zahlen, bitte!"** (N. Klinger, vbzonline.ch, 15 Mar 2017), https://vbzonline.ch/zahlen-bitte/, linked from the record S1. Read in full on 14 Dec 2026 (one web page, raw text).

- Sensors above the doors; a person is counted above a height of one metre; 124 vehicles had counters (2017).
- ZVV (Zürcher Verkehrsverbund, the transport association of the canton of Zurich) rule: "Mindestens 20 Mal pro Jahr ... werden sämtliche Kurse während allen im Fahrplan enthaltenen Zeiten mit einem Zählfahrzeug befahren" (at least 20 times a year, every run at every time of the timetable is driven by a counting vehicle).
- Note: the 2025 file has a median of 4 measurements per segment on line 31 and 7 on line 83 (`line_loads.md`, check 3), fewer than 20. The year has several timetable versions and day types, which may split the counts; not checked.
- Means per day type (weekday, Saturday, Sunday and holiday), line, stop and departure time, extrapolated with 251 weekdays, 52 Saturdays and 62 Sundays and holidays.
- No measure of the spread between days, and no error rate of the counters.

**S3. VBZ, "Fahrgastfrequenzen an der VBZ-Haltestelle Hardbrücke"** (passenger flows at the VBZ stop Hardbrücke), open-data portal of the city of Zurich, https://data.stadt-zuerich.ch/dataset/vbz_frequenzen_hardbruecke. Record (API `package_show?id=vbz_frequenzen_hardbruecke`) read in full on 14 Dec 2026; no data file opened.

- Lines at the stop: bus 33, 72, 83 (a line of the case study) and tram 8.
- Persons in and out, every 5 minutes, per platform (Ost: towards Schiffbau; West: towards Hardplatz) and per counting line. The counting line "VBZ" counts the persons who leave a VBZ vehicle onto the platform and those who board a VBZ vehicle.
- From 1 Jan 2020 to the day before the download, updated continuously, licence CC0, "Test-System".
- Known faults: platform Ost faulty Jan to Jul 2023; platform West faulty Dec 2019 to Dec 2023; no data 20 Dec 2023 to about 15 Jan 2024.
- Use: the only Zurich source found with counts per day. It gives the day-to-day spread of the boardings at one stop, per 5 minutes, for all four lines together (the lines are not separated). It does not give the load on board.
- Files that would be needed (not downloaded; for the user to approve): `frequenzen_hardbruecke_2025.csv` (30,645,270 B) or `frequenzen_hardbruecke_2025.parquet` (3,800,442 B); `frequenzen_hardbruecke_2024.csv` (29,629,293 B) or `.parquet` (3,689,784 B). Base URL `https://data.stadt-zuerich.ch/dataset/vbz_frequenzen_hardbruecke/download/<file>`.

**Searched without result (14 Dec 2026).** The city portal lists 30 datasets for "vbz" and 3 for "fahrgast"; besides S1 and S3 none holds passenger counts (the others are timetables, running times, sites, sales points). SBB publishes an occupancy forecast on opentransportdata.swiss (JSON and SIRI); the portal page answered 403 and was not read, so its content is not claimed here.

### 3.2 Measured spread of bus loads

**S4. Strathman, J. G., Kimpel, T. J., Callas, S. (2003). "Headway deviation effects on bus passenger loads: analysis of Tri-Met's archived AVL-APC data."** Working paper, Center for Urban Studies, Portland State University, and Tri-Met, January 2003 (TransNow support). PDF: https://nacto.org/wp-content/uploads/6_Strathman-Kimpel-and-Callas_Headway-Deviation-Effects-on-Bus-Passenger-Loads-Analysis-of-Tri-Met%E2%80%99s-Archived-AVL-APC-Data_2013.pdf. Basis: read in full on 14 Dec 2026 (31 pages, text and tables), except Figure 1 (an image, not viewed). Page numbers below are the printed ones.

- Setting: Portland (Oregon), Tri-Met, 10 of 99 bus routes, weekdays, Dec 2001 to May 2002; APC on about 70 % of the buses; peak hour only (AM in-bound, PM out-bound); 6,393 AM and 6,200 PM trips (p. 12). Buses of 43 and 39 seats (p. 19, footnote 2).
- Quantity: the load at the peak load point of each trip. The coefficient of variation (CV, standard deviation over mean) is taken over all peak-hour trips of a route in the period. It therefore mixes the spread between the trips of the hour and the spread between days; the paper does not separate them.
- Table 1 (p. 27): mean peak load 27.4 to 44.9 persons; CV 0.29 to 0.42 (AM; mean of the ten routes 0.35) and 0.27 to 0.37 (PM; mean 0.32). Text (p. 10): CV values "generally range from .30 to .40, which is fairly substantial for peak hour service".
- Cause: a one-minute headway delay adds about 2.6 (AM) and 2.0 (PM) persons to the peak load; one standard deviation of headway delay (2.7 and 4.0 min) adds 7.0 and 8.0 persons (p. 13). The two-stage regressions of Table 2 (p. 28-29) have R² 0.01 to 0.40, so headway explains only part of the spread.
- The CV of the peak loads was smaller for trips with longer scheduled headways (p. 15).
- Distribution shape: not given.

**S5. Furth, P. G., Hemily, B., Muller, T. H. J., Strathman, J. G. (2006). TCRP Report 113: "Using archived AVL-APC data to improve transit performance and management."** Transportation Research Board, Washington, D.C. (ISBN 0-309-09861-0). PDF: https://ocw.mit.edu/courses/1-259j-transit-management-fall-2006/70901041ebf48a357b97288097c4ea28_tcrp_rpt_113.pdf (copy on MIT OpenCourseWare; the TRB server did not answer). Basis: read in part on 14 Dec 2026: Section 4.7 (pp. 36-38, demand analysis, with Figure 6), Section 8.1 (p. 55, count accuracy), Sections 9.1 and 9.2 (pp. 64-65, sample size); 94 PDF pages in all. The claims below are about these parts only. Page numbers are the printed ones.

- Demand of a route has three dimensions: along the route, between scheduled trips, and "between days" (Section 4.7.1, p. 36).
- Sample-size rule for passenger-miles (Section 9.2.2, p. 65): the assumed coefficients of variation of trip-level passenger-miles are cv2 = 0.9 between the timetable trips of a route and cv3 = 0.3 for the daily values of a given timetable trip. The values are "conservative estimates based on experience with data from many transit agencies". Most variation is due to where a trip falls in the timetable, "rather than random differences between days".
- Since passenger-miles of a trip = mean load on board × trip length, and the length is fixed, cv3 = 0.3 is also the day-to-day CV of the length-weighted mean load of one timetable trip (our reading).
- Recommendation: monitor and schedule by 85th- or 90th-percentile loads rather than means, because load variability differs between routes (Section 4.7.1, p. 37; Chapter 9.1, p. 64). Figure 6 (p. 38, line 25 of HTM, The Hague, 7:00-9:00, four weekdays of Nov 2001) shows minimum, mean, 85th percentile and maximum segment loads.
- APC accuracy: the random count error at Tri-Met was about 0.5 passengers per stop for ons and offs, CV 0.37; bias of +4.24 % (ons) and +5.37 % (offs) for one bus type (Section 8.1, p. 55). Count error adds to the observed spread.
- Distribution shape: not given in the parts read.

**S6. Diab, E. I., El-Geneidy, A. M. (2013). "Variation in bus transit service: understanding the impacts of various improvement strategies on transit service reliability."** Public Transport 4(3), 209-231. https://doi.org/10.1007/s12469-013-0061-0. Read from the authors' manuscript, https://tram.mcgill.ca/Research/Publications/St_Michel_variation.pdf. Basis: read in part on 14 Dec 2026 (data and method, pp. 7-8; Table 1; Section 4.1 and Table 2, pp. 12-13; manuscript page numbers); the claims below are about these parts only.

- Setting: Montreal (STM), bus routes 67 and 467 on boulevard Saint-Michel, APC and AVL stop records, weekdays from 1 Jan 2007 to 21 Apr 2011 (weekends and holidays removed); 255,000 trip segments of about 1.7 km (p. 7).
- Groups: trip segments grouped by improvement period, time of day (AM peak, PM peak, midday, night, early morning), bus type, route, direction and segment; at least 25 and on average 530 trip segments per group; 478 groups (pp. 7-8).
- Table 2 (p. 13): passenger activity (boardings plus alightings) per trip segment, mean 32.5, standard deviation 18.7. Within a group, CV of passenger activity: mean 47.7 % (standard deviation over groups 7.3 %); route 67: 44.7 %; route 467: 50.4 %. CV of segment running time within a group: 15.2 %.
- The group CV mixes the spread between the trips of one time-of-day period and the spread between days; it is a CV of boardings plus alightings, not of the load on board.

**S7. Pyddoke, R. (2020). "Analysis of daily variation in bus occupancy rates for city-buses in Uppsala and optimal supply."** VTI Working Paper 2020:8, Swedish National Road and Transport Research Institute. PDF: https://www.diva-portal.org/smash/get/diva2:1522430/FULLTEXT01.pdf. Basis: read in full on 14 Dec 2026 (26 PDF pages; the text and the captions; the figures were read through their axis labels in the text layer, not viewed as images). Page numbers below are the printed ones.

- Setting: Uppsala (Sweden), city buses, January to May 2018; about 14 % of the city buses have counters, rotated so that each departure is covered at least sometimes in a year (p. 5). Standard bus: 47 seats and 66 standing places (p. 6). Occupancy rate = passengers on board over seats (p. 2, footnote 1).
- This is the one measurement found that keeps the same departure (line, direction, departure time) apart and shows its spread between weekdays (p. 2-4, p. 14).
- Section 4 (p. 14-18): minimum, mean and maximum occupancy rate per link for six morning-peak departures, from 8 to 29 observed weekdays each (Figures 16-21). Examples at the busiest links: line 3 at 7:33, 17 days, mean just below 1.5, maximum near 2.0, minimum about 0.6 (p. 14); line 4 at 7:26, 21 days, mean below 1.3, maximum almost 2.3 (p. 16); line 8 at 7:32, 29 days, mean below 1.2, maximum almost 2.3, minimum at most 0.26 (p. 17).
- Summary statistic: "an average standard deviation in occupancy rate of 0.46" (p. 18, repeated p. 22), in units of passengers per seat, so about 0.46 × 47 ≈ 22 passengers. The paper does not say over which links the standard deviation is averaged, and gives no CV and no distribution shape.
- Our reading (not stated in the paper): on the busiest links, the maximum over 17 to 29 weekdays is about 1.3 to 1.9 times the mean. If loads were normal with CV c, the expected maximum of 20 draws is about mean × (1 + 1.87 c), so the ratios 1.33 (line 3), 1.77 (line 4) and 1.92 (line 8) correspond to c ≈ 0.18, 0.41 and 0.45 (for line 8 with 29 days, expected maximum factor 2.04). This is a rough check: the maximum of few draws is itself very variable.
- Counting quality: negative net loads at the end of the line occur and were deleted (p. 5).

### 3.3 Passenger load in energy studies of electric buses

**S8. Vepsäläinen, J., Otto, K., Lajunen, A., Tammi, K. (2019). "Computationally efficient model for energy demand prediction of electric city bus in varying operating conditions."** Energy 169, 433-443. https://doi.org/10.1016/j.energy.2018.12.064 (open access, CC BY; read from the Aalto repository copy, https://acris.aalto.fi/ws/portalfiles/portal/31175510/ENG_Veps_l_inen_et_al_Computationally_efficient_model_Energy.pdf). Basis: read in part on 14 Dec 2026 (abstract, Table 1, Sections 3.1 to 3.3, conclusions; pp. 433-440); the claims below are about these parts only.

- Setting: a 12 m light-weight battery-electric city bus, Espoo (Finland); simulation, not measurement.
- Payload: the total mass is one of 14 uncertain factors, range [8500, 15000] kg, from the curb mass of 8500 kg to the maximum load of 6500 kg (Table 1, p. 435; Section 3.1). In the sensitivity analysis all factors are uniformly distributed on their ranges (Section 3.3, p. 437). The uniform payload is a modelling choice, not a measured distribution.
- Result: energy demand 1.20 kWh/km mean, standard deviation 0.32 kWh/km (Table 2, p. 437); ambient temperature, rolling resistance and payload together give 88.2 % of the variance (p. 437, Fig. 6).

**S9. Kivekäs, K., Lajunen, A., Vepsäläinen, J., Tammi, K. (2018). "City bus powertrain comparison: driving cycle variation and passenger load sensitivity analysis."** Energies 11(7), 1755. https://doi.org/10.3390/en11071755 (open access; HTML full text https://www.mdpi.com/1996-1073/11/7/1755/htm). Basis: read in part on 14 Dec 2026 (Sections 3.1, 3.3 and 4.1, Tables 2 and 3), through a fetch tool that returns extracts of the HTML page; the PDF (over 10 MB) could not be fetched. The claims below are about these parts only.

- Setting: line 11 in Espoo (Finland), Friisilä to Tapiola, a line that "is not particularly busy" (Section 4.1); battery-electric bus of 10,500 kg curb mass (Section 3.3).
- Measured: passengers logged by hand on 37 runs between March 2016 and February 2017 (Section 3.1). Mean number on board over a run 6.1; the highest run mean 12.1 and the lowest 2.3; the highest number observed 29.
- Synthetic cycles: passenger numbers drawn from "the probabilities found in the measured cycles" (Section 3.1; no parametric distribution named). Table 3: mean of the run-average load 6.42, standard deviation 2.38 (so CV 0.37), minimum 0.29, maximum 14.57.
- Mass of a passenger: 68 kg, after the bus-testing rules of the US Federal Transit Administration (Section 3.1); the same value as `pax_mass_kg` of our simulator.
- Effect on energy: on the reference cycle, 1000 kg of extra mass added about 0.05 kWh/km for the battery-electric bus (0.13 to 0.25 kWh/km for the other powertrains) (Section 3.3). In the variance decomposition over the synthetic cycles, the mean passenger load had the largest uncorrelated share of the consumption of the battery-electric bus, 6.64 % (Section 4.1).
- Note: the runs cover different hours, so the CV 0.37 mixes the hourly profile with the spread between days.

**S10. Vijay, U., Woo, S., Moura, S. J., et al. (2022). "Valuation of public bus electrification with open data."** arXiv:2209.12107; the search listing names a journal version (Journal of Advanced Transportation, 2023, https://doi.org/10.1155/2023/5021883), not read. HTML: https://arxiv.org/html/2209.12107. Basis: read in part on 14 Dec 2026 (Section II-B1 and Appendix A-B, through a fetch tool that returns extracts); the claims below are about these parts only.

- Setting: 40-foot city buses, routes from GTFS timetables (no measured loads; GTFS has no ridership).
- Passengers: "We vary the travel scenarios from an empty to a full bus, uniformly", with a peak occupancy of 40 passengers and 70 kg per passenger (Section II-B1, Nomenclature). A uniform draw, not an empirical one.

### 3.4 Demand models in transit simulation

**S11. Cats, O., West, J., Eliasson, J. (2016). "A dynamic stochastic model for evaluating congestion and crowding effects in transit systems."** Transportation Research Part B 89, 43-57. https://doi.org/10.1016/j.trb.2016.04.001. Accepted manuscript: https://pure.tudelft.nl/ws/files/11510486/Cats_et_al_TR_B_2016b.pdf. Basis: read in part on 14 Dec 2026 (Section 3.3 "Passenger arrival" and "Boarding decision", Section 4.3 "Demand representation", opening of Section 5; manuscript pp. 10 and 17-18); the claims below are about these parts only.

- Model: BusMezzo, an agent-based transit simulator; Stockholm, south-eastern corridor, morning peak 7:00-8:00.
- Passenger arrival at a stop is "a sum of Poisson arrival processes"; the number arriving between two vehicle visits, per destination, is Poisson with mean (arrival rate × time between the visits) (Eq. 5, p. 10).
- The arrival rates come from a fixed demand matrix of a demand model (SIMS), constant across runs (Section 4.3, p. 17); 10 runs per scenario (Section 5).
- So the only spread is the Poisson one; there is no day factor.

**S12. Rodríguez, G. (2013, revised 2022). "Models for count data with overdispersion."** Addendum to the GLM course notes, Princeton University. https://grodri.github.io/glms/notes/c4a.pdf. Basis: read in full on 14 Dec 2026 (7 pages).

- Poisson: variance = mean (Section 1, p. 1).
- Negative binomial as a Poisson-gamma mixture (Section 2, pp. 3-4): if Y | θ ~ Poisson(μθ) and θ ~ gamma with mean 1 and variance σ², then Y is negative binomial with E(Y) = μ and var(Y) = μ(1 + σ²μ).
- The two moments hold for any θ with mean 1 and variance σ², gamma or not (p. 4, law of iterated expectations).
- This is the "NB2" form in common use (p. 6).

## 4. What the simulator could do

Both options keep the VBZ mean profile $\bar n_{r,s,h}$ of Step 5 and multiply it by a random factor per departure, so the expected load stays the VBZ mean and the shape along the route stays the VBZ shape. The cap at the bus capacity stays; the report should give the share of capped stretches, because the cap lowers the mean slightly.

### Option 1: a gamma day factor with a fixed CV

- For each simulated departure $j$: $\theta_j \sim \text{Gamma}(\text{shape } k = 1/c^2,\ \text{scale } c^2)$, so $E\theta_j = 1$ and $\text{CV}(\theta_j) = c$.
- Load on the stretch after stop $s$: $n_{j,s} = \min(\text{capacity},\ \theta_j\, \bar n_{r,s,h})$.
- Parameter: $c = 0.3$, the day-to-day CV of one timetable trip of S5 (Section 9.2.2, p. 65), in the middle of S4 (0.27-0.42) and of our conversion of S7 (0.18-0.45). Sensitivity runs: $c = 0.2$ and $c = 0.4$.
- Why gamma: positive and right-skewed, and the mixing law of the negative binomial (S12). A lognormal with the same CV would serve as well; no source decides between them (section 5).
- Limit: the same relative spread for all loads. For small loads (lines 99, 76, 42, mean peak loads 7 to 10 in `line_loads.md`) the Poisson noise of the passenger arrivals alone gives a CV of 0.3 to 0.4 ($1/\sqrt{\mu}$), so Option 1 understates their spread.

### Option 2: a negative-binomial spread that depends on the mean

- Model (S11 and S12): passengers arrive as Poisson counts, and a day factor with mean 1 and variance $\sigma^2$ scales their rate. Then the load on a stretch has mean $\mu$ and variance $\mu + \sigma^2\mu^2$, so $\text{CV}^2 = 1/\mu + \sigma^2$ (S12, Section 2).
- Draw per departure: $\theta_j \sim \text{Gamma}$ with mean 1 and $\text{CV}_j^2 = \sigma^2 + 1/\bar\mu_j$, with $\bar\mu_j$ the mean load of the departure along its route (length-weighted mean of $\bar n_{r,s,h}$). Then $n_{j,s} = \min(\text{capacity},\ \theta_j\, \bar n_{r,s,h})$. This keeps the first two moments of the negative binomial for the trip's mean load. It does not reproduce the stop-to-stop counting noise, which matters little for the mass.
- Parameter: $\sigma = 0.25$. Our derivation: S5's CV of 0.3 for a trip with mean load $\mu$ between 20 and 70 gives $\sigma^2 = 0.09 - 1/\mu$, so $\sigma$ between 0.20 and 0.28 (this treats the trip's mean load as one Poisson count, an approximation). Sensitivity runs: $\sigma = 0.15$ and $\sigma = 0.35$.
- Resulting CV with $\sigma = 0.25$: 0.51 at $\mu = 5$; 0.40 at $\mu = 10$; 0.34 at $\mu = 20$; 0.30 at $\mu = 40$; 0.28 at $\mu = 70$. At mean loads 27 to 45 this gives 0.29 to 0.32, in the lower half of S4's range (0.27-0.42, where pooled trips and headway effects add spread), and roughly agrees with S9 (CV 0.37 at a mean of about 6, where Option 2 gives 0.48; the hand counts of S9 cover several hours and are run averages, so they smooth the stop-to-stop noise).
- Full version, if the stop-to-stop noise is wanted: draw boardings per stop as Poisson with mean $\theta_j \bar b_{i}$ and let each passenger alight with the VBZ alighting shares. This needs the mean boardings and alightings per stop and hour (`Einsteiger`, `Aussteiger` of `REISENDE.csv`), which `vbz_stop_hour_loads.csv` does not hold yet.

Recommendation: Option 2. It costs one line more than Option 1, and it gives the small lines of the case study their larger relative spread.

### Choices that the evidence does not fix

- **Correlation between departures.** S5's CV is per trip and day. No source separates a factor common to all departures of a day (weather, events) from the noise of single departures. Independent factors average out over the 10 to 20 trips of a block; a common factor does not. Default: independent per departure. Bound: one run with one common factor per day ($\theta$ shared by all departures of the day, same CV).
- **Hour of day.** No source gives the CV by hour. S4 covers peak hours only; S6 pools by period; S7 the morning peak. Option 2 already gives off-peak trips, with smaller means, a larger relative spread.
- **Convex damage laws.** Where a damage law is convex in the load, the mean damage grows with the spread, so the spread changes the expected wear, not only its range (our reasoning; to be checked against the laws of Step 7).

### Check with Zurich data (needs the user's approval to download)

- Files: `frequenzen_hardbruecke_2025.csv` (30,645,270 B) and `frequenzen_hardbruecke_2024.csv` (29,629,293 B), or the Parquet copies (3,800,442 B and 3,689,784 B), from `https://data.stadt-zuerich.ch/dataset/vbz_frequenzen_hardbruecke/download/<file>` (S3; licence CC0).
- Measure: on weekdays, the persons boarding VBZ vehicles (counting line "VBZ", column `Out`) per platform and hour; their CV across days for each hour. Hourly counts there are large, so the Poisson part is small and the CV estimates the common day factor of that stop and hour. The counts mix four lines (bus 33, 72, 83 and tram 8); the two platforms, one per direction, are counted apart. The record lists faulty periods (S3); none falls in 2024 or 2025, but there are no data from 1 to about 15 Jan 2024.
- Use: a Zurich value for $\sigma$ (Option 2) and the size of a common day factor, by hour.

## 5. Gaps

- **No Zurich spread.** The VBZ data hold only means (S1). The single measurements behind `Anzahl_Messungen` exist at VBZ (S2: each trip is counted at least 20 times a year); asking VBZ for them is the user's decision. S3 gives one stop only.
- **The VBZ means are themselves estimates.** With a CV of 0.3 between days and the median of 4 measurements per segment on line 31 (`line_loads.md`, check 3), the standard error of a mean is about 0.3/√4 = 15 % of it (our computation). Part of the spread between planned trips in `line_loads.md` is this sampling error.
- **No fitted distribution shape.** No source read fits normal, lognormal, gamma or negative binomial to the loads of one trip across days. The gamma factor rests on the standard count model (S12), not on transit data.
- **APC error inside the observed CVs.** S4, S6 and S7 do not remove the counting error (S5: random error CV 0.37 per stop), so their CVs slightly overstate the true spread.
- **Age and place of the evidence.** S4 (2003) and S5 (2006) are older than ten years; S7 (2020) and S9 (2018) are recent. None is Swiss.
- **Not read** (14 Dec 2026):
  - Guenthner, R. P., Sinha, K. C. (1983), "Modeling bus delays due to passenger boardings and alightings", Transportation Research Record 915 (https://onlinepubs.trb.org/Onlinepubs/trr/1983/915/915-002.pdf). A search snippet says it found the negative binomial acceptable for boardings and alightings per stop; worthwhile for the shape. The TRB server reset every connection.
  - Transportation Research Record 1013 (1985), paper 1013-009 (https://onlinepubs.trb.org/Onlinepubs/trr/1985/1013/1013-009.pdf). A search snippet says that its sampling plans for bus monitoring depend on between-day and within-day CVs of passenger loads. Worthwhile for measured between-day CVs. Same server failure. The "Transit Data Collection Design Manual", which S5 cites for load sampling (S5, Section 9.1, p. 64), was not searched further.
  - Wang et al. (2021), "A two-stage method for bus passenger load prediction using automatic passenger counting data", IET Intelligent Transport Systems, https://doi.org/10.1049/itr2.12018 (search listing: 1,804 trips over 12 days). The publisher answered 403.
  - Jenelius, E. (2020), "Personalized predictive public transport crowding information with automated data sources", Transportation Research Part C 117; no open copy found. Worthwhile for the error of a historical-mean load predictor, which is the spread around the mean.
  - An Aalto University thesis, "Uncertainty in electric bus mass and its influence in energy consumption" (https://aaltodoc.aalto.fi/handle/123456789/27101); the search listing says it models passenger numbers per stop from measured data. The repository showed a bot check, which was not passed.
  - SBB occupancy forecast on opentransportdata.swiss: the portal answered 403; not read.
- **Checked, no number for the spread.** Jenelius, E. (2018), "Public transport experienced service reliability: integrating travel time and travel conditions", Transportation Research Part A 117, 275-291, https://doi.org/10.1016/j.tra.2018.08.026 (read in part: the abstract and the passages on loads, from the KTH preprint https://kth.diva-portal.org/smash/get/diva2:1243177/FULLTEXT01): it uses APC loads of a Stockholm bus line; the parts read give no spread of the loads. Berrebi, S. J., Joshi, S., Watkins, K. E. (2021), "On bus ridership and frequency", Transportation Research Part A 148, 140-154, https://doi.org/10.1016/j.tra.2021.03.005 (not read: a fetch tool's summary of the open copy says that it uses mean weekday ridership per stop and reports no spread; not checked further).

## 6. Spread measured at Hardbrücke (14 Dec 2026)

Basis: the two data files read in full by the script (2024: 704,878 rows; 2025: 729,227 rows; columns `In`, `Out`, `Timestamp`, `Name`; CC0). Counting lines used: "Ost-VBZ Total" and "West-VBZ total" (persons at the VBZ vehicles of the two platforms; bus 33, 72, 83 and tram 8 pooled). A 5-minute slot without people has no row; the script counts it as 0.

### 6.1 Method

- **Data from 16 Jan 2024** (14:55 on that day) to 31 Dec 2025. The first day is partial and is dropped.
- **Kept days:** Monday to Friday. Removed: the 20 public holidays of the canton of Zurich on weekdays (Neujahr, Berchtoldstag, Karfreitag, Ostermontag, 1 May, Auffahrt, Pfingstmontag, 1 August, 25 and 26 Dec; Sechseläuten of the city added; dates in the script, my own calendar computation, not checked against an official list); 2 days without any row (20 and 21 Feb 2025); 7 fault days with a run of at least 12 empty 5-minute slots (one hour) between 6:00 and 22:00 (13, 14 and 20 Mar 2024; 19 Feb and 11 Nov 2025; platform West only on 8 and 9 Aug 2024). **Result: 482 weekdays; 370 of them outside the school holidays.**
- **School holidays of the city of Zurich** (dates in the script): 2024/25 and 2025/26 from the school plans "Datenplan 2024/25" (Schule Chriesiweg) and "Elternagenda 2025/26" (Schule Freilager) on stadt-zuerich.ch; Sport, Frühlings and Sommerferien 2024 from a search result that quotes the city's list, consistent with the week rule of the city page https://www.stadt-zuerich.ch/schulferien.html (Sport weeks 7-8, Frühling 17-18, Sommer 29-33, Herbst 41-42). I could not open the city's own multi-year list (the PDF answered 404; the open-data file answered 403). Also removed in the school-holiday set: the school-free bridge day 30 May 2025.
- **Quantities:** per platform and hour, the daily sum of `In`, of `Out` and of `In + Out`. **Which of `In` and `Out` is boarding is not stated in the files and I could not decide it from the hourly profile** (section 4 assumed `Out`); `In + Out` does not depend on it.
- **Statistics:** mean m, standard deviation sd (n − 1), CV = sd / m, and sigma_day = sqrt(max(0, CV² − 1/m)). The Poisson term 1/m is small here (m of 100 to 1,500 per hour; at m = 500 it is 0.045).
- **Adjusted rows** (column `adjusted` = 1 in the CSV): each daily value is divided by the mean of its group (Monday, Tuesday-Thursday or Friday, times calendar quarter) before sd is taken. This removes a weekday pattern and a trend.
- **What sigma_day is.** The spread of a common day factor at the level of one hour, several departures and four lines pooled. It is a lower bound of the spread of one departure's load, because pooling departures averages out their own noise (headway irregularity, S4; counting error, S5). It also counts people crossing the counting line, not the load on board.

### 6.2 Result: sigma_day by hour band (median over platforms and hours of the band, hours with m ≥ 20)

| Hour band | m, In + Out per hour | sigma_day, In + Out, school holidays removed | same, all 482 weekdays | same, school holidays removed and day of week and quarter adjusted | sigma_day, In and Out apart (school holidays removed) |
|---|---|---|---|---|---|
| early (5-6) | 451 | 0.08 | 0.15 | 0.05 | 0.09 / 0.09 |
| morning peak (7-8) | 1,362 | 0.13 | 0.22 | 0.07 | 0.13 / 0.14 |
| midday (9-15) | 507 | 0.10 | 0.12 | 0.08 | 0.11 / 0.11 |
| evening peak (16-18) | 1,159 | 0.11 | 0.16 | 0.08 | 0.13 / 0.13 |
| evening (19-23) | 374 | 0.17 | 0.19 | 0.13 | 0.21 / 0.20 |

Hours 0 to 4 are in the CSV but not used (means below 20). In the hourly rows, CV is 0.10 to 0.15 in the peaks and 0.17 to 0.23 in the evening; the CSV has every hour, platform and quantity.

### 6.3 Day of week and trend

- **Day of week** (school holidays removed, In + Out, CV within the weekday group): 0.07 to 0.12 in all bands for Monday, Tuesday to Thursday and Friday, except the evening, 0.12 (Mon) to 0.20 (Fri). The level differs by weekday (morning peak 1,199 on Friday against about 1,660 on Tuesday to Thursday, platform Ost), so the pooled value of the table contains a weekday effect; the adjusted column removes it and lowers sigma_day by about 0.04 to 0.06.
- **Trend** (Tuesday to Thursday, school holidays removed, daily total 7:00-18:59): the quarterly means lie within about 4 % of each other (Ost 10,628 to 11,158; West 10,087 to 10,815), without a steady direction; the linear trend is +1.9 % (Ost) and +3.0 % (West) over the two years. The hourly CV by quarter is 0.07 to 0.12 and does not move. A trend therefore does not inflate the spread in any visible way.
- **School holidays** raise the spread: for all weekdays, sigma_day in the morning peak is 0.22 against 0.13 outside the holidays. Their level is different (a different population of users), so they are better treated as a separate day type than as spread.

### 6.4 Comparison with the literature (section 3)

- The measured common day factor is **0.10 to 0.13 in the peaks and at midday, up to 0.17 in the evening**, in the term time. This is well below the CV of about 0.3 of one timetable trip across days (S5), the 0.27 to 0.42 of S4 and the 0.18 to 0.45 converted from S7. This is expected: those values are per trip and include the trip's own noise, while the hourly pooling averages it away.
- The proposal's sigma = 0.25 (section 4, Option 2) is therefore about twice the measured common factor and cannot be reduced to it without losing the per-trip noise. It is not contradicted: S5's trip CV of 0.3 at a mean load of 20 to 70 gives sigma from 0.20 to 0.28, and the measured part is a lower bound.
- Not measured here: the share of the trip's own noise (headway irregularity, counting error), the load on board, and the other lines of the case study (the stop has line 83 only, pooled with 33, 72 and tram 8). The count of persons at the doors is not the on-board load.

### 6.5 Recommendation for sigma in the simulator

- **Keep the total sigma = 0.25** for one departure (Option 2 of section 4), because it rests on the per-trip evidence (S5, S4) and the Hardbrücke result is a lower bound of it.
- **Split it into two parts**, which also settles the open choice "correlation between departures" (section 4):
  - a factor **common to all departures of one day** with sigma_c = 0.13 (the measured value of the peak hours in the term time; 0.15 to 0.2 if school holidays are mixed in, but those are better a separate day type), applied to every departure of the simulated day;
  - an independent factor per departure with sigma_d = sqrt(0.25² − 0.13²) = 0.21 (not measured; it is what remains of the total, our assumption).
  - Both factors have mean 1; the CV of one departure is as before sqrt(sigma² + 1/mean load).
- **Reason:** the common part does not average out over the 10 to 20 trips of a vehicle block, while the independent part does; so the split changes the spread of the yearly damage of one bus, not the spread of one trip. The measurement fixes only the common part.
- **Sensitivity runs:** sigma_c = 0.08 and 0.20; total sigma = 0.15 and 0.35 as before.
- **To check by the user:** the meaning of `In` and `Out` (boarding or alighting) in the dataset documentation, and, if the exact weekday calendar matters, the school holiday dates of the city's own list.
