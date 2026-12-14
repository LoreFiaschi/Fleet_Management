Status: done on 14 Dec 2026 for the table of weekday loads per stop and hour (section 7, `case_study/data/vbz_stop_hour_loads.csv`, for the simulator). Done on 11 Dec 2026 for the peak load per trip. Peak load per trip computed for the eight lines 31, 89, 70, 67, 83, 99, 76, 42 from the full 2025 file REISENDE.csv (counted, not sampled). Bus sizes are not yet matched to the loads. The numbers are yearly means per planned trip, so single days can be higher (section Limits).

# Passenger load per trip of eight VBZ lines (Hardau case study)

## 1. Data source

| Item | Value |
|---|---|
| Dataset | "Fahrgastzahlen VBZ" (passenger counts of the Verkehrsbetriebe Zürich), open-data portal of the city of Zurich |
| Page | https://data.stadt-zuerich.ch/dataset/vbz_fahrgastzahlen_ogd (record read through the portal API, https://data.stadt-zuerich.ch/api/3/action/package_show?id=vbz_fahrgastzahlen_ogd, 11 Dec 2026) |
| Licence | CC0 (Creative Commons CCZero; licence id `cc-zero` in the record) |
| Years in the dataset | 2014 to 2025 (field `timeRange`; one ZIP per year). The file `REISENDE.csv` holds 2025: its day types are named `...-25` (file `TAGTYP.csv`). Record fields: first published 11.11.2015, last updated 11.03.2025, updated yearly, data quality "Berechnete Werte" (computed values) |
| Files used | `REISENDE.csv` (95,250,100 B, main file), `TAGTYP.csv` (2,705 B), `LINIE.csv` (2,114 B), `HALTESTELLEN.csv` (32,198 B). Downloaded 11 Dec 2026 from `https://data.stadt-zuerich.ch/dataset/vbz_fahrgastzahlen_ogd/download/<file>.csv`; the portal redirected each download to its own file storage. Byte sizes equal the sizes in the record. The files were not executed. `GEFAESSGROESSE.csv` (vehicle size table) was not used. The Parquet and ZIP copies were not used |
| Scratchpad copy | `C:\Users\utente\AppData\Local\Temp\claude\97949f6cddfa4b53\8ffb6609-5b5d-4d3e-a7ff-23337d29b115\scratchpad\loads\dl_<FILE>\<FILE>.csv` (session-scoped) |

What the record says about the values (German original, glossed): "berechnete Mittelwerte einzelner Fahrplanfahrten, nicht permanent gemessene Werte" (computed means of single timetable trips, not permanently measured values). Counting devices are in "etwa 20% der Fahrzeuge" (about 20 % of the VBZ vehicles). The values are stratified by day type and extrapolated to day or period sums. If a planned trip was not measured on a day type, "interpoliert das Zählsystem aus den benachbarten Fahrten" (the counting system interpolates from the neighbouring trips). Where `Anzahl_Messungen` (number of measurements) is 0, boardings, alightings and occupancy are estimated.

Columns used: `Tagtyp_Id` (day type), `Linienname` (line), `Plan_Fahrt_Id` (planned trip), `Richtung` (direction 1 or 2), `Sequenz` (stop order), `Haltestellen_Id`, `Nach_Hst_Id` (next stop; empty at the last stop), `FZ_AB` (departure time at the stop), `Anzahl_Messungen`, `Einsteiger` (boardings), `Aussteiger` (alightings), `Besetzung` (occupancy on the segment from the stop to the next stop), `Tage_DTV` (days for which the day-type version applies).

## 2. Method

- **Trip.** One trip is one (day-type version, line, planned trip, direction), with its stops in the order of `Sequenz`. The file has several versions of the timetable per year (`14-A-25`, `14-B-25`, `14-D-25`, `14-E-25` and so on, valid for different periods). Each version is kept, so a planned trip that exists in two versions counts twice in "n trips".
- **Day type.** The prefix of the version name decides: 14 (Monday-Thursday), 15 (Monday-Friday) and 55 (Friday) are "Weekday"; 66 is "Saturday"; 77 is "Sunday".
- **Load.** Load after stop n = load before stop n + boardings(n) - alightings(n). Peak load of a trip = maximum over the stops of the load after the stop.
- **Two starting loads.** "From zero": the load before the first stop is 0 (the method asked for). "Anchored": the load before the first stop is L0 = `Besetzung`(first segment) - boardings(first stop) + alightings(first stop), the passengers already on board when the planned trip starts. L0 is about 0 for most trips (check 1b). The main result is the anchored peak, because it agrees with the column `Besetzung` on every segment (check 2); the sensitivity table gives the from-zero peaks.
- **Statistics.** Per line: number of trips, mean, 90th and 95th percentile (nearest rank, no interpolation) and maximum of the peak load over the trips, by day type and direction, and by hour band of the departure at the first stop (before 7, 7-9, 9-16, 16-19, from 19 including the hours after midnight, written 24 and 25 in the data). The three "day-weighted" columns weight each trip by `Tage_DTV`, the number of days for which its version applies.
- **Trips excluded.** Two trips of line 31 (Sunday version `77-D-25`) have no boardings or alightings in any row; they are left out.
- **Scripts.** `case_study/scripts/loads/line_loads.py` (Python standard library only; run with `python -I line_loads.py REISENDE.csv TAGTYP.csv LINIE.csv HALTESTELLEN.csv`). The output of section 6 is the full printed output of that run, with the headings moved down two levels.

## 3. Results

The summary table (both directions, anchored peak, every trip counted once) is the first table of section 6, "Summary". Per line, day type, direction and hour band: "Main result" in section 6. Peak load is in persons on board (yearly mean of the planned trip).

Reading the summary (all values are in the printed output below):

- Highest loads: lines 31 and 83 (both trolleybus, system code TR in `LINIE.csv`). Weekday maximum of the peak load 111.7 (line 31) and 96.9 (line 83); weekday p95 71.5 and 70.1.
- Middle: lines 89 (weekday p95 42.1, maximum 56.3) and 70 (weekday p95 43.7, maximum 64.7).
- Low: lines 67 (maximum 42.8), 76 (maximum 39.0), 42 (maximum 19.5) and 99 (maximum 16.8; Saturday maximum 25.0).
- Hours: on lines 31, 89, 70, 67, 83 and 76 the mean peak load in both bands 7-9 and 16-19 is above the all-day weekday mean (line 31: 59.0 and 61.4 against 41.6; line 83: 53.4 and 46.3 against 36.8). Lines 99 and 42 show no such rise in both bands (line 99: 8.8 and 6.8 against 7.1; line 42: 10.1 and 9.1 against 9.8).
- Line 76 has no Sunday trips and line 42 no Saturday or Sunday trips in the file (n trips 0).

## 4. Checks

1. **Closure from zero.** The load after the last stop should be about 0. A trip "closes" if |final load| <= max(1, 5 % of its boardings). Result: 361 of 7,130 trips do not close (5.1 %): line 99, 230 of 434 trips (53.0 %); line 76, 121 of 246 (49.2 %); line 31, 10 of 2,918 (0.3 %); lines 89, 70, 67, 83 and 42, none. The largest final load is 4.40 persons (line 99).
2. **Cause (check 1b).** On lines 99 and 76 (and five trips of line 31) the occupancy on the first segment is higher than the boardings at the first stop: persons are already on board when the planned trip starts (139 trips of line 99, 60 of line 76, 5 of line 31; L0 up to 4.40). The anchored load closes for these trips. After anchoring, 153 of 7,130 trips (2.1 %) still do not close; their final load is positive, up to 4.07 persons (line 76 direction 1: 61 trips; line 99 direction 2: 87; line 31 direction 2: 5), so a few passengers stay on board at the last stop. The data do not say why (a likely reason is a vehicle that continues as the next planned trip, but this was not checked in the data).
3. **Handling.** No trip was removed for not closing. The main result uses the anchored load for all kept trips. The sensitivity table at the end of section 6 gives, per line, the weekday statistics from zero for all trips and from zero for the closing trips only. The two choices differ only on lines 99 and 76: weekday p95 12.8 (anchored) against 12.6 (from zero) and 11.0 (closing trips only, 79 of 234 trips) for line 99; 24.4, 24.4 and 27.2 (95 of 178 trips) for line 76. The maxima and the other lines are unchanged.
4. **Agreement with `Besetzung` (check 2).** The anchored load equals the column `Besetzung` on every segment of every trip of the eight lines (largest absolute difference 0.000). Since L0 is taken from the first segment only, this confirms that boardings and alightings and the occupancy of the file are consistent on all later segments.
5. **Measurements (check 3).** Median number of measurements per trip segment: 4 (line 31), 18 (89), 7 (70), 13 (67), 7 (83), 7 (99), 50 (76), 66 (42). Trips with 0 measurements in every segment, so fully estimated: 153 (line 31), 1 (70), 4 (83), 10 (99), none on the other lines.
6. **Structure.** Sequence numbers run 1..n in every trip and `Nach_Hst_Id` always equals the stop of the next row; the last row of each trip has no next stop. Night-network flag: 0 in every row.

## 5. Limits

- **Yearly means, not single days.** Each value is the mean over the measured days of one planned trip in one version of the timetable (2025). Peak loads of single days are higher than the mean of the planned trip. The percentiles describe the spread between planned trips, not between days; the spread between days is not in the data.
- **Counter share.** Only about 20 % of the vehicles have a counter. A trip with 4 measurements (line 31) is less certain than one with 50 (line 76). Trips with 0 measurements are estimates from neighbouring trips; they are kept (check 3 gives their number).
- **Fractional persons.** Means of counts are not integers; a peak load of 40.0 is a mean.
- **Version counting.** "n trips" is the number of planned-trip records over all versions of a day type, not the number of trips per day. Planned trips that appear in two versions count twice in the unweighted columns; the day-weighted columns weight by days.
- **Line 31 and 83 are trolleybuses** (system code TR) in `LINIE.csv`; their loads are for the vehicles that VBZ runs there today, which may be larger than the buses considered for the case study. The counts are persons, not vehicle sizes.
- **Hour band** is the hour of the departure at the first stop, not the hour at the stop of the peak.
- **No vehicle size** is used: `GEFAESSGROESSE.csv` was not read.
- **Year.** The file holds one year (2025). Lines whose timetable changed in 2025 have several versions (31, 83, 70, 99).

## 6. Script output

The text below is the printed output of `case_study/scripts/loads/line_loads.py`, copied unchanged except for the heading levels.

rows of the eight lines: 155047
system code (LINIE.csv VSYS; B bus, TR trolleybus): {'31': 'TR', '89': 'B', '70': 'B', '67': 'B', '83': 'TR', '99': 'B', '76': 'B', '42': 'B'}
Nachtnetz flag values: {'0': 155047}
tag types used (id, name): [('6', '14-A-25'), ('15', '14-B-25'), ('24', '14-D-25'), ('30', '14-E-25'), ('7', '15-A-25'), ('31', '15-E-25'), ('5', '55-A-25'), ('17', '55-B-25'), ('23', '55-D-25'), ('29', '55-E-25'), ('4', '66-A-25'), ('26', '66-D-25'), ('28', '66-E-25'), ('3', '77-A-25'), ('25', '77-D-25'), ('27', '77-E-25')]
tag types not mapped to a day type: none
trips (day-type version, line, planned trip, direction): 7132
structural problems (sequence, stop chain): none
trips with an empty Einsteiger or Aussteiger in some row (no data; excluded from everything below): 2
  excluded: version 77-D-25, line 31, planned trip 104309, direction 2: 15 rows, 15 empty
  excluded: version 77-D-25, line 31, planned trip 104310, direction 2: 10 rows, 10 empty
trips kept: 7130

#### Termini per line and direction (most frequent first and last stop)
line 31 direction 1: Zürich, Hermetschloo -> Zürich, Kienastenwies (1474 trips, median 35 stops per trip)
line 31 direction 2: Zürich, Kienastenwies -> Zürich, Hermetschloo (1444 trips, median 35 stops per trip)
line 89 direction 1: Zürich, Heizenholz -> Zürich, Sihlcity (267 trips, median 27 stops per trip)
line 89 direction 2: Zürich, Sihlcity -> Zürich, Heizenholz (276 trips, median 27 stops per trip)
line 70 direction 1: Zürich, Bahnhof Wollishofen -> Zürich, Mittelleimbach (708 trips, median 13 stops per trip)
line 70 direction 2: Zürich, Mittelleimbach -> Zürich, Bahnhof Wollishofen (708 trips, median 12 stops per trip)
line 67 direction 1: Zürich, Dunkelhölzli -> Zürich, Bahnhof Wiedikon (292 trips, median 15 stops per trip)
line 67 direction 2: Zürich, Bahnhof Wiedikon -> Zürich, Dunkelhölzli (293 trips, median 15 stops per trip)
line 83 direction 1: Zürich, Milchbuck -> Zürich, Bahnhof Altstetten (496 trips, median 16 stops per trip)
line 83 direction 2: Zürich, Bahnhof Altstetten -> Zürich, Milchbuck (450 trips, median 17 stops per trip)
line 99 direction 1: Zürich, Balgrist -> Zollikon, Bahnhof (217 trips, median 10 stops per trip)
line 99 direction 2: Zollikon, Bahnhof -> Zürich, Balgrist (217 trips, median 10 stops per trip)
line 76 direction 1: Zürich, Bahnhof Wiedikon -> Zürich, Binz Center (123 trips, median 7 stops per trip)
line 76 direction 2: Zürich, Binz Center -> Zürich, Bahnhof Wiedikon (123 trips, median 7 stops per trip)
line 42 direction 1: Zürich, Seebach -> Zürich, ETH Hönggerberg (21 trips, median 11 stops per trip)
line 42 direction 2: Zürich, ETH Hönggerberg -> Zürich, Seebach (21 trips, median 12 stops per trip)

#### Trips per line and day type (all versions of the timetable together)
| line | Weekday | Saturday | Sunday | day-type versions |
|---|---|---|---|---|
| 31 | 1876 | 586 | 456 | 10 |
| 89 | 253 | 154 | 136 | 3 |
| 70 | 472 | 472 | 472 | 6 |
| 67 | 269 | 158 | 158 | 3 |
| 83 | 748 | 102 | 96 | 6 |
| 99 | 234 | 104 | 96 | 7 |
| 76 | 178 | 68 | 0 | 2 |
| 42 | 42 | 0 | 0 | 1 |

#### Check 1: closure of the load from zero (load before the first stop = 0)
A trip closes if |final load| <= max(1, 5 % of its boardings). Final load = sum of boardings - sum of alightings.
| line | trips | closing | not closing | share not closing | max abs final load | median abs final load | final load > 0 | final load < 0 |
|---|---|---|---|---|---|---|---|---|
| 31 | 2918 | 2908 | 10 | 0.3 % | 3.33 | 0.00 | 5 | 5 |
| 89 | 543 | 543 | 0 | 0.0 % | 0.00 | 0.00 | 0 | 0 |
| 70 | 1416 | 1416 | 0 | 0.0 % | 0.00 | 0.00 | 0 | 0 |
| 67 | 585 | 585 | 0 | 0.0 % | 0.00 | 0.00 | 0 | 0 |
| 83 | 946 | 946 | 0 | 0.0 % | 0.00 | 0.00 | 0 | 0 |
| 99 | 434 | 204 | 230 | 53.0 % | 4.40 | 1.08 | 87 | 143 |
| 76 | 246 | 125 | 121 | 49.2 % | 4.07 | 1.00 | 61 | 60 |
| 42 | 42 | 42 | 0 | 0.0 % | 0.00 | 0.00 | 0 | 0 |
all lines: 361 of 7130 trips do not close from zero (5.1 %)
Non-closing trips by (line, direction): [(('31', '2'), 10), (('76', '1'), 61), (('76', '2'), 60), (('99', '1'), 143), (('99', '2'), 87)]
Non-closing trips by day type: {'Saturday': 78, 'Weekday': 246, 'Sunday': 37}
Largest 12 non-closing trips (version, line, planned trip, direction, departure hour, stops, boardings, final load, L0 from Besetzung, peak from zero, peak anchored):
  55-D-25 line 99 trip 107323 dir 1 h06 stops 10 boards 5.0 final -4.40 L0 4.40 peak0 3.2 peakA 7.6
  15-A-25 line 99 trip 67506 dir 1 h12 stops 10 boards 11.8 final -4.14 L0 4.14 peak0 5.1 peakA 9.2
  15-A-25 line 76 trip 53781 dir 1 h16 stops 7 boards 13.7 final 4.07 L0 0.00 peak0 7.0 peakA 7.0
  15-A-25 line 76 trip 53782 dir 2 h16 stops 7 boards 20.9 final -4.06 L0 4.06 peak0 13.3 peakA 17.3
  15-A-25 line 99 trip 62962 dir 1 h07 stops 10 boards 14.0 final -4.03 L0 4.03 peak0 8.8 peakA 12.8
  15-A-25 line 99 trip 67518 dir 1 h14 stops 10 boards 7.4 final -3.82 L0 3.82 peak0 2.6 peakA 6.4
  15-A-25 line 99 trip 67476 dir 1 h07 stops 10 boards 11.9 final -3.77 L0 3.77 peak0 6.4 peakA 10.2
  14-D-25 line 99 trip 102024 dir 1 h06 stops 10 boards 13.7 final -3.75 L0 3.75 peak0 11.8 peakA 15.5
  15-A-25 line 76 trip 80445 dir 1 h16 stops 7 boards 11.0 final 3.68 L0 0.00 peak0 5.5 peakA 5.5
  15-A-25 line 99 trip 67470 dir 1 h06 stops 10 boards 3.0 final -3.57 L0 3.57 peak0 2.1 peakA 5.7
  15-A-25 line 76 trip 80446 dir 2 h17 stops 7 boards 23.3 final -3.55 L0 3.55 peak0 16.1 peakA 19.6
  15-A-25 line 99 trip 53568 dir 1 h06 stops 10 boards 13.3 final -3.54 L0 3.54 peak0 10.7 peakA 14.2

#### Check 1b: passengers already on board at the first stop (L0), and closure after anchoring
L0 = Besetzung(first segment) - boardings(first stop) + alightings(first stop).
| line | trips | trips with |L0| above tolerance | mean L0 of those | max L0 | min L0 | not closing from zero | not closing after anchoring | of those, L0 in tolerance (the load stays on board at the end) |
|---|---|---|---|---|---|---|---|---|
| 31 | 2918 | 5 | 2.43 | 3.33 | 0.00 | 10 | 5 | 5 |
| 89 | 543 | 0 | - | 0.00 | 0.00 | 0 | 0 | 0 |
| 70 | 1416 | 0 | - | 0.00 | 0.00 | 0 | 0 | 0 |
| 67 | 585 | 0 | - | 0.00 | 0.00 | 0 | 0 | 0 |
| 83 | 946 | 0 | - | 0.00 | 0.00 | 0 | 0 | 0 |
| 99 | 434 | 139 | 2.03 | 4.40 | 0.00 | 230 | 87 | 87 |
| 76 | 246 | 60 | 1.85 | 4.06 | 0.00 | 121 | 61 | 61 |
| 42 | 42 | 0 | - | 0.00 | 0.00 | 0 | 0 | 0 |
all lines: 153 of 7130 trips do not close after anchoring (2.1 %); largest |final|: 4.07
Non-closing after anchoring, by (line, direction): [(('31', '2'), 5), (('76', '1'), 61), (('99', '2'), 87)]
Non-closing after anchoring, by departure hour: [(6, 2), (7, 9), (8, 9), (9, 8), (10, 6), (11, 12), (12, 8), (13, 6), (14, 14), (15, 13), (16, 23), (17, 14), (18, 12), (19, 9), (20, 2), (22, 1), (24, 5)]
Largest 8 non-closing after anchoring (version, line, planned trip, direction, hour, boardings, L0, final from zero, final anchored):
  15-A-25 line 76 trip 53781 dir 1 h16 boards 13.7 L0 0.00 final0 4.07 finalA 4.07
  15-A-25 line 76 trip 80445 dir 1 h16 boards 11.0 L0 0.00 final0 3.68 finalA 3.68
  15-A-25 line 76 trip 84702 dir 1 h12 boards 12.3 L0 0.00 final0 3.33 finalA 3.33
  55-D-25 line 31 trip 107004 dir 2 h24 boards 12.0 L0 0.00 final0 3.33 finalA 3.33
  15-A-25 line 76 trip 67675 dir 1 h17 boards 12.7 L0 0.00 final0 3.20 finalA 3.20
  15-A-25 line 76 trip 48587 dir 1 h16 boards 10.3 L0 0.00 final0 3.04 finalA 3.04
  66-D-25 line 99 trip 105143 dir 2 h19 boards 11.0 L0 0.00 final0 3.00 finalA 3.00
  66-D-25 line 31 trip 102673 dir 2 h24 boards 26.7 L0 0.00 final0 3.00 finalA 3.00

#### Check 2: anchored load against the column Besetzung on every segment
| line | trips | max abs difference over all trips and segments | trips with a max difference above 0.01 | median peak anchored | median peak Besetzung | max over trips of |peak anchored - peak Besetzung| |
|---|---|---|---|---|---|---|
| 31 | 2918 | 0.000 | 0 | 40.0 | 40.0 | 0.000 |
| 89 | 543 | 0.000 | 0 | 20.0 | 20.0 | 0.000 |
| 70 | 1416 | 0.000 | 0 | 14.2 | 14.2 | 0.000 |
| 67 | 585 | 0.000 | 0 | 15.3 | 15.3 | 0.000 |
| 83 | 946 | 0.000 | 0 | 30.8 | 30.8 | 0.000 |
| 99 | 434 | 0.000 | 0 | 5.2 | 5.2 | 0.000 |
| 76 | 246 | 0.000 | 0 | 6.4 | 6.4 | 0.000 |
| 42 | 42 | 0.000 | 0 | 9.8 | 9.8 | 0.000 |

#### Check 3: measurements behind each trip (Anzahl_Messungen; 0 means the values are estimated)
| line | trips | median over trips of the median Anzahl_Messungen | trips with 0 in some segment | trips with 0 in every segment |
|---|---|---|---|---|
| 31 | 2918 | 4 | 153 | 153 |
| 89 | 543 | 18 | 0 | 0 |
| 70 | 1416 | 7 | 1 | 1 |
| 67 | 585 | 13 | 0 | 0 |
| 83 | 946 | 7 | 4 | 4 |
| 99 | 434 | 7 | 10 | 10 |
| 76 | 246 | 50 | 0 | 0 |
| 42 | 42 | 66 | 0 | 0 |

### Summary: peak load per trip (persons on board), both directions, anchored reconstruction, all kept trips
| line | selection | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| 31 | Weekday, all hours | 1876 | 41.6 | 65.3 | 71.5 | 111.7 | 40.4 | 64.7 | 71.3 |
| 31 | Weekday, 7-9 | 192 | 59.0 | 85.0 | 92.8 | 111.7 | 60.2 | 85.0 | 92.8 |
| 31 | Weekday, 16-19 | 282 | 61.4 | 73.0 | 79.6 | 97.0 | 61.2 | 72.9 | 76.7 |
| 31 | Saturday, all hours | 586 | 40.4 | 60.3 | 67.2 | 101.0 | 40.3 | 60.0 | 66.5 |
| 31 | Sunday, all hours | 456 | 32.8 | 52.0 | 56.8 | 100.0 | 32.6 | 52.0 | 57.0 |
| 89 | Weekday, all hours | 253 | 23.7 | 38.0 | 42.1 | 56.3 | 23.7 | 38.0 | 42.1 |
| 89 | Weekday, 7-9 | 32 | 34.9 | 47.7 | 51.3 | 56.3 | 34.9 | 47.7 | 51.3 |
| 89 | Weekday, 16-19 | 47 | 33.9 | 41.2 | 43.4 | 50.9 | 33.9 | 41.2 | 43.4 |
| 89 | Saturday, all hours | 154 | 25.9 | 44.4 | 48.1 | 62.8 | 25.9 | 44.4 | 48.1 |
| 89 | Sunday, all hours | 136 | 14.0 | 22.4 | 24.6 | 35.0 | 14.0 | 22.4 | 24.6 |
| 70 | Weekday, all hours | 472 | 18.7 | 35.7 | 43.7 | 64.7 | 18.7 | 35.7 | 43.7 |
| 70 | Weekday, 7-9 | 46 | 26.5 | 44.5 | 51.4 | 64.7 | 26.5 | 44.5 | 51.4 |
| 70 | Weekday, 16-19 | 72 | 30.3 | 47.7 | 50.1 | 51.8 | 30.2 | 47.7 | 50.1 |
| 70 | Saturday, all hours | 472 | 16.8 | 29.8 | 34.7 | 55.0 | 16.7 | 29.7 | 34.6 |
| 70 | Sunday, all hours | 472 | 10.5 | 19.8 | 24.5 | 33.2 | 10.5 | 20.0 | 24.5 |
| 67 | Weekday, all hours | 269 | 15.6 | 25.4 | 28.6 | 42.8 | 15.6 | 25.4 | 28.6 |
| 67 | Weekday, 7-9 | 43 | 16.8 | 26.7 | 30.2 | 42.8 | 16.8 | 26.7 | 30.2 |
| 67 | Weekday, 16-19 | 46 | 21.6 | 31.7 | 35.7 | 37.8 | 21.6 | 31.7 | 35.7 |
| 67 | Saturday, all hours | 158 | 17.2 | 29.3 | 31.1 | 32.7 | 17.2 | 29.3 | 31.1 |
| 67 | Sunday, all hours | 158 | 12.3 | 21.4 | 24.3 | 28.8 | 12.3 | 21.4 | 24.3 |
| 83 | Weekday, all hours | 748 | 36.8 | 61.7 | 70.1 | 96.9 | 38.5 | 63.9 | 75.0 |
| 83 | Weekday, 7-9 | 124 | 53.4 | 80.3 | 83.8 | 96.9 | 58.2 | 83.7 | 87.5 |
| 83 | Weekday, 16-19 | 198 | 46.3 | 66.2 | 73.8 | 82.0 | 48.8 | 69.4 | 75.5 |
| 83 | Saturday, all hours | 102 | 25.5 | 35.5 | 37.1 | 51.2 | 25.5 | 35.5 | 37.1 |
| 83 | Sunday, all hours | 96 | 23.4 | 33.5 | 37.3 | 42.9 | 23.4 | 33.5 | 37.3 |
| 99 | Weekday, all hours | 234 | 7.1 | 10.8 | 12.8 | 16.8 | 7.3 | 10.8 | 13.4 |
| 99 | Weekday, 7-9 | 39 | 8.8 | 12.3 | 12.8 | 13.4 | 9.2 | 12.3 | 12.8 |
| 99 | Weekday, 16-19 | 69 | 6.8 | 10.2 | 13.5 | 16.8 | 7.1 | 10.2 | 13.8 |
| 99 | Saturday, all hours | 104 | 4.6 | 7.5 | 10.0 | 25.0 | 4.4 | 7.0 | 9.0 |
| 99 | Sunday, all hours | 96 | 3.5 | 5.5 | 6.7 | 13.0 | 3.4 | 5.0 | 6.0 |
| 76 | Weekday, all hours | 178 | 9.0 | 17.7 | 24.4 | 39.0 | 9.0 | 17.7 | 24.4 |
| 76 | Weekday, 7-9 | 30 | 14.3 | 28.0 | 34.1 | 39.0 | 14.3 | 28.0 | 34.1 |
| 76 | Weekday, 16-19 | 47 | 10.4 | 17.8 | 19.4 | 23.5 | 10.4 | 17.8 | 19.4 |
| 76 | Saturday, all hours | 68 | 5.5 | 9.9 | 10.6 | 13.2 | 5.5 | 9.9 | 10.6 |
| 76 | Sunday, all hours | 0 | - | - | - | - | - | - | - |
| 42 | Weekday, all hours | 42 | 9.8 | 15.0 | 16.3 | 19.5 | 9.8 | 15.0 | 16.3 |
| 42 | Weekday, 7-9 | 15 | 10.1 | 15.2 | 17.7 | 17.7 | 10.1 | 15.2 | 17.7 |
| 42 | Weekday, 16-19 | 21 | 9.1 | 11.0 | 11.4 | 12.6 | 9.1 | 11.0 | 11.4 |
| 42 | Saturday, all hours | 0 | - | - | - | - | - | - | - |
| 42 | Sunday, all hours | 0 | - | - | - | - | - | - | - |

### Main result: peak load per trip, anchored reconstruction, all kept trips
Peak load = maximum over the stops of the load after the stop (persons on board). Unweighted columns: every trip of every timetable version counts once. Day-weighted columns: weight = days for which the version applies (Tage_DTV).

##### Line 31: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 947 | 39.8 | 61.8 | 67.4 | 95.0 | 39.0 | 61.0 | 66.9 |
| Weekday | 2 | 929 | 43.5 | 69.6 | 78.3 | 111.7 | 41.9 | 69.6 | 76.8 |
| Weekday | both | 1876 | 41.6 | 65.3 | 71.5 | 111.7 | 40.4 | 64.7 | 71.3 |
| Saturday | 1 | 295 | 37.5 | 54.0 | 58.0 | 101.0 | 37.2 | 53.8 | 58.0 |
| Saturday | 2 | 291 | 43.5 | 65.7 | 72.0 | 97.0 | 43.5 | 65.6 | 72.0 |
| Saturday | both | 586 | 40.4 | 60.3 | 67.2 | 101.0 | 40.3 | 60.0 | 66.5 |
| Sunday | 1 | 232 | 32.3 | 50.5 | 56.2 | 100.0 | 32.0 | 50.5 | 56.2 |
| Sunday | 2 | 224 | 33.2 | 53.0 | 58.7 | 98.0 | 33.2 | 53.2 | 59.0 |
| Sunday | both | 456 | 32.8 | 52.0 | 56.8 | 100.0 | 32.6 | 52.0 | 57.0 |

##### Line 31: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 242 | 20.9 | 37.0 | 43.0 | 60.5 | 21.4 | 38.6 | 44.1 |
| Weekday | 7-9 | 192 | 59.0 | 85.0 | 92.8 | 111.7 | 60.2 | 85.0 | 92.8 |
| Weekday | 9-16 | 680 | 42.2 | 55.3 | 61.0 | 91.0 | 40.6 | 52.0 | 57.2 |
| Weekday | 16-19 | 282 | 61.4 | 73.0 | 79.6 | 97.0 | 61.2 | 72.9 | 76.7 |
| Weekday | from 19 (incl. after midnight) | 480 | 32.8 | 52.0 | 59.0 | 91.0 | 29.4 | 46.6 | 51.3 |
| Saturday | before 7 | 50 | 15.1 | 22.1 | 25.0 | 26.5 | 14.9 | 22.0 | 24.0 |
| Saturday | 7-9 | 52 | 27.0 | 39.8 | 47.3 | 63.0 | 26.9 | 39.8 | 47.3 |
| Saturday | 9-16 | 223 | 43.9 | 59.0 | 61.0 | 101.0 | 44.0 | 59.0 | 60.8 |
| Saturday | 16-19 | 97 | 53.5 | 72.0 | 80.5 | 93.0 | 53.6 | 72.0 | 79.3 |
| Saturday | from 19 (incl. after midnight) | 164 | 40.0 | 59.5 | 67.2 | 97.0 | 39.5 | 58.2 | 65.7 |
| Sunday | before 7 | 49 | 14.5 | 22.5 | 27.2 | 30.8 | 14.1 | 21.5 | 27.2 |
| Sunday | 7-9 | 32 | 26.9 | 37.0 | 41.5 | 42.8 | 26.5 | 38.8 | 41.5 |
| Sunday | 9-16 | 169 | 37.7 | 49.5 | 54.0 | 82.0 | 38.0 | 49.3 | 52.5 |
| Sunday | 16-19 | 72 | 51.6 | 62.2 | 70.0 | 100.0 | 52.0 | 62.2 | 67.7 |
| Sunday | from 19 (incl. after midnight) | 134 | 24.5 | 40.7 | 44.3 | 55.2 | 23.6 | 39.4 | 44.0 |

##### Line 89: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 125 | 24.4 | 38.7 | 43.4 | 56.3 | 24.4 | 38.7 | 43.4 |
| Weekday | 2 | 128 | 22.9 | 37.1 | 41.2 | 50.9 | 22.9 | 37.1 | 41.2 |
| Weekday | both | 253 | 23.7 | 38.0 | 42.1 | 56.3 | 23.7 | 38.0 | 42.1 |
| Saturday | 1 | 76 | 26.1 | 42.5 | 44.4 | 47.2 | 26.1 | 42.5 | 44.4 |
| Saturday | 2 | 78 | 25.6 | 48.1 | 52.6 | 62.8 | 25.6 | 48.1 | 52.6 |
| Saturday | both | 154 | 25.9 | 44.4 | 48.1 | 62.8 | 25.9 | 44.4 | 48.1 |
| Sunday | 1 | 66 | 15.2 | 22.8 | 24.7 | 35.0 | 15.2 | 22.8 | 24.7 |
| Sunday | 2 | 70 | 12.9 | 20.4 | 24.0 | 26.1 | 12.9 | 20.4 | 24.0 |
| Sunday | both | 136 | 14.0 | 22.4 | 24.6 | 35.0 | 14.0 | 22.4 | 24.6 |

##### Line 89: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 19 | 19.9 | 32.5 | 38.2 | 38.2 | 19.9 | 32.5 | 38.2 |
| Weekday | 7-9 | 32 | 34.9 | 47.7 | 51.3 | 56.3 | 34.9 | 47.7 | 51.3 |
| Weekday | 9-16 | 112 | 19.5 | 25.8 | 29.5 | 45.3 | 19.5 | 25.8 | 29.5 |
| Weekday | 16-19 | 47 | 33.9 | 41.2 | 43.4 | 50.9 | 33.9 | 41.2 | 43.4 |
| Weekday | from 19 (incl. after midnight) | 43 | 16.5 | 31.0 | 32.1 | 38.6 | 16.5 | 31.0 | 32.1 |
| Saturday | before 7 | 15 | 5.6 | 7.8 | 9.2 | 9.2 | 5.6 | 7.8 | 9.2 |
| Saturday | 7-9 | 16 | 13.5 | 19.6 | 20.8 | 20.8 | 13.5 | 19.6 | 20.8 |
| Saturday | 9-16 | 56 | 33.5 | 44.3 | 47.2 | 50.5 | 33.5 | 44.3 | 47.2 |
| Saturday | 16-19 | 24 | 42.9 | 52.8 | 55.8 | 62.8 | 42.9 | 52.8 | 55.8 |
| Saturday | from 19 (incl. after midnight) | 43 | 18.1 | 32.1 | 36.5 | 41.8 | 18.1 | 32.1 | 36.5 |
| Sunday | before 7 | 0 | - | - | - | - | - | - | - |
| Sunday | 7-9 | 13 | 6.7 | 10.4 | 11.1 | 11.1 | 6.7 | 10.4 | 11.1 |
| Sunday | 9-16 | 56 | 17.3 | 24.5 | 26.0 | 35.0 | 17.3 | 24.5 | 26.0 |
| Sunday | 16-19 | 24 | 19.4 | 24.0 | 24.6 | 26.1 | 19.4 | 24.0 | 24.6 |
| Sunday | from 19 (incl. after midnight) | 43 | 8.9 | 14.1 | 14.4 | 15.0 | 8.9 | 14.1 | 14.4 |

##### Line 70: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 236 | 21.2 | 41.8 | 44.7 | 58.9 | 21.2 | 41.8 | 44.7 |
| Weekday | 2 | 236 | 16.2 | 31.0 | 35.4 | 64.7 | 16.1 | 31.0 | 34.9 |
| Weekday | both | 472 | 18.7 | 35.7 | 43.7 | 64.7 | 18.7 | 35.7 | 43.7 |
| Saturday | 1 | 236 | 18.8 | 32.5 | 37.0 | 55.0 | 18.7 | 31.6 | 37.0 |
| Saturday | 2 | 236 | 14.7 | 25.5 | 29.4 | 38.5 | 14.6 | 25.5 | 29.0 |
| Saturday | both | 472 | 16.8 | 29.8 | 34.7 | 55.0 | 16.7 | 29.7 | 34.6 |
| Sunday | 1 | 236 | 12.0 | 24.5 | 28.7 | 33.2 | 12.0 | 24.5 | 28.7 |
| Sunday | 2 | 236 | 8.9 | 16.0 | 17.8 | 27.0 | 8.9 | 16.2 | 17.8 |
| Sunday | both | 472 | 10.5 | 19.8 | 24.5 | 33.2 | 10.5 | 20.0 | 24.5 |

##### Line 70: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 46 | 10.3 | 24.2 | 32.1 | 39.6 | 10.3 | 24.2 | 32.1 |
| Weekday | 7-9 | 46 | 26.5 | 44.5 | 51.4 | 64.7 | 26.5 | 44.5 | 51.4 |
| Weekday | 9-16 | 168 | 19.9 | 29.7 | 34.8 | 42.2 | 19.9 | 29.7 | 34.8 |
| Weekday | 16-19 | 72 | 30.3 | 47.7 | 50.1 | 51.8 | 30.2 | 47.7 | 50.1 |
| Weekday | from 19 (incl. after midnight) | 140 | 11.4 | 26.7 | 31.2 | 36.2 | 11.3 | 27.0 | 31.2 |
| Saturday | before 7 | 44 | 3.4 | 6.0 | 7.5 | 9.0 | 3.4 | 6.0 | 7.5 |
| Saturday | 7-9 | 48 | 7.7 | 15.8 | 17.0 | 19.0 | 7.7 | 15.8 | 17.0 |
| Saturday | 9-16 | 168 | 22.0 | 30.0 | 32.5 | 39.0 | 21.8 | 30.0 | 32.0 |
| Saturday | 16-19 | 72 | 25.4 | 37.7 | 41.5 | 55.0 | 25.2 | 37.7 | 41.5 |
| Saturday | from 19 (incl. after midnight) | 140 | 13.4 | 24.1 | 28.0 | 38.0 | 13.3 | 24.1 | 28.0 |
| Sunday | before 7 | 44 | 2.8 | 4.8 | 5.4 | 6.2 | 2.8 | 4.8 | 5.4 |
| Sunday | 7-9 | 48 | 4.0 | 7.4 | 9.6 | 11.6 | 4.1 | 7.4 | 9.6 |
| Sunday | 9-16 | 168 | 13.4 | 19.5 | 20.8 | 24.5 | 13.4 | 19.1 | 20.8 |
| Sunday | 16-19 | 72 | 17.6 | 30.6 | 31.4 | 33.2 | 17.9 | 30.6 | 31.2 |
| Sunday | from 19 (incl. after midnight) | 140 | 7.8 | 17.6 | 22.7 | 26.6 | 7.8 | 18.0 | 22.7 |

##### Line 67: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 134 | 16.3 | 24.5 | 26.5 | 42.8 | 16.3 | 24.5 | 26.5 |
| Weekday | 2 | 135 | 15.0 | 25.6 | 29.7 | 37.8 | 15.0 | 25.6 | 29.7 |
| Weekday | both | 269 | 15.6 | 25.4 | 28.6 | 42.8 | 15.6 | 25.4 | 28.6 |
| Saturday | 1 | 79 | 18.1 | 29.9 | 31.5 | 32.7 | 18.1 | 29.9 | 31.5 |
| Saturday | 2 | 79 | 16.3 | 27.8 | 29.8 | 31.2 | 16.3 | 27.8 | 29.8 |
| Saturday | both | 158 | 17.2 | 29.3 | 31.1 | 32.7 | 17.2 | 29.3 | 31.1 |
| Sunday | 1 | 79 | 12.4 | 20.8 | 24.6 | 28.8 | 12.4 | 20.8 | 24.6 |
| Sunday | 2 | 79 | 12.3 | 22.8 | 24.3 | 25.8 | 12.3 | 22.8 | 24.3 |
| Sunday | both | 158 | 12.3 | 21.4 | 24.3 | 28.8 | 12.3 | 21.4 | 24.3 |

##### Line 67: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 20 | 12.6 | 24.5 | 25.4 | 31.7 | 12.6 | 24.5 | 25.4 |
| Weekday | 7-9 | 43 | 16.8 | 26.7 | 30.2 | 42.8 | 16.8 | 26.7 | 30.2 |
| Weekday | 9-16 | 112 | 15.0 | 20.6 | 22.6 | 25.9 | 15.0 | 20.6 | 22.6 |
| Weekday | 16-19 | 46 | 21.6 | 31.7 | 35.7 | 37.8 | 21.6 | 31.7 | 35.7 |
| Weekday | from 19 (incl. after midnight) | 48 | 11.6 | 21.4 | 22.3 | 24.8 | 11.6 | 21.4 | 22.3 |
| Saturday | before 7 | 14 | 5.4 | 9.3 | 11.0 | 11.0 | 5.4 | 9.3 | 11.0 |
| Saturday | 7-9 | 17 | 10.5 | 22.2 | 22.5 | 22.5 | 10.5 | 22.2 | 22.5 |
| Saturday | 9-16 | 56 | 22.9 | 31.2 | 31.5 | 32.7 | 22.9 | 31.2 | 31.5 |
| Saturday | 16-19 | 24 | 24.8 | 29.9 | 30.8 | 31.2 | 24.8 | 29.9 | 30.8 |
| Saturday | from 19 (incl. after midnight) | 47 | 12.6 | 18.9 | 18.9 | 19.3 | 12.6 | 18.9 | 18.9 |
| Sunday | before 7 | 14 | 4.1 | 7.0 | 7.2 | 7.2 | 4.1 | 7.0 | 7.2 |
| Sunday | 7-9 | 16 | 7.2 | 16.5 | 21.4 | 21.4 | 7.2 | 16.5 | 21.4 |
| Sunday | 9-16 | 57 | 16.0 | 20.8 | 22.8 | 28.8 | 16.0 | 20.8 | 22.8 |
| Sunday | 16-19 | 24 | 19.4 | 25.3 | 25.3 | 25.8 | 19.4 | 25.3 | 25.3 |
| Sunday | from 19 (incl. after midnight) | 47 | 8.5 | 17.4 | 19.0 | 21.5 | 8.5 | 17.4 | 19.0 |

##### Line 83: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 394 | 35.1 | 61.2 | 74.0 | 96.9 | 36.8 | 63.9 | 80.4 |
| Weekday | 2 | 354 | 38.7 | 63.3 | 69.2 | 82.0 | 40.3 | 64.0 | 72.0 |
| Weekday | both | 748 | 36.8 | 61.7 | 70.1 | 96.9 | 38.5 | 63.9 | 75.0 |
| Saturday | 1 | 52 | 25.3 | 35.2 | 40.1 | 51.2 | 25.3 | 35.2 | 40.1 |
| Saturday | 2 | 50 | 25.7 | 36.2 | 36.4 | 44.9 | 25.7 | 36.2 | 36.4 |
| Saturday | both | 102 | 25.5 | 35.5 | 37.1 | 51.2 | 25.5 | 35.5 | 37.1 |
| Sunday | 1 | 50 | 23.7 | 36.1 | 38.1 | 42.9 | 23.7 | 36.1 | 38.1 |
| Sunday | 2 | 46 | 23.1 | 28.8 | 30.2 | 42.6 | 23.1 | 28.8 | 30.2 |
| Sunday | both | 96 | 23.4 | 33.5 | 37.3 | 42.9 | 23.4 | 33.5 | 37.3 |

##### Line 83: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 96 | 22.3 | 47.6 | 53.5 | 62.3 | 23.9 | 53.1 | 54.0 |
| Weekday | 7-9 | 124 | 53.4 | 80.3 | 83.8 | 96.9 | 58.2 | 83.7 | 87.5 |
| Weekday | 9-16 | 264 | 30.2 | 40.3 | 45.7 | 73.2 | 30.3 | 39.2 | 45.6 |
| Weekday | 16-19 | 198 | 46.3 | 66.2 | 73.8 | 82.0 | 48.8 | 69.4 | 75.5 |
| Weekday | from 19 (incl. after midnight) | 66 | 24.7 | 30.9 | 32.7 | 53.0 | 24.4 | 29.3 | 31.0 |
| Saturday | before 7 | 0 | - | - | - | - | - | - | - |
| Saturday | 7-9 | 14 | 14.5 | 21.1 | 28.7 | 28.7 | 14.5 | 21.1 | 28.7 |
| Saturday | 9-16 | 56 | 24.7 | 32.2 | 33.2 | 36.4 | 24.7 | 32.2 | 33.2 |
| Saturday | 16-19 | 24 | 33.6 | 41.9 | 44.9 | 51.2 | 33.6 | 41.9 | 44.9 |
| Saturday | from 19 (incl. after midnight) | 8 | 25.9 | 32.3 | 32.3 | 32.3 | 25.9 | 32.3 | 32.3 |
| Sunday | before 7 | 0 | - | - | - | - | - | - | - |
| Sunday | 7-9 | 5 | 7.4 | 17.0 | 17.0 | 17.0 | 7.4 | 17.0 | 17.0 |
| Sunday | 9-16 | 57 | 23.1 | 31.5 | 35.5 | 38.9 | 23.1 | 31.5 | 35.5 |
| Sunday | 16-19 | 24 | 29.2 | 37.3 | 42.6 | 42.9 | 29.2 | 37.3 | 42.6 |
| Sunday | from 19 (incl. after midnight) | 10 | 19.7 | 21.7 | 24.0 | 24.0 | 19.7 | 21.7 | 24.0 |

##### Line 99: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 117 | 6.6 | 10.0 | 12.2 | 15.7 | 6.8 | 10.0 | 12.2 |
| Weekday | 2 | 117 | 7.6 | 12.0 | 13.8 | 16.8 | 7.7 | 12.0 | 13.8 |
| Weekday | both | 234 | 7.1 | 10.8 | 12.8 | 16.8 | 7.3 | 10.8 | 13.4 |
| Saturday | 1 | 52 | 3.8 | 5.5 | 7.5 | 10.0 | 3.6 | 5.5 | 7.0 |
| Saturday | 2 | 52 | 5.5 | 9.0 | 12.7 | 25.0 | 5.1 | 8.9 | 10.5 |
| Saturday | both | 104 | 4.6 | 7.5 | 10.0 | 25.0 | 4.4 | 7.0 | 9.0 |
| Sunday | 1 | 48 | 3.4 | 5.5 | 6.0 | 6.7 | 3.3 | 5.0 | 5.7 |
| Sunday | 2 | 48 | 3.6 | 5.8 | 6.7 | 13.0 | 3.4 | 5.0 | 6.7 |
| Sunday | both | 96 | 3.5 | 5.5 | 6.7 | 13.0 | 3.4 | 5.0 | 6.0 |

##### Line 99: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 27 | 7.5 | 14.2 | 15.5 | 15.7 | 7.6 | 14.2 | 14.2 |
| Weekday | 7-9 | 39 | 8.8 | 12.3 | 12.8 | 13.4 | 9.2 | 12.3 | 12.8 |
| Weekday | 9-16 | 87 | 7.0 | 9.3 | 10.4 | 16.6 | 7.0 | 9.3 | 10.4 |
| Weekday | 16-19 | 69 | 6.8 | 10.2 | 13.5 | 16.8 | 7.1 | 10.2 | 13.8 |
| Weekday | from 19 (incl. after midnight) | 12 | 3.5 | 4.4 | 4.9 | 4.9 | 3.4 | 4.0 | 4.4 |
| Saturday | before 7 | 0 | - | - | - | - | - | - | - |
| Saturday | 7-9 | 16 | 2.2 | 3.4 | 5.0 | 5.0 | 2.1 | 3.3 | 3.4 |
| Saturday | 9-16 | 56 | 4.5 | 6.6 | 7.0 | 13.0 | 4.4 | 6.5 | 7.0 |
| Saturday | 16-19 | 24 | 6.6 | 10.5 | 12.7 | 25.0 | 5.9 | 10.5 | 12.7 |
| Saturday | from 19 (incl. after midnight) | 8 | 4.8 | 9.0 | 9.0 | 9.0 | 4.2 | 7.0 | 9.0 |
| Sunday | before 7 | 0 | - | - | - | - | - | - | - |
| Sunday | 7-9 | 8 | 1.9 | 3.8 | 3.8 | 3.8 | 2.0 | 3.8 | 3.8 |
| Sunday | 9-16 | 56 | 3.5 | 5.5 | 6.0 | 7.0 | 3.4 | 5.0 | 6.0 |
| Sunday | 16-19 | 24 | 4.5 | 6.7 | 6.7 | 13.0 | 4.2 | 5.7 | 6.7 |
| Sunday | from 19 (incl. after midnight) | 8 | 2.5 | 4.3 | 4.3 | 4.3 | 2.4 | 2.8 | 4.3 |

##### Line 76: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 89 | 9.8 | 24.4 | 27.2 | 39.0 | 9.8 | 24.4 | 27.2 |
| Weekday | 2 | 89 | 8.3 | 17.4 | 17.8 | 23.5 | 8.3 | 17.4 | 17.8 |
| Weekday | both | 178 | 9.0 | 17.7 | 24.4 | 39.0 | 9.0 | 17.7 | 24.4 |
| Saturday | 1 | 34 | 5.4 | 8.3 | 9.3 | 10.6 | 5.4 | 8.3 | 9.3 |
| Saturday | 2 | 34 | 5.7 | 10.4 | 12.9 | 13.2 | 5.7 | 10.4 | 12.9 |
| Saturday | both | 68 | 5.5 | 9.9 | 10.6 | 13.2 | 5.5 | 9.9 | 10.6 |
| Sunday | 1 | 0 | - | - | - | - | - | - | - |
| Sunday | 2 | 0 | - | - | - | - | - | - | - |
| Sunday | both | 0 | - | - | - | - | - | - | - |

##### Line 76: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 15 | 6.2 | 15.0 | 16.2 | 16.2 | 6.2 | 15.0 | 16.2 |
| Weekday | 7-9 | 30 | 14.3 | 28.0 | 34.1 | 39.0 | 14.3 | 28.0 | 34.1 |
| Weekday | 9-16 | 57 | 7.9 | 11.8 | 14.1 | 15.5 | 7.9 | 11.8 | 14.1 |
| Weekday | 16-19 | 47 | 10.4 | 17.8 | 19.4 | 23.5 | 10.4 | 17.8 | 19.4 |
| Weekday | from 19 (incl. after midnight) | 29 | 5.0 | 7.6 | 7.9 | 10.6 | 5.0 | 7.6 | 7.9 |
| Saturday | before 7 | 4 | 1.7 | 2.3 | 2.3 | 2.3 | 1.7 | 2.3 | 2.3 |
| Saturday | 7-9 | 8 | 2.5 | 4.7 | 4.7 | 4.7 | 2.5 | 4.7 | 4.7 |
| Saturday | 9-16 | 28 | 7.2 | 10.0 | 12.6 | 13.2 | 7.2 | 10.0 | 12.6 |
| Saturday | 16-19 | 12 | 8.0 | 10.6 | 12.9 | 12.9 | 8.0 | 10.6 | 12.9 |
| Saturday | from 19 (incl. after midnight) | 16 | 3.3 | 5.0 | 6.2 | 6.2 | 3.3 | 5.0 | 6.2 |
| Sunday | before 7 | 0 | - | - | - | - | - | - | - |
| Sunday | 7-9 | 0 | - | - | - | - | - | - | - |
| Sunday | 9-16 | 0 | - | - | - | - | - | - | - |
| Sunday | 16-19 | 0 | - | - | - | - | - | - | - |
| Sunday | from 19 (incl. after midnight) | 0 | - | - | - | - | - | - | - |

##### Line 42: by day type and direction
| day type | direction | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | 1 | 21 | 11.6 | 16.3 | 17.7 | 19.5 | 11.6 | 16.3 | 17.7 |
| Weekday | 2 | 21 | 8.0 | 11.0 | 11.4 | 12.6 | 8.0 | 11.0 | 11.4 |
| Weekday | both | 42 | 9.8 | 15.0 | 16.3 | 19.5 | 9.8 | 15.0 | 16.3 |
| Saturday | 1 | 0 | - | - | - | - | - | - | - |
| Saturday | 2 | 0 | - | - | - | - | - | - | - |
| Saturday | both | 0 | - | - | - | - | - | - | - |
| Sunday | 1 | 0 | - | - | - | - | - | - | - |
| Sunday | 2 | 0 | - | - | - | - | - | - | - |
| Sunday | both | 0 | - | - | - | - | - | - | - |

##### Line 42: by departure hour band (hour of the first stop), both directions
| day type | hour band | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| Weekday | before 7 | 0 | - | - | - | - | - | - | - |
| Weekday | 7-9 | 15 | 10.1 | 15.2 | 17.7 | 17.7 | 10.1 | 15.2 | 17.7 |
| Weekday | 9-16 | 5 | 11.9 | 19.5 | 19.5 | 19.5 | 11.9 | 19.5 | 19.5 |
| Weekday | 16-19 | 21 | 9.1 | 11.0 | 11.4 | 12.6 | 9.1 | 11.0 | 11.4 |
| Weekday | from 19 (incl. after midnight) | 1 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 |
| Saturday | before 7 | 0 | - | - | - | - | - | - | - |
| Saturday | 7-9 | 0 | - | - | - | - | - | - | - |
| Saturday | 9-16 | 0 | - | - | - | - | - | - | - |
| Saturday | 16-19 | 0 | - | - | - | - | - | - | - |
| Saturday | from 19 (incl. after midnight) | 0 | - | - | - | - | - | - | - |
| Sunday | before 7 | 0 | - | - | - | - | - | - | - |
| Sunday | 7-9 | 0 | - | - | - | - | - | - | - |
| Sunday | 9-16 | 0 | - | - | - | - | - | - | - |
| Sunday | 16-19 | 0 | - | - | - | - | - | - | - |
| Sunday | from 19 (incl. after midnight) | 0 | - | - | - | - | - | - | - |

##### All eight lines pooled, by day type (trips of all lines count once)
| day type | n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|
| Weekday | 4072 | 31.5 | 58.6 | 67.3 | 111.7 | 23.8 | 47.9 | 58.6 |
| Saturday | 1644 | 25.4 | 50.5 | 57.2 | 101.0 | 24.1 | 47.9 | 54.8 |
| Sunday | 1414 | 18.6 | 40.7 | 46.7 | 100.0 | 17.9 | 38.1 | 44.6 |

### Sensitivity: weekday, both directions, three ways to count
| line | way |  n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |
|---|---|---|---|---|---|---|---|---|---|
| 31 | anchored, all trips (main) | 1876 | 41.6 | 65.3 | 71.5 | 111.7 | 40.4 | 64.7 | 71.3 |
| 31 | from zero, all trips | 1876 | 41.6 | 65.3 | 71.5 | 111.7 | 40.4 | 64.7 | 71.3 |
| 31 | from zero, closing trips only | 1868 | 41.8 | 65.3 | 71.5 | 111.7 | 40.5 | 64.8 | 71.3 |
| 89 | anchored, all trips (main) | 253 | 23.7 | 38.0 | 42.1 | 56.3 | 23.7 | 38.0 | 42.1 |
| 89 | from zero, all trips | 253 | 23.7 | 38.0 | 42.1 | 56.3 | 23.7 | 38.0 | 42.1 |
| 89 | from zero, closing trips only | 253 | 23.7 | 38.0 | 42.1 | 56.3 | 23.7 | 38.0 | 42.1 |
| 70 | anchored, all trips (main) | 472 | 18.7 | 35.7 | 43.7 | 64.7 | 18.7 | 35.7 | 43.7 |
| 70 | from zero, all trips | 472 | 18.7 | 35.7 | 43.7 | 64.7 | 18.7 | 35.7 | 43.7 |
| 70 | from zero, closing trips only | 472 | 18.7 | 35.7 | 43.7 | 64.7 | 18.7 | 35.7 | 43.7 |
| 67 | anchored, all trips (main) | 269 | 15.6 | 25.4 | 28.6 | 42.8 | 15.6 | 25.4 | 28.6 |
| 67 | from zero, all trips | 269 | 15.6 | 25.4 | 28.6 | 42.8 | 15.6 | 25.4 | 28.6 |
| 67 | from zero, closing trips only | 269 | 15.6 | 25.4 | 28.6 | 42.8 | 15.6 | 25.4 | 28.6 |
| 83 | anchored, all trips (main) | 748 | 36.8 | 61.7 | 70.1 | 96.9 | 38.5 | 63.9 | 75.0 |
| 83 | from zero, all trips | 748 | 36.8 | 61.7 | 70.1 | 96.9 | 38.5 | 63.9 | 75.0 |
| 83 | from zero, closing trips only | 748 | 36.8 | 61.7 | 70.1 | 96.9 | 38.5 | 63.9 | 75.0 |
| 99 | anchored, all trips (main) | 234 | 7.1 | 10.8 | 12.8 | 16.8 | 7.3 | 10.8 | 13.4 |
| 99 | from zero, all trips | 234 | 6.2 | 10.2 | 12.6 | 16.8 | 6.2 | 10.2 | 12.0 |
| 99 | from zero, closing trips only | 79 | 5.9 | 9.2 | 11.0 | 16.6 | 5.9 | 9.1 | 9.2 |
| 76 | anchored, all trips (main) | 178 | 9.0 | 17.7 | 24.4 | 39.0 | 9.0 | 17.7 | 24.4 |
| 76 | from zero, all trips | 178 | 8.4 | 16.1 | 24.4 | 39.0 | 8.4 | 16.1 | 24.4 |
| 76 | from zero, closing trips only | 95 | 8.4 | 22.0 | 27.2 | 39.0 | 8.4 | 22.0 | 27.2 |
| 42 | anchored, all trips (main) | 42 | 9.8 | 15.0 | 16.3 | 19.5 | 9.8 | 15.0 | 16.3 |
| 42 | from zero, all trips | 42 | 9.8 | 15.0 | 16.3 | 19.5 | 9.8 | 15.0 | 16.3 |
| 42 | from zero, closing trips only | 42 | 9.8 | 15.0 | 16.3 | 19.5 | 9.8 | 15.0 | 16.3 |

### Weekday trips with the highest anchored peak load, per line (peak; version, planned trip, direction, departure hour)
line 31: 111.7 (14-B-25, 95069, dir 2, h07); 110.0 (14-B-25, 95528, dir 2, h07); 106.0 (14-B-25, 92650, dir 2, h08); 99.7 (14-A-25, 25352, dir 2, h07); 99.6 (14-B-25, 96332, dir 2, h07); 99.0 (55-B-25, 95645, dir 2, h07)
line 89: 56.3 (15-A-25, 26375, dir 1, h07); 51.3 (15-A-25, 53497, dir 1, h08); 50.9 (15-A-25, 26409, dir 2, h16); 48.6 (15-A-25, 9352, dir 1, h08); 47.7 (15-A-25, 14775, dir 1, h07); 46.6 (15-A-25, 31493, dir 1, h07)
line 70: 64.7 (15-E-25, 113376, dir 2, h07); 58.9 (15-E-25, 113377, dir 1, h07); 51.8 (15-A-25, 72030, dir 1, h17); 51.4 (15-A-25, 63073, dir 2, h07); 50.4 (15-E-25, 113417, dir 1, h17); 50.3 (15-E-25, 113856, dir 1, h17)
line 67: 42.8 (15-A-25, 72041, dir 1, h07); 37.8 (15-A-25, 48490, dir 2, h17); 36.2 (15-A-25, 48484, dir 2, h16); 35.7 (15-A-25, 80449, dir 2, h17); 33.2 (15-A-25, 80455, dir 2, h18); 31.7 (15-A-25, 67612, dir 1, h06)
line 83: 96.9 (14-E-25, 113195, dir 1, h07); 90.0 (14-A-25, 46999, dir 1, h08); 88.1 (14-A-25, 57609, dir 1, h07); 87.5 (14-A-25, 57578, dir 1, h07); 87.4 (14-E-25, 112840, dir 1, h08); 84.2 (14-A-25, 83636, dir 1, h07)
line 99: 16.8 (14-D-25, 102449, dir 2, h16); 16.6 (14-D-25, 102443, dir 2, h15); 16.4 (55-D-25, 104866, dir 2, h15); 15.7 (55-D-25, 104402, dir 1, h06); 15.5 (14-D-25, 102024, dir 1, h06); 14.9 (15-A-25, 58446, dir 2, h15)
line 76: 39.0 (15-A-25, 37203, dir 1, h08); 34.1 (15-A-25, 84676, dir 1, h07); 28.3 (15-A-25, 80397, dir 1, h08); 28.0 (15-A-25, 43009, dir 1, h07); 27.2 (15-A-25, 37201, dir 1, h07); 26.7 (15-A-25, 84678, dir 1, h08)
line 42: 19.5 (15-A-25, 76376, dir 1, h09); 17.7 (15-A-25, 9648, dir 1, h07); 16.3 (15-A-25, 80508, dir 1, h09); 15.2 (15-A-25, 80504, dir 1, h08); 15.0 (15-A-25, 4237, dir 1, h08); 14.9 (15-A-25, 84850, dir 1, h09)

## 7. Loads per stop and hour (table for the simulator)

Built on 14 Dec 2026 from the same four files, for the block "VBZ loads" of `spec/simulator_spec.tex`.

| Item | Value |
|---|---|
| File | `case_study/data/vbz_stop_hour_loads.csv` (5,293 rows, 237,117 B; tracked, public data) |
| Script | `case_study/scripts/loads/stop_hour_loads.py` (Python standard library only; `python -I stop_hour_loads.py REISENDE.csv TAGTYP.csv LINIE.csv HALTESTELLEN.csv [--out FILE]`) |
| Test | `tests/test_case_study_loads.py` (synthetic sample of two trips and more) |
| Lines | 31, 89, 70, 67, 83, 99, 76, 42 |
| Weekday rule | day-type versions whose name starts with 14, 15 or 55 (`TAGTYP.csv`), as in section 2. Saturday and Sunday are not in the table |
| Trip | (day-type version, line, `Plan_Fahrt_Id`, `Richtung`), as in section 2. A stop seen at several `Sequenz` values of one direction keeps them apart |

Columns:

| Column | Meaning |
|---|---|
| `line`, `direction` | line name and `Richtung` (1 or 2) |
| `seq` | stop order (`Sequenz`) |
| `stop_name` | `Haltestellenlangname` of `Haltestellen_Id` (`HALTESTELLEN.csv`) |
| `hour` | hour of the departure of the trip from its first stop (`FZ_AB` at its lowest `Sequenz`); 24 and 25 after midnight |
| `n_trips` | number of trips averaged in the row |
| `mean_load` | mean of `Besetzung` over those trips: the load on the segment after the stop |

A row is one (line, direction, seq, stop, hour). A row with an empty `Besetzung` is skipped. The first stop of a direction differs between trips of the same direction (short turns), so a `seq` can hold more than one stop.

Sanity check: the mean over the weekday trips of the peak load per trip (the maximum `Besetzung` of the trip, recomputed per trip from the same rows) agrees with the "Weekday, all hours" mean of section 6 for every line: 41.6 (line 31, 1,876 trips), 23.7 (89, 253), 18.7 (70, 472), 15.6 (67, 269), 36.8 (83, 748), 7.1 (99, 234), 9.0 (76, 178), 9.8 (42, 42). The 748 trips of line 83 give 36.8, as in section 3. The script prints this check.

