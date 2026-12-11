# Weekly air temperature of Zurich

Status: done (11 Dec 2026). Table computed from the daily means of 2016-2025, no missing value. Use: seasonal degradation increments of the case study (one value per week).

## 1. Source

| Item | Value |
|---|---|
| Provider | MeteoSwiss, SwissMetNet (the automatic network), open data |
| Station | Zürich / Fluntern, code SMA |
| Parameter | `tre200d0`: "Air temperature 2 m above ground; daily mean", unit degrees Celsius, 1 decimal (parameter list `ogd-smn_meta_parameters.csv`) |
| Licence | CC BY (field `license` of the STAC collection `ch.meteoschweiz.ogd-smn`) |
| STAC item | https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/sma |
| Data file | https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/sma/ogd-smn_sma_d_historical.csv (6,462,267 B; daily values from 1 Jan 1864 to 31 Dec 2025; downloaded 11 Dec 2026) |
| Parameter list | https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_parameters.csv (50,180 B) |

- **Daily file, not hourly.** The daily file `tre200d0` covers all years of 2016-2025 in one "historical" file (it ends on 31 Dec 2025), so the hourly files `tre200h0` by decade were not needed.
- **Documentation read.**
  - Collection description (STAC): 158 stations; resolutions 10 min, hour, day, month, year; files "now", "recent" and "historical".
  - Parameter list: the meaning and unit of `tre200d0` (above).
  - Page "Download" of the MeteoSwiss open data documentation, https://opendatadocs.meteoswiss.ch/general/download (read the sections on granularities and on time stamps).
- **What the documentation says about the time zone.** "All reference time stamps at MeteoSwiss are in UTC." For the daily granularity: "For most parameters the sum, mean or max/min from 00:00 to 23:50 of the according date", and for daily values the time stamp is the beginning of the interval. So a "day" is a UTC day (01:00-24:00 Swiss winter time, 02:00-01:00 summer time). Missing values are empty fields. The documentation also says that daily values of automatic stations are computed from the 10-minute values according to WMO guidelines.
- **Not read:** the documentation was read for the points above only; the other pages of the open data documentation were not read.

## 2. Method

Script: `case_study/scripts/weather/weekly_temperature.py` (standard library only; run with `python -I`). Input: the file above; output: `case_study/data/zurich_weekly_temperature.csv`.

- Years 2016-2025: 3,653 days (3 leap years).
- Weeks, by calendar date (the same dates in every year):
  - Week `w` = days `7(w-1)+1` to `7w` of a common year, for `w = 1..51`. Week 1 = 1-7 January.
  - Week 52 = 24-31 December (day 358 to the end of the year).
  - 29 February (leap years) belongs to week 9 (26 February - 4 March).
- Correction of the brief: 52 weeks of 7 days cover 364 days, so week 52 starts on 24 December (not 23 December) and has 8 days in every year. Week 9 has 8 days in a leap year. The `n_days` of week 52 is 80 (8 days x 10 years) and that of week 9 is 73 (7 x 10 + 3 leap days).
- Per week: `mean_c` = mean of all daily means of the week over the 10 years; `p10_c`, `p90_c` = 10th and 90th percentiles of the same daily means (linear interpolation between the sorted values, as `numpy.percentile` does by default); `n_days` = number of non-missing daily means used.
- Annual mean: mean of all 3,653 daily means.

## 3. Result

Table: `case_study/data/zurich_weekly_temperature.csv`, columns `week, first_day, last_day, mean_c, p10_c, p90_c, n_days` (values in degrees Celsius, 2 decimals).

| Quantity | Value |
|---|---|
| Annual mean (3,653 days, 2016-2025) | 10.70 degrees C |
| Mean of the 52 weekly means | 10.72 degrees C (differs because weeks 9 and 52 have more days) |
| Coldest week | week 3 (15-21 January): mean -0.13, p10 -5.01, p90 4.60 |
| Warmest week | week 33 (13-19 August): mean 20.64, p10 17.10, p90 23.92 |
| Mean of one year, lowest / highest | 2021: 9.61 / 2022: 11.51 |

- Warmest weeks lie between week 25 and week 34 (means 19.2 to 20.6 degrees C); the weekly mean is below 3 degrees C in weeks 1-4, 6, 48-50 and 52 (week 51: 3.07).
- The yearly means (2016-2025): 9.92, 10.20, 11.14, 10.57, 10.90, 9.61, 11.51, 11.44, 11.04, 10.64.

## 4. Checks

- Rows in the file for 1 Jan 2016 - 31 Dec 2025: 3,653 of 3,653 expected days, no absent date.
- Empty `tre200d0` values in that range: 0. Missing values used: 0.
- Sum of `n_days` over the 52 weeks: 3,653. Each week has 70 days, except week 9 (73) and week 52 (80), as computed above.
- Station code of every row: SMA. Every timestamp is at 00:00 (daily granularity).

## 5. Limits

- One station (Fluntern); the depots and lines are in other parts of the city, and their temperature may differ (the difference was not measured here).
- Air temperature 2 m above ground, not the temperature of a battery pack or an inverter. The step from air to component temperature belongs to the component models.
- Daily means hide the daily cycle (night and afternoon); ten years give a climate of the recent decade, not a long-term normal.
- The weeks are fixed calendar dates, not ISO weeks.
