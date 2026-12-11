"""Weekly air temperature of Zurich / Fluntern (SMA) from MeteoSwiss daily means (tre200d0).

Usage: python -I weekly_temperature.py <ogd-smn_sma_d_historical.csv> <out.csv> [first_year last_year]

Input: the MeteoSwiss file "ogd-smn_sma_d_historical.csv" (CSV, separator ";", Windows-1252; timestamps in UTC;
tre200d0 = daily mean of the air temperature 2 m above ground, degrees Celsius).
Default years: 2016-2025.

Weeks (calendar dates of a common year; the same dates in every year):
  week w = days 7(w-1)+1 ... 7w of the year, w = 1..51; week 52 = day 358 to 31 December (24-31 December, 8 days).
  Week 1 = 1-7 January. 29 February (leap years) belongs to week 9 (26 February - 4 March), which then has 8 days.
Output columns: week, first_day (MM-DD), last_day, mean_c, p10_c, p90_c, n_days.
mean_c = mean of the daily means of all days of the week over the years; p10_c, p90_c = percentiles of the same daily
means (linear interpolation between order statistics, the default of numpy); n_days = number of non-missing daily means.
"""
import csv, sys, datetime, statistics, math

src, out = sys.argv[1], sys.argv[2]
y0, y1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2016, 2025)


def percentile(v, q):
    s = sorted(v)
    h = (len(s) - 1) * q / 100.0
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (h - lo)


# Week table from the common year 2025.
ref = datetime.date(2025, 1, 1)
week_of = {}  # (month, day) -> week
for k in range(365):
    d = ref + datetime.timedelta(days=k)
    week_of[(d.month, d.day)] = min(k // 7 + 1, 52)
week_of[(2, 29)] = week_of[(2, 28)]

with open(src, encoding="cp1252", newline="") as f:
    rows = list(csv.DictReader(f, delimiter=";"))
assert all(r["station_abbr"] == "SMA" for r in rows)

vals = {}  # date -> float or None
for r in rows:
    d = datetime.datetime.strptime(r["reference_timestamp"], "%d.%m.%Y %H:%M")
    assert d.hour == 0 and d.minute == 0
    if y0 <= d.year <= y1:
        t = r["tre200d0"].strip()
        vals[d.date()] = float(t) if t not in ("", "-") else None

first, last = datetime.date(y0, 1, 1), datetime.date(y1, 12, 31)
expected = (last - first).days + 1
absent = [first + datetime.timedelta(days=k) for k in range(expected) if first + datetime.timedelta(days=k) not in vals]
empty = [d for d, v in vals.items() if v is None]
print("years %d-%d" % (y0, y1), "expected days", expected, "rows in range", len(vals),
      "absent rows", len(absent), "empty tre200d0", len(empty))
if absent:
    print("absent dates:", [str(d) for d in absent])
if empty:
    print("empty dates:", sorted(str(d) for d in empty))

per_week = {w: [] for w in range(1, 53)}
days_in_week = {w: 0 for w in range(1, 53)}  # calendar days, missing included
allv = []
for d, v in vals.items():
    w = week_of[(d.month, d.day)]
    days_in_week[w] += 1
    if v is not None:
        per_week[w].append(v)
        allv.append(v)

# first and last calendar day of each week
span = {}
for (m, d), w in week_of.items():
    if (m, d) == (2, 29):
        continue
    lo, hi = span.get(w, ((m, d), (m, d)))
    span[w] = (min(lo, (m, d)), max(hi, (m, d)))

with open(out, "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f, lineterminator="\n")
    wr.writerow(["week", "first_day", "last_day", "mean_c", "p10_c", "p90_c", "n_days"])
    for w in range(1, 53):
        v = per_week[w]
        (m0, d0), (m1, d1) = span[w]
        wr.writerow([w, "%02d-%02d" % (m0, d0), "%02d-%02d" % (m1, d1), "%.2f" % statistics.mean(v),
                     "%.2f" % percentile(v, 10), "%.2f" % percentile(v, 90), len(v)])
        print(w, "%02d-%02d" % (m0, d0), "%02d-%02d" % (m1, d1), "mean %.2f p10 %.2f p90 %.2f n %d (calendar days %d)"
              % (statistics.mean(v), percentile(v, 10), percentile(v, 90), len(v), days_in_week[w]))

print("annual mean (all %d daily means) %.2f" % (len(allv), statistics.mean(allv)))
for y in range(y0, y1 + 1):
    yv = [v for d, v in vals.items() if d.year == y and v is not None]
    print(y, "days", len(yv), "mean %.2f" % statistics.mean(yv))
# mean of the 52 weekly means (differs slightly from the annual mean because the weeks have different numbers of days)
print("mean of the 52 weekly means %.2f" % statistics.mean(statistics.mean(per_week[w]) for w in range(1, 53)))
print("total n_days", sum(len(per_week[w]) for w in range(1, 53)))
