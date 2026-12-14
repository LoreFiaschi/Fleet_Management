"""Day-to-day spread of the passenger counts at the VBZ stop Hardbruecke, by hour.

Data: "Fahrgastfrequenzen an der VBZ-Haltestelle Hardbruecke", city of Zurich open data, CC0
(https://data.stadt-zuerich.ch/dataset/vbz_frequenzen_hardbruecke). One row per 5 minutes, counting line
and platform: columns In, Out, Timestamp, Name. A 5-minute slot without people has no row.
We use the counting lines "Ost-VBZ Total" and "West-VBZ total" (VBZ vehicles, the two platforms).

Usage:  python hardbruecke_spread.py DATA_DIR [OUT_CSV]
DATA_DIR holds frequenzen_hardbruecke_2024.csv and frequenzen_hardbruecke_2025.csv, downloaded from
https://data.stadt-zuerich.ch/dataset/vbz_frequenzen_hardbruecke (CC0). The files are public but large (60 MB);
they are not in the repository. OUT_CSV defaults to case_study/data/hardbruecke_spread_by_hour.csv.

Method (see case_study/demand_spread.md, section 6):
  - kept days: Monday to Friday of 2024 and 2025, without the public holidays of the canton of Zurich,
    without the days of a data fault; set "no_school_hol" also without the school holidays of the
    city of Zurich;
  - per platform and hour: daily sum of In, of Out, of In + Out; mean m, standard deviation sd (ddof 1),
    CV = sd / m, sigma_day = sqrt(max(0, CV^2 - 1/m)) (excess over Poisson);
  - "adjusted" rows: each daily value is divided by the mean of its group (day-of-week group Mon,
    Tue-Thu, Fri, times calendar quarter) before sd and CV are taken, so that a weekday pattern or
    a trend is not read as spread.
"""
import sys
import datetime as dt
import numpy as np
import pandas as pd

from pathlib import Path

OUT_CSV = str(Path(__file__).resolve().parents[2] / "data" / "hardbruecke_spread_by_hour.csv")

PLATFORMS = {"Ost-VBZ Total": "Ost", "West-VBZ total": "West"}

# Public holidays of the canton of Zurich, Monday to Friday only (weekend dates omitted).
# Neujahr, Berchtoldstag, Karfreitag, Ostermontag, 1 May, Auffahrt, Pfingstmontag, 1 August (Bundesfeier),
# Weihnachten, Stephanstag. Sechselaeuten (third Monday of April, moved if it is Easter Monday) is a
# holiday of the city of Zurich only; it is excluded as well.
PUBLIC_HOLIDAYS = {
    "2024-01-01": "Neujahr", "2024-01-02": "Berchtoldstag", "2024-03-29": "Karfreitag",
    "2024-04-01": "Ostermontag", "2024-04-15": "Sechselaeuten", "2024-05-01": "Tag der Arbeit",
    "2024-05-09": "Auffahrt", "2024-05-20": "Pfingstmontag", "2024-08-01": "Bundesfeier",
    "2024-12-25": "Weihnachten", "2024-12-26": "Stephanstag",
    "2025-01-01": "Neujahr", "2025-01-02": "Berchtoldstag", "2025-04-18": "Karfreitag",
    "2025-04-21": "Ostermontag", "2025-04-28": "Sechselaeuten", "2025-05-01": "Tag der Arbeit",
    "2025-05-29": "Auffahrt", "2025-06-09": "Pfingstmontag", "2025-08-01": "Bundesfeier",
    "2025-12-25": "Weihnachten", "2025-12-26": "Stephanstag",
}

# School holidays of the Volksschule of the city of Zurich (first day, last day, inclusive).
# Source: 2024/25 and 2025/26 from the school plans "Datenplan 2024/25" (Schule Chriesiweg) and "Elternagenda
# 2025/26" (Schule Freilager) on stadt-zuerich.ch; 2024 Sport, Fruehling, Sommer from the city's holiday list
# as quoted by a search result, and consistent with the week rule of the city page
# https://www.stadt-zuerich.ch/schulferien.html (Sport weeks 7-8, Fruehling 17-18, Sommer 29-33, Herbst 41-42).
# The 2023/24 Christmas holidays are not needed: the data start on 16 Jan 2024 (and 2 Jan is a holiday).
# Not a school holiday but school-free: Auffahrtsbruecke 30 May 2025 (listed with the holidays below).
SCHOOL_HOLIDAYS = [
    ("2024-02-12", "2024-02-23", "Sportferien 2024"),
    ("2024-04-22", "2024-05-03", "Fruehlingsferien 2024"),
    ("2024-07-15", "2024-08-16", "Sommerferien 2024"),
    ("2024-10-07", "2024-10-18", "Herbstferien 2024"),
    ("2024-12-23", "2025-01-03", "Weihnachtsferien 2024/25"),
    ("2025-02-10", "2025-02-21", "Sportferien 2025"),
    ("2025-04-21", "2025-05-02", "Fruehlingsferien 2025"),
    ("2025-05-30", "2025-05-30", "Auffahrtsbruecke 2025 (school-free)"),
    ("2025-07-14", "2025-08-15", "Sommerferien 2025"),
    ("2025-10-06", "2025-10-17", "Herbstferien 2025"),
    ("2025-12-22", "2026-01-02", "Weihnachtsferien 2025/26"),
]

FAULT_RUN = 12            # a run of 12 empty 5-minute slots (1 hour) between 6:00 and 22:00 is a fault
BANDS = [("early (5-6)", 5, 6), ("morning peak (7-8)", 7, 8), ("midday (9-15)", 9, 15),
         ("evening peak (16-18)", 16, 18), ("evening (19-23)", 19, 23)]
MIN_MEAN = 20.0           # hours with a mean below this are not used in the band medians


def load(data_dir):
    frames = [pd.read_csv(f"{data_dir}\\frequenzen_hardbruecke_{y}.csv", parse_dates=["Timestamp"])
              for y in (2024, 2025)]
    df = pd.concat(frames)
    df = df[df.Name.isin(PLATFORMS)].copy()
    df["platform"] = df.Name.map(PLATFORMS)
    df["day"] = df.Timestamp.dt.normalize()
    df["hour"] = df.Timestamp.dt.hour
    df["InOut"] = df["In"] + df["Out"]
    return df


def hourly_table(df, days):
    """Return daily hourly sums, one row per (platform, day, hour); empty hours are 0."""
    idx = pd.MultiIndex.from_product([sorted(PLATFORMS.values()), days, range(24)],
                                     names=["platform", "day", "hour"])
    h = df.groupby(["platform", "day", "hour"])[["In", "Out", "InOut"]].sum()
    return h.reindex(idx, fill_value=0)


def fault_days(df, days):
    """Days with a run of >= FAULT_RUN empty slots between 6:00 and 22:00 on a platform, or no data."""
    bad = {}
    for p, g in df.groupby("platform"):
        present = set(g.Timestamp)
        for d in days:
            slots = [d + pd.Timedelta(minutes=5 * k) for k in range(6 * 12, 22 * 12)]
            run = longest = 0
            for t in slots:
                run = 0 if t in present else run + 1
                longest = max(longest, run)
            if longest >= FAULT_RUN:
                bad.setdefault(d, []).append(f"{p}:{longest}")
    return bad


def spread(x):
    m, sd = x.mean(), x.std(ddof=1)
    cv = sd / m if m > 0 else np.nan
    sig = np.sqrt(max(0.0, cv ** 2 - 1.0 / m)) if m > 0 else np.nan
    return len(x), m, sd, cv, sig


def stats_rows(h, days, label, adjusted):
    """Rows for the CSV. h: hourly sums indexed (platform, day, hour); days: kept days."""
    rows = []
    days = pd.DatetimeIndex(days)
    dow = pd.Series(np.where(days.dayofweek == 0, "Mon", np.where(days.dayofweek == 4, "Fri", "Tue-Thu")),
                    index=days)
    grp = pd.Series(dow.values + "-" + days.year.astype(str) + "Q" + days.quarter.astype(str), index=days)
    for p in sorted(PLATFORMS.values()):
        for q in ("In", "Out", "InOut"):
            for hr in range(24):
                x = h.loc[(p, slice(None), hr), q].droplevel([0, 2]).reindex(days)
                if adjusted:
                    gm = x.groupby(grp).transform("mean")
                    m0 = x.mean()
                    # scale each group to the common mean so that only the within-group spread remains
                    x = x / gm * m0
                n, m, sd, cv, sig = spread(x)
                rows.append((p, hr, {"InOut": "In+Out"}.get(q, q), n, m, sd, cv, sig, label, int(adjusted)))
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python hardbruecke_spread.py DATA_DIR [OUT_CSV]")
    data_dir = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else OUT_CSV
    df = load(data_dir)
    first, last = df.day.min(), df.day.max()
    print("columns:", ["In", "Out", "Timestamp", "Name"], "| counting lines used:", list(PLATFORMS))
    print("data from", first, "to", last)

    alldays = pd.date_range(first, last, freq="D")
    wk = alldays[alldays.dayofweek < 5]
    print("weekdays in range:", len(wk))
    # the first day starts late (data from 14:55): not a full day
    partial = [d for d in wk if d == first and df[df.day == d].Timestamp.min().hour > 0]
    nodata = [d for d in wk if d not in set(df.day)]
    hol = [d for d in wk if d.strftime("%Y-%m-%d") in PUBLIC_HOLIDAYS]
    cand = [d for d in wk if d not in partial and d not in nodata and d not in hol]
    faults = fault_days(df, cand)
    print("partial first day:", [str(d.date()) for d in partial])
    print("days without any row:", [str(d.date()) for d in nodata])
    print("public holidays on weekdays in range:", len(hol), [str(d.date()) for d in hol])
    print("fault days (run of empty slots, 6-22 h):", {str(d.date()): v for d, v in faults.items()})
    kept = [d for d in cand if d not in faults]
    sh = set()
    for a, b, _ in SCHOOL_HOLIDAYS:
        sh.update(pd.date_range(a, b, freq="D"))
    kept_ns = [d for d in kept if d not in sh]
    print("kept weekdays (all):", len(kept), "| without school holidays:", len(kept_ns))

    h = hourly_table(df, pd.DatetimeIndex(alldays))
    rows = []
    for label, days in (("all", kept), ("no_school_hol", kept_ns)):
        for adj in (False, True):
            rows += stats_rows(h, days, label, adj)
    cols = ["platform", "hour", "quantity", "n_days", "mean", "sd", "cv", "sigma_day", "day_set", "adjusted"]
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(out_csv, index=False, float_format="%.4f")
    print("wrote", out_csv, len(out), "rows")

    # ---- band summary: median sigma_day over platforms and hours of the band
    def band_table(label, adj):
        t = out[(out.day_set == label) & (out.adjusted == adj) & (out["mean"] >= MIN_MEAN)]
        res = {}
        for name, a, b in BANDS:
            s = t[(t.hour >= a) & (t.hour <= b)]
            res[name] = {q: (s[s.quantity == q].sigma_day.median(), s[s.quantity == q].cv.median(),
                             s[s.quantity == q]["mean"].median()) for q in ("In", "Out", "In+Out")}
        return res
    for label in ("all", "no_school_hol"):
        for adj in (0, 1):
            print(f"\n== band medians, day set {label}, adjusted {adj}: sigma_day (CV, mean count)")
            for name, r in band_table(label, adj).items():
                print(f"{name:24s}", "  ".join(f"{q}: {v[0]:.3f} ({v[1]:.3f}, {v[2]:.0f})" for q, v in r.items()))

    # ---- day of week
    print("\n== CV by day of week (no_school_hol days, In+Out, median over hours of the band, platforms apart)")
    kd = pd.DatetimeIndex(kept_ns)
    for p in sorted(PLATFORMS.values()):
        for name, a, b in BANDS:
            line = []
            for gname, sel in (("Mon", kd.dayofweek == 0), ("Tue-Thu", (kd.dayofweek >= 1) & (kd.dayofweek <= 3)),
                               ("Fri", kd.dayofweek == 4)):
                dd = kd[sel]
                cvs, ms = [], []
                for hr in range(a, b + 1):
                    x = h.loc[(p, slice(None), hr), "InOut"].droplevel([0, 2]).reindex(dd)
                    if x.mean() >= MIN_MEAN:
                        cvs.append(x.std(ddof=1) / x.mean())
                        ms.append(x.mean())
                line.append(f"{gname} n={len(dd)}: CV {np.median(cvs):.3f} mean {np.median(ms):.0f}")
            print(f"{p:5s} {name:24s}", " | ".join(line))

    # ---- trend: by quarter, Tue-Thu only (one weekday group), In+Out
    print("\n== quarters (no_school_hol, Tue-Thu): n, mean daily In+Out 7-18 h, median CV by hour 7-18")
    for p in sorted(PLATFORMS.values()):
        for yq, g in pd.Series(kd[(kd.dayofweek >= 1) & (kd.dayofweek <= 3)]).groupby(
                [kd[(kd.dayofweek >= 1) & (kd.dayofweek <= 3)].year,
                 kd[(kd.dayofweek >= 1) & (kd.dayofweek <= 3)].quarter]):
            dd = pd.DatetimeIndex(g.values)
            tot = h.loc[(p, slice(None), slice(7, 18)), "InOut"].groupby(level=[0, 1]).sum().droplevel(0).reindex(dd)
            cvs = []
            for hr in range(7, 19):
                x = h.loc[(p, slice(None), hr), "InOut"].droplevel([0, 2]).reindex(dd)
                cvs.append(x.std(ddof=1) / x.mean())
            print(f"{p:5s} {yq[0]}Q{yq[1]}  n={len(dd):3d}  mean daily 7-18 h: {tot.mean():7.0f}  "
                  f"CV of the daily total: {tot.std(ddof=1) / tot.mean():.3f}  median hourly CV: {np.median(cvs):.3f}")

    # ---- the first half-year of 2024 against the second half of 2025: trend of the level
    tot = h.loc[(slice(None), slice(None), slice(7, 18)), "InOut"].groupby(level=[0, 1]).sum()
    for p in sorted(PLATFORMS.values()):
        s = tot.loc[p].reindex(kd[(kd.dayofweek >= 1) & (kd.dayofweek <= 3)])
        t = np.arange(len(s))
        slope = np.polyfit(t, s.values, 1)[0]
        print(f"{p}: linear trend of the daily total over the kept Tue-Thu days: {slope:.2f} per day index,"
              f" i.e. {slope * len(s) / s.mean() * 100:.1f} % of the mean over the whole period")


if __name__ == "__main__":
    main()
