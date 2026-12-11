"""Peak passenger load per trip of eight VBZ lines, from the open VBZ passenger counts.

Source: "Fahrgastzahlen VBZ", data.stadt-zuerich.ch, year 2025, CC0 (see case_study/line_loads.md).
Usage: python -I line_loads.py <REISENDE.csv> <TAGTYP.csv> <LINIE.csv> <HALTESTELLEN.csv>

A trip is one (day-type version, line, planned trip id, direction). The load after stop n is
the load before it + boardings - alightings. Two reconstructions:
  - "from zero": the load before the first stop is 0 (the method asked for);
  - "anchored": the load before the first stop is L0 = Besetzung(first segment) - boardings(first stop)
    + alightings(first stop), i.e. the passengers already on board when the trip starts
    (the column Besetzung is the occupancy on the segment after each stop). L0 is 0 for most trips.
The peak load of a trip is the maximum over the stops of the load after the stop.
Standard library only; prints everything it counts.
"""
import csv, sys
from collections import Counter, defaultdict

LINES = ["31", "89", "70", "67", "83", "99", "76", "42"]
DAYTYPE = {"14": "Weekday", "15": "Weekday", "55": "Weekday", "66": "Saturday", "77": "Sunday"}
DAYS = ["Weekday", "Saturday", "Sunday"]
BANDS = [("before 7", 0, 7), ("7-9", 7, 9), ("9-16", 9, 16), ("16-19", 16, 19), ("from 19 (incl. after midnight)", 19, 30)]
TOL_ABS, TOL_REL = 1.0, 0.05   # a trip closes if |final load| <= max(1, 5 % of its boardings)


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig"), delimiter=";"))


def quantile(vals, wts, q):
    """Smallest value whose cumulative weight reaches q of the total (no interpolation)."""
    pairs = sorted(zip(vals, wts))
    tot = sum(w for _, w in pairs)
    cum = 0.0
    for v, w in pairs:
        cum += w
        if cum >= q * tot - 1e-12:
            return v
    return pairs[-1][0]


def stats(trips):
    """trips: list of (peak, weight)."""
    if not trips:
        return None
    v = [p for p, _ in trips]
    w = [x for _, x in trips]
    one = [1.0] * len(v)
    return dict(n=len(v), mean=sum(v) / len(v), p90=quantile(v, one, .90), p95=quantile(v, one, .95),
                max=max(v), wmean=sum(a * b for a, b in zip(v, w)) / sum(w),
                wp90=quantile(v, w, .90), wp95=quantile(v, w, .95))


def fmt(s):
    if s is None:
        return "| 0 | - | - | - | - | - | - | - |"
    return "| %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
        s["n"], s["mean"], s["p90"], s["p95"], s["max"], s["wmean"], s["wp90"], s["wp95"])


H1 = "| n trips | mean | p90 | p95 | max | mean (day-weighted) | p90 (day-weighted) | p95 (day-weighted) |"
H2 = "|---|---|---|---|---|---|---|---|"


def table(title, first, rows):
    """rows: list of (label list, list of (peak, weight))."""
    print("\n" + title)
    print("| " + " | ".join(first) + " " + H1)
    print("|" + "---|" * len(first) + H2[1:])
    for lab, sub in rows:
        print("| " + " | ".join(lab) + " " + fmt(stats(sub)))


def med(v):
    v = sorted(v)
    return v[len(v) // 2]


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # python -I ignores PYTHONIOENCODING
    tagtyp = {r["Tagtyp_Id"]: r["Tagtypname"] for r in read(sys.argv[2])}
    names = {r["Haltestellen_Id"]: r["Haltestellenlangname"] for r in read(sys.argv[4])}
    vsys = {r["Linienname"]: r["VSYS"] for r in read(sys.argv[3])}
    raw = [r for r in read(sys.argv[1]) if r["Linienname"] in LINES]
    print("rows of the eight lines:", len(raw))
    print("system code (LINIE.csv VSYS; B bus, TR trolleybus):", {l: vsys.get(l) for l in LINES})
    print("Nachtnetz flag values:", dict(Counter(r["Nachtnetz"] for r in raw)))
    print("tag types used (id, name):", sorted({(r["Tagtyp_Id"], tagtyp[r["Tagtyp_Id"]]) for r in raw}, key=lambda x: x[1]))
    unmapped = {tagtyp[r["Tagtyp_Id"]] for r in raw if tagtyp[r["Tagtyp_Id"]].split("-")[0] not in DAYTYPE}
    print("tag types not mapped to a day type:", unmapped or "none")

    groups = defaultdict(list)
    for r in raw:
        groups[(r["Tagtyp_Id"], r["Linienname"], r["Plan_Fahrt_Id"], r["Richtung"])].append(r)
    print("trips (day-type version, line, planned trip, direction):", len(groups))

    trips, nodata, seq_problems = [], [], Counter()
    for key, rs in groups.items():
        rs.sort(key=lambda r: int(r["Sequenz"]))
        seqs = [int(r["Sequenz"]) for r in rs]
        if seqs != list(range(1, len(seqs) + 1)):
            seq_problems["sequence is not 1..n"] += 1
        if not all(rs[i]["Nach_Hst_Id"] == rs[i + 1]["Haltestellen_Id"] for i in range(len(rs) - 1)):
            seq_problems["next stop id does not match next row"] += 1
        if rs[-1]["Nach_Hst_Id"] != "":
            seq_problems["last row has a next stop"] += 1
        if any(r["Einsteiger"] == "" or r["Aussteiger"] == "" for r in rs):
            nodata.append((key, tagtyp[key[0]], len(rs), sum(1 for r in rs if r["Einsteiger"] == "" or r["Aussteiger"] == "")))
            continue
        E = [float(r["Einsteiger"]) for r in rs]
        A = [float(r["Aussteiger"]) for r in rs]
        B = [float(r["Besetzung"]) if r["Besetzung"] != "" else None for r in rs]
        cum, load = [], 0.0
        for e, a in zip(E, A):
            load += e - a
            cum.append(load)
        L0 = (B[0] - E[0] + A[0]) if B[0] is not None else 0.0
        anch = [L0 + c for c in cum]
        diffs = [abs(anch[i] - B[i]) for i in range(len(rs)) if B[i] is not None]
        tt = tagtyp[key[0]]
        boards = sum(E)
        r0 = rs[0]
        trips.append(dict(
            key=key, line=key[1], dirn=key[3], day=DAYTYPE[tt.split("-")[0]], version=tt,
            days=float(r0["Tage_DTV"]), hour=int(r0["FZ_AB"][:2]), nstops=len(rs), boards=boards,
            L0=L0, final0=cum[-1], finalA=anch[-1], peak0=max(cum), peakA=max(anch),
            peakB=max(b for b in B if b is not None), maxdiff=max(diffs), minload0=min(cum),
            nmeas0=sum(1 for r in rs if int(r["Anzahl_Messungen"]) == 0),
            measmed=med([int(r["Anzahl_Messungen"]) for r in rs]),
            first=names.get(r0["Haltestellen_Id"], "?"), last=names.get(rs[-1]["Haltestellen_Id"], "?"),
            tol=max(TOL_ABS, TOL_REL * boards)))
    for t in trips:
        t["closes0"] = abs(t["final0"]) <= t["tol"]
        t["closesA"] = abs(t["finalA"]) <= t["tol"]
        t["startsAt0"] = abs(t["L0"]) <= t["tol"]
    print("structural problems (sequence, stop chain):", dict(seq_problems) or "none")
    print("trips with an empty Einsteiger or Aussteiger in some row (no data; excluded from everything below): %d" % len(nodata))
    for k, v, n, m in nodata:
        print("  excluded: version %s, line %s, planned trip %s, direction %s: %d rows, %d empty" % (v, k[1], k[2], k[3], n, m))
    print("trips kept:", len(trips))

    print("\n## Termini per line and direction (most frequent first and last stop)")
    for l in LINES:
        for d in ("1", "2"):
            ts = [t for t in trips if t["line"] == l and t["dirn"] == d]
            f = Counter(t["first"] for t in ts).most_common(1)[0][0]
            e = Counter(t["last"] for t in ts).most_common(1)[0][0]
            print("line %s direction %s: %s -> %s (%d trips, median %d stops per trip)" % (
                l, d, f, e, len(ts), med([t["nstops"] for t in ts])))

    print("\n## Trips per line and day type (all versions of the timetable together)")
    print("| line | Weekday | Saturday | Sunday | day-type versions |\n|---|---|---|---|---|")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        print("| %s | %d | %d | %d | %d |" % (l, *[sum(1 for t in ts if t["day"] == d) for d in DAYS], len({t["version"] for t in ts})))

    print("\n## Check 1: closure of the load from zero (load before the first stop = 0)")
    print("A trip closes if |final load| <= max(%.0f, %.0f %% of its boardings). Final load = sum of boardings - sum of alightings." % (TOL_ABS, 100 * TOL_REL))
    print("| line | trips | closing | not closing | share not closing | max abs final load | median abs final load | final load > 0 | final load < 0 |\n|---|---|---|---|---|---|---|---|---|")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        bad = [t for t in ts if not t["closes0"]]
        ab = sorted(abs(t["final0"]) for t in ts)
        print("| %s | %d | %d | %d | %.1f %% | %.2f | %.2f | %d | %d |" % (
            l, len(ts), len(ts) - len(bad), len(bad), 100 * len(bad) / len(ts), ab[-1], med(ab),
            sum(1 for t in bad if t["final0"] > 0), sum(1 for t in bad if t["final0"] < 0)))
    bad0 = [t for t in trips if not t["closes0"]]
    print("all lines: %d of %d trips do not close from zero (%.1f %%)" % (len(bad0), len(trips), 100 * len(bad0) / len(trips)))
    print("Non-closing trips by (line, direction):", sorted(Counter((t["line"], t["dirn"]) for t in bad0).items()))
    print("Non-closing trips by day type:", dict(Counter(t["day"] for t in bad0)))
    print("Largest 12 non-closing trips (version, line, planned trip, direction, departure hour, stops, boardings, final load, L0 from Besetzung, peak from zero, peak anchored):")
    for t in sorted(bad0, key=lambda t: -abs(t["final0"]))[:12]:
        print("  %s line %s trip %s dir %s h%02d stops %d boards %.1f final %.2f L0 %.2f peak0 %.1f peakA %.1f" % (
            t["version"], t["line"], t["key"][2], t["dirn"], t["hour"], t["nstops"], t["boards"], t["final0"], t["L0"], t["peak0"], t["peakA"]))

    print("\n## Check 1b: passengers already on board at the first stop (L0), and closure after anchoring")
    print("L0 = Besetzung(first segment) - boardings(first stop) + alightings(first stop).")
    print("| line | trips | trips with |L0| above tolerance | mean L0 of those | max L0 | min L0 | not closing from zero | not closing after anchoring | of those, L0 in tolerance (the load stays on board at the end) |\n|---|---|---|---|---|---|---|---|---|")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        o = [t for t in ts if not t["startsAt0"]]
        nc = [t for t in ts if not t["closesA"]]
        print("| %s | %d | %d | %s | %.2f | %.2f | %d | %d | %d |" % (
            l, len(ts), len(o), "%.2f" % (sum(t["L0"] for t in o) / len(o)) if o else "-",
            max(t["L0"] for t in ts), min(t["L0"] for t in ts), sum(1 for t in ts if not t["closes0"]), len(nc),
            sum(1 for t in nc if t["startsAt0"])))
    badA = [t for t in trips if not t["closesA"]]
    print("all lines: %d of %d trips do not close after anchoring (%.1f %%); largest |final|: %.2f" % (
        len(badA), len(trips), 100 * len(badA) / len(trips), max([abs(t["finalA"]) for t in trips])))
    print("Non-closing after anchoring, by (line, direction):", sorted(Counter((t["line"], t["dirn"]) for t in badA).items()))
    print("Non-closing after anchoring, by departure hour:", sorted(Counter(t["hour"] for t in badA).items()))
    print("Largest 8 non-closing after anchoring (version, line, planned trip, direction, hour, boardings, L0, final from zero, final anchored):")
    for t in sorted(badA, key=lambda t: -abs(t["finalA"]))[:8]:
        print("  %s line %s trip %s dir %s h%02d boards %.1f L0 %.2f final0 %.2f finalA %.2f" % (
            t["version"], t["line"], t["key"][2], t["dirn"], t["hour"], t["boards"], t["L0"], t["final0"], t["finalA"]))

    print("\n## Check 2: anchored load against the column Besetzung on every segment")
    print("| line | trips | max abs difference over all trips and segments | trips with a max difference above 0.01 | median peak anchored | median peak Besetzung | max over trips of |peak anchored - peak Besetzung| |\n|---|---|---|---|---|---|---|")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        print("| %s | %d | %.3f | %d | %.1f | %.1f | %.3f |" % (
            l, len(ts), max(t["maxdiff"] for t in ts), sum(1 for t in ts if t["maxdiff"] > 0.01),
            med([t["peakA"] for t in ts]), med([t["peakB"] for t in ts]), max(abs(t["peakA"] - t["peakB"]) for t in ts)))

    print("\n## Check 3: measurements behind each trip (Anzahl_Messungen; 0 means the values are estimated)")
    print("| line | trips | median over trips of the median Anzahl_Messungen | trips with 0 in some segment | trips with 0 in every segment |\n|---|---|---|---|---|")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        print("| %s | %d | %d | %d | %d |" % (l, len(ts), med([t["measmed"] for t in ts]),
                                              sum(1 for t in ts if t["nmeas0"] > 0), sum(1 for t in ts if t["nmeas0"] == t["nstops"])))

    rows = []
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        for lab, f in (("Weekday, all hours", lambda t: t["day"] == "Weekday"),
                       ("Weekday, 7-9", lambda t: t["day"] == "Weekday" and 7 <= t["hour"] < 9),
                       ("Weekday, 16-19", lambda t: t["day"] == "Weekday" and 16 <= t["hour"] < 19),
                       ("Saturday, all hours", lambda t: t["day"] == "Saturday"),
                       ("Sunday, all hours", lambda t: t["day"] == "Sunday")):
            rows.append(([l, lab], [(t["peakA"], t["days"]) for t in ts if f(t)]))
    table("# Summary: peak load per trip (persons on board), both directions, anchored reconstruction, all kept trips", ["line", "selection"], rows)

    print("\n# Main result: peak load per trip, anchored reconstruction, all kept trips")
    print("Peak load = maximum over the stops of the load after the stop (persons on board). Unweighted columns: every trip of every timetable version counts once. Day-weighted columns: weight = days for which the version applies (Tage_DTV).")
    for l in LINES:
        ts = [t for t in trips if t["line"] == l]
        table("### Line %s: by day type and direction" % l, ["day type", "direction"],
              [([day, d], [(t["peakA"], t["days"]) for t in ts if t["day"] == day and (d == "both" or t["dirn"] == d)])
               for day in DAYS for d in ("1", "2", "both")])
        table("### Line %s: by departure hour band (hour of the first stop), both directions" % l, ["day type", "hour band"],
              [([day, name], [(t["peakA"], t["days"]) for t in ts if t["day"] == day and lo <= t["hour"] < hi])
               for day in DAYS for name, lo, hi in BANDS])
    table("### All eight lines pooled, by day type (trips of all lines count once)", ["day type"],
          [([day], [(t["peakA"], t["days"]) for t in trips if t["day"] == day]) for day in DAYS])

    print("\n# Sensitivity: weekday, both directions, three ways to count")
    print("| line | way | " + H1[1:] + "\n|---|---|" + H2[1:])
    for l in LINES:
        ts = [t for t in trips if t["line"] == l and t["day"] == "Weekday"]
        for lab, sub in (("anchored, all trips (main)", [(t["peakA"], t["days"]) for t in ts]),
                         ("from zero, all trips", [(t["peak0"], t["days"]) for t in ts]),
                         ("from zero, closing trips only", [(t["peak0"], t["days"]) for t in ts if t["closes0"]])):
            print("| %s | %s %s" % (l, lab, fmt(stats(sub))))

    print("\n# Weekday trips with the highest anchored peak load, per line (peak; version, planned trip, direction, departure hour)")
    for l in LINES:
        ts = sorted([t for t in trips if t["line"] == l and t["day"] == "Weekday"], key=lambda t: -t["peakA"])[:6]
        print("line %s: " % l + "; ".join("%.1f (%s, %s, dir %s, h%02d)" % (t["peakA"], t["version"], t["key"][2], t["dirn"], t["hour"]) for t in ts))


main()
