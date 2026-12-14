"""Weekday passenger load per stop and departure hour for eight VBZ lines, from the open VBZ passenger counts.

Source: "Fahrgastzahlen VBZ", data.stadt-zuerich.ch, year 2025, CC0 (see case_study/line_loads.md).
Usage: python -I stop_hour_loads.py <REISENDE.csv> <TAGTYP.csv> <LINIE.csv> <HALTESTELLEN.csv> [--out FILE]
Default output: case_study/data/vbz_stop_hour_loads.csv (relative to this script).

A trip is one (day-type version, line, planned trip id, direction), as in line_loads.py. Weekday trips only:
the version name of the day type (TAGTYP.csv) starts with 14, 15 or 55.
The hour of a trip is the hour of FZ_AB at its first stop (lowest Sequenz); it can exceed 23 after midnight.
Row of the table: (line, direction, seq, stop, hour); mean_load is the mean over the trips of Besetzung
(occupancy on the segment after the stop); n_trips is the number of trips averaged.
Standard library only.
"""
import csv, os, sys
from collections import defaultdict

LINES = ["31", "89", "70", "67", "83", "99", "76", "42"]
WEEKDAY_PREFIXES = ("14", "15", "55")
COLUMNS = ["line", "direction", "seq", "stop_name", "hour", "n_trips", "mean_load"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def trips_of(reisende, tagtyp, lines=LINES):
    """Weekday trips of the given lines: dict key -> list of rows sorted by Sequenz."""
    weekday = {i for i, name in tagtyp.items() if name.startswith(WEEKDAY_PREFIXES)}
    groups = defaultdict(list)
    for r in reisende:
        if r["Linienname"] in lines and r["Tagtyp_Id"] in weekday:
            groups[(r["Tagtyp_Id"], r["Linienname"], r["Plan_Fahrt_Id"], r["Richtung"])].append(r)
    for rs in groups.values():
        rs.sort(key=lambda r: int(r["Sequenz"]))
    return groups


def build_table(reisende, tagtyp, names, lines=LINES):
    """Return (rows, trips) with rows as lists in the order of COLUMNS; trips is the dict of trips_of."""
    trips = trips_of(reisende, tagtyp, lines)
    acc = defaultdict(list)   # (line, direction, seq, stop id, hour) -> loads
    for key, rs in trips.items():
        hour = int(rs[0]["FZ_AB"].split(":")[0])
        for r in rs:
            if r["Besetzung"] == "":
                continue
            acc[(key[1], key[3], int(r["Sequenz"]), r["Haltestellen_Id"], hour)].append(float(r["Besetzung"]))
    order = {l: i for i, l in enumerate(lines)}
    rows = []
    for (line, dirn, seq, hid, hour) in sorted(acc, key=lambda k: (order[k[0]], int(k[1]), k[2], k[3], k[4])):
        v = acc[(line, dirn, seq, hid, hour)]
        rows.append([line, dirn, seq, names.get(hid, "?"), hour, len(v), "%.4f" % (sum(v) / len(v))])
    return rows, trips


def write_table(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)


def mean_peak_per_trip(trips, line):
    """Mean over the trips of a line of the maximum Besetzung per trip (the peak load of line_loads.md)."""
    peaks = []
    for key, rs in trips.items():
        if key[1] != line:
            continue
        b = [float(r["Besetzung"]) for r in rs if r["Besetzung"] != ""]
        if b:
            peaks.append(max(b))
    return (sum(peaks) / len(peaks), len(peaks)) if peaks else (None, 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # python -I ignores PYTHONIOENCODING
    args = sys.argv[1:]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "vbz_stop_hour_loads.csv")
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    reisende_p, tagtyp_p, linie_p, halt_p = args[:4]
    tagtyp = {r["Tagtyp_Id"]: r["Tagtypname"] for r in read(tagtyp_p)}
    names = {r["Haltestellen_Id"]: r["Haltestellenlangname"] for r in read(halt_p)}
    rows, trips = build_table(read(reisende_p), tagtyp, names)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_table(rows, out)
    print("rows:", len(rows), "weekday trips:", len(trips), "output:", out)
    for l in LINES:
        n_rows = sum(1 for r in rows if r[0] == l)
        m, n = mean_peak_per_trip(trips, l)
        print("line %s: %d rows, %d trips, mean peak load per trip %s" % (l, n_rows, n, "%.1f" % m if m is not None else "-"))


if __name__ == "__main__":
    main()
