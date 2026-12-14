"""Table of weekday loads per stop and hour (case_study/scripts/loads/stop_hour_loads.py), on a synthetic sample."""
import csv
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "case_study", "scripts", "loads", "stop_hour_loads.py")

HEADER = ["Tagtyp_Id", "Linien_Id", "Linienname", "Plan_Fahrt_Id", "Richtung", "Sequenz", "Haltestellen_Id",
          "Nach_Hst_Id", "FZ_AB", "Anzahl_Messungen", "Einsteiger", "Aussteiger", "Besetzung", "Tage_DTV"]


def load_module():
    spec = importlib.util.spec_from_file_location("stop_hour_loads", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(tag, line, trip, dirn, seq, hid, nxt, t, load):
    return dict(zip(HEADER, [tag, "1", line, trip, dirn, seq, hid, nxt, t, "5", "0", "0", load, "100"]))


def test_stop_hour_table(tmp_path):
    m = load_module()
    tagtyp = {"1": "14-A-25", "2": "66-A-25"}   # weekday, Saturday
    names = {"10": "Alpha", "11": "Beta", "12": "Gamma"}
    reisende = [
        # trip 1: line 83, direction 1, leaves its first stop at 07:50
        row("1", "83", "1001", "1", "1", "10", "11", "07:50:00", "10"),
        row("1", "83", "1001", "1", "2", "11", "12", "07:55:00", "30"),
        row("1", "83", "1001", "1", "3", "12", "", "08:01:00", ""),
        # trip 2: same line and direction, leaves at 07:10 (same hour), loads 20 and 40
        row("1", "83", "1002", "1", "1", "10", "11", "07:10:00", "20"),
        row("1", "83", "1002", "1", "2", "11", "12", "07:15:00", "40"),
        # trip 3: leaves at 24:05, after midnight; stop 10 at two positions of the same direction
        row("1", "83", "1003", "1", "1", "10", "10", "24:05:00", "6"),
        row("1", "83", "1003", "1", "2", "10", "", "24:10:00", "8"),
        # Saturday trip and a line outside the eight lines: ignored
        row("2", "83", "1004", "1", "1", "10", "", "07:10:00", "99"),
        row("1", "12", "1005", "1", "1", "10", "", "07:10:00", "99"),
    ]
    rows, trips = m.build_table(reisende, tagtyp, names)
    assert len(trips) == 3
    assert rows == [
        ["83", "1", 1, "Alpha", 7, 2, "15.0000"],
        ["83", "1", 1, "Alpha", 24, 1, "6.0000"],
        ["83", "1", 2, "Alpha", 24, 1, "8.0000"],
        ["83", "1", 2, "Beta", 7, 2, "35.0000"],
    ]
    # the last row of trip 1 has no Besetzung: it adds no row; peaks per trip are 30, 40 and 8
    mean, n = m.mean_peak_per_trip(trips, "83")
    assert n == 3 and abs(mean - 26.0) < 1e-9
    out = tmp_path / "t.csv"
    m.write_table(rows, str(out))
    with open(out, encoding="utf-8", newline="") as f:
        read = list(csv.reader(f))
    assert read[0] == m.COLUMNS and len(read) == 5
