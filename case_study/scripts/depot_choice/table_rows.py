"""LaTeX rows for the table of the eight case-study lines of Hardau.
Usage: python table_rows.py <zurich_city_line_features.csv> <line_increments.csv>"""
import csv
import sys

sys.stdout.reconfigure(encoding="utf-8")
LINES = ["31", "89", "70", "67", "83", "99", "76", "42"]
feat = {r["line"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
inc = {r["line"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")) if r["depot"] == "Hardau"}


def tex(s):
    return s.replace("ü", '\\"u').replace("ö", '\\"o').replace("ä", '\\"a')


tot = [0, 0, 0]
for l in LINES:
    f, i = feat[l], inc[l]
    star0 = "$^{*}$" if "straight" in f["length_source_d0"] else ""
    star1 = "$^{*}$" if "straight" in f["length_source_d1"] else ""
    climb = max(float(f["ascent_m_d0"]), float(f["ascent_m_d1"] or 0))
    nj = [int(float(f[k] or 0)) for k in ("n_j_wd", "n_j_sa", "n_j_su")]
    tot = [a + b for a, b in zip(tot, nj)]
    print(f"% {l}: veh-km wd {f['veh_km_wd']}, sources {f['length_source_d0']} / {f['length_source_d1']}")
    print(f"{l} & {tex(f['terminus_a'])} --\\newline {tex(f['terminus_b'])} & "
          f"{float(f['length_km_d0']):.2f}{star0} / {float(f['length_km_d1']):.2f}{star1} & "
          f"{float(f['stops_per_km']):.2f} & {float(f['mean_speed_kmh']):.1f} & {climb:.0f} & "
          f"{nj[0]} / {nj[1]} / {nj[2]} & {float(f['km_per_vehicle_wd']):.0f} & "
          f"{float(i['bat_day']) * 1e5:.1f} & {float(i['tire_day_mm']):.3f} & {float(i['inv_day']) * 1e4:.2f} \\\\")
print("sum", tot)
