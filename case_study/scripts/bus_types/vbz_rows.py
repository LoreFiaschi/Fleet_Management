"""Count the register rows of the three VBZ types in the city of Zurich (postcode 80..).
Usage: python -I vbz_rows.py <best_ebus_rows.tsv>"""
import csv
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
groups = {
    "HESS BT-N1D (ZH 80..)": lambda r: r["Marke"] == "HESS" and "N1D" in r["Marke_und_Typ"] and "BX" not in r["Marke_und_Typ"],
    "MAN 12C (ZH 80..)": lambda r: r["Marke"] == "MAN" and "12C" in r["Marke_und_Typ"],
    "MAN 18C (ZH 80..)": lambda r: r["Marke"] == "MAN" and "18C" in r["Marke_und_Typ"],
}
with open(sys.argv[1], encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
for name, test in groups.items():
    sel = [r for r in rows if test(r) and r["PLZ"] == "80.." and r["Inverkehrsetzung_Kanton"] == "ZH"]
    print(f"== {name}: n = {len(sel)}")
    c = Counter((r["Typengenehmigungs-Nr"], r["Erstinverkehrsetzung_Jahr"], r["Leergewicht"], r["Gesamtgewicht"],
                 r["Leistung"], r["Sitzplätze"], r["Stehplätze"]) for r in sel)
    print("   TG | first reg. | empty kg | gross kg | kW | 'Sitzplätze' | 'Stehplätze' | count")
    for k, v in sorted(c.items()):
        print("   " + " | ".join(k) + f" | {v}")
    others = [r for r in rows if test(r) and not (r["PLZ"] == "80.." and r["Inverkehrsetzung_Kanton"] == "ZH")]
    oc = Counter((r["Inverkehrsetzung_Kanton"], r["PLZ"]) for r in others)
    print("   elsewhere:", sum(oc.values()), dict(oc))
