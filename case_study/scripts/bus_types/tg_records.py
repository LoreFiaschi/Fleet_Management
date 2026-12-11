"""Print every non-empty field of the TG records whose approval number is given.
Usage: python -I tg_records.py <TG-Automobil.txt> <out.txt> 2HB207 2MA386 ..."""
import sys

src, out, wanted = sys.argv[1], sys.argv[2], set(sys.argv[3:])
with open(src, encoding="cp1252", newline="") as f:
    header = f.readline().rstrip("\r\n").split("\t")
    rows = []
    for line in f:
        parts = line.rstrip("\r\n").split("\t")
        if any(p.strip() in wanted for p in parts[:3]):
            rows.append(parts)
with open(out, "w", encoding="utf-8", newline="\n") as g:
    g.write(f"columns: {len(header)}\n")
    for parts in rows:
        g.write("=" * 60 + "\n")
        for h, v in zip(header, parts):
            if v.strip():
                g.write(f"{h}: {v.strip()}\n")
print(len(rows), "records")
