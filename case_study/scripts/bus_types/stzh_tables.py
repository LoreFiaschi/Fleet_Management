"""Print the stzh-datatable tables and headings of a stadt-zuerich.ch page. Usage: python -I stzh_tables.py <in.html>"""
import html
import json
import re
import sys

src = sys.argv[1]
with open(src, encoding="utf-8") as f:
    text = f.read()
sys.stdout.reconfigure(encoding="utf-8")
for m in re.finditer(r'<meta[^>]+(?:last-modified|modified|date)[^>]*>', text, re.I):
    print("META", m.group(0))
pat = re.compile(r'<stzh-heading[^>]*>(.*?)</stzh-heading>|<stzh-datatable columns="([^"]*)" rows="([^"]*)"|<p>(.*?)</p>', re.S)
for m in pat.finditer(text):
    if m.group(1) is not None:
        print("\n## " + html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip())
    elif m.group(2) is not None:
        cols = json.loads(html.unescape(m.group(2)))
        rows = json.loads(html.unescape(m.group(3)))
        keys = [c["key"] for c in cols]
        print(" | ".join(c["text"] for c in cols))
        for r in rows:
            cells = [re.sub(r"<[^>]+>", "", html.unescape(str(r.get(k, "")))) for k in keys]
            print(" | ".join(c.strip() for c in cells))
    else:
        t = html.unescape(re.sub(r"<[^>]+>", "", m.group(4))).strip()
        if t:
            print("P: " + t)
