"""Round 3: read Supplementary_Data.xlsx (new and the pre-round copy) with zipfile + XML and compare with the CSV files.
CPU bookkeeping only. Usage: python -I benchmark/code/r3rev_check_xlsx.py <old.xlsx>"""
import csv, re, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read(path):
    z = zipfile.ZipFile(path)
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    names = [s.get("name") for s in wb.find("m:sheets", NS)]
    sst = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            sst.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    out = {}
    for i, n in enumerate(names):
        rows = []
        for r in ET.fromstring(z.read(f"xl/worksheets/sheet{i + 1}.xml")).find("m:sheetData", NS):
            vals = {}
            for c in r:
                ci = sum((ord(ch) - 64) * 26 ** k for k, ch in enumerate(reversed(re.match("[A-Z]+", c.get("r")).group()))) - 1
                t = c.get("t")
                if t == "inlineStr":
                    v = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
                else:
                    e = c.find("m:v", NS)
                    v = None if e is None else (sst[int(e.text)] if t == "s" else e.text)
                vals[ci] = v
            rows.append([vals.get(k) for k in range(max(vals) + 1)] if vals else [])
        out[n] = rows
    return out


new = read(ROOT / "Supplementary_Data" / "Supplementary_Data.xlsx")
old = read(Path(sys.argv[1]))
print("new sheets:", list(new))
print("old sheets:", list(old))
print("sheets only in new:", [s for s in new if s not in old], "| only in old:", [s for s in old if s not in new])
for s in new:
    nrows = len(new[s]) - 1
    if s in ("contents", "column_dictionary"):
        print(s, "rows new", nrows, "old", len(old.get(s, [])) - 1)
        continue
    with open(ROOT / "Supplementary_Data" / f"{s}.csv", encoding="utf-8") as f:
        csvrows = list(csv.reader(f))
    same_header = new[s][0] == csvrows[0]
    ok_vals = 0
    for r, cr in zip(new[s][1:], csvrows[1:]):
        for a, b in zip(r + [None] * (len(cr) - len(r)), cr):
            if (a is None and b == "") or (a is not None and b != "" and (a == b or abs(float(a) - float(b)) < 1e-9 if re.match(r"^-?[\d.eE+-]+$", b) else a == b)) or (b in ("True", "False") and a == ("1" if b == "True" else "0")):
                ok_vals += 1
    total = (len(csvrows) - 1) * len(csvrows[0])
    print(s, "rows new", nrows, "csv", len(csvrows) - 1, "old", (len(old[s]) - 1) if s in old else None,
          "header ok", same_header, "cells matching csv", ok_vals, "of", total)
