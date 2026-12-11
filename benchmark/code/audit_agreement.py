"""Agreement between the first coding (bib_sources/audit.json) and the blind second coding
(bib_sources/audit_recode.json) of the 14-paper audit: percent agreement and Cohen's kappa per field,
plus a list of disagreements for adjudication by an author.

Usage: python -I audit_agreement.py  -> bib_sources/audit_agreement.json, bib_sources/audit_disagreements.csv
"""
import json, csv
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "bib_sources"
a = {p["key"]: p for p in json.load(open(SRC / "audit.json", encoding="utf-8"))["papers"]}
b = {p["key"]: p for p in json.load(open(SRC / "audit_recode.json", encoding="utf-8"))["papers"]}


def norm(field, v):
    v = str(v).strip().lower()
    if field == "horizon":
        return "yes" if v.startswith("yes") or (v[:1].isdigit()) else "no"
    if field == "stat_test":
        return "yes" if v.startswith("yes") else "no"
    if field == "code_or_data_available":
        return v.split()[0].strip(" (,;")
    if field == "decomposition":
        for k in ("whole", "none", "unclear", "training"):
            if v.startswith(k):
                return k
    return v.split()[0].strip(" (,;:")


def first_horizon(p):
    h = str(p.get("horizon", "")).lower()
    return "no" if h.startswith("unclear") or h.startswith("n.s") or "not stated" in h else "yes"


def kappa(x, y):
    cats = sorted(set(x) | set(y))
    n = len(x)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


FIELDS = ["horizon", "persistence_baseline", "error_units", "stat_test", "decomposition", "code_or_data_available"]
keys = sorted(a)
out, dis = {}, []
for f in FIELDS:
    x = [first_horizon(a[k]) if f == "horizon" else norm(f, a[k][f]) for k in keys]
    y = [norm("horizon", b[k]["horizon_explicit"]) if f == "horizon" else norm(f, b[k][f]) for k in keys]
    po, kp = kappa(x, y)
    out[f] = {"agreement": round(po, 3), "kappa": round(kp, 3), "n": len(keys)}
    for k, i, j in zip(keys, x, y):
        if i != j:
            dis.append({"key": k, "field": f, "first": i, "second": j,
                        "first_raw": str(a[k].get(f, a[k].get("horizon")))[:200],
                        "second_raw": str(b[k].get(f, b[k].get("horizon_explicit")))[:200]})
out["overall_agreement"] = round(sum(v["agreement"] for v in out.values()) / len(FIELDS), 3)
json.dump(out, open(SRC / "audit_agreement.json", "w"), indent=2)
with open(SRC / "audit_disagreements.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["key", "field", "first", "second", "first_raw", "second_raw"])
    w.writeheader()
    w.writerows(dis)
print(json.dumps(out, indent=2))
for d in dis:
    print(d["key"], d["field"], d["first"], "->", d["second"])
