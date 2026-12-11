"""R1.3 / R1.4 (items E and F): abstract coverage of included primary studies by library and year, and
a sensitivity analysis of the lead-time and persistence shares restricted to libraries with >= 90% coverage.
Pure JSON bookkeeping on the CPU (no array work, no bootstrap), so no CUDA is used.
Input: bib_sources/prisma_screening_decisions.json (after the persistence regex fix).
Also compares persistence flags old (benchmark/results/r1rev/before_regex) vs new.
Output: benchmark/results/r1rev/abstract_coverage.json, abstract_coverage_by_library.csv, _by_year.csv, persistence_changed.csv
"""
import json, csv, math
from pathlib import Path
from collections import Counter, defaultdict
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmark" / "results" / "r1rev"
new = json.loads((ROOT / "bib_sources" / "prisma_screening_decisions.json").read_text(encoding="utf-8"))
old = json.loads((OUT / "before_regex" / "prisma_screening_decisions.json").read_text(encoding="utf-8"))
prim = [x for x in new if x["decision"] == "include" and x["kind"] == "primary"]
oldp = {x["id"]: x for x in old}

def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (round(100*(c-h), 1), round(100*(c+h), 1))

def block(rows):
    n = len(rows); w = [x for x in rows if x["abstract_source"] != "none"]
    t = sum(x["horizon"] == "time" for x in w); p = sum(x["families"]["persistence"] for x in w)
    po = sum(oldp[x["id"]]["families"]["persistence"] for x in w)
    return {"primary": n, "with_abstract": len(w), "coverage_pct": round(100*len(w)/n, 1) if n else None,
            "time_stated": t, "time_pct": round(100*t/len(w), 1) if w else None, "time_ci": wilson(t, len(w)),
            "persistence_new": p, "persistence_new_pct": round(100*p/len(w), 1) if w else None, "persistence_ci": wilson(p, len(w)),
            "persistence_old": po,
            "abstract_openalex": sum(x["abstract_source"] == "openalex" for x in rows),
            "abstract_other": sum(x["abstract_source"] not in ("openalex", "none") for x in rows)}

R = {"overall": block(prim)}
R["abstract_source_counts_primary"] = dict(Counter(x["abstract_source"] for x in prim))
lib = defaultdict(list)
for x in prim: lib[x["library"]].append(x)
R["by_library"] = {k: block(v) for k, v in sorted(lib.items(), key=lambda kv: -len(kv[1]))}
yr = defaultdict(list)
for x in prim: yr[x["year"]].append(x)
R["by_year"] = {str(k): block(v) for k, v in sorted(yr.items())}
hi = [k for k, v in R["by_library"].items() if v["coverage_pct"] >= 90]
R["libraries_ge90"] = hi
R["restricted_ge90"] = block([x for x in prim if x["library"] in hi])
R["excluded_lt90"] = block([x for x in prim if x["library"] not in hi])
# term breakdown among primary with abstract
import re
rx = {"persistence": re.compile(r"persistence", re.I), "naive": re.compile(r"\bnaive\b(?![\s-]+bayes)|naïve(?![\s-]+bayes)", re.I)}
# the text itself is not stored; use flags only
changed = [(x["id"], x["title"], x["year"], x["abstract_source"], oldp[x["id"]]["families"]["persistence"], x["families"]["persistence"])
           for x in new if x["families"]["persistence"] != oldp[x["id"]]["families"]["persistence"]]
R["persistence_changed"] = changed
# by-year stats for restricted set
yrh = defaultdict(list)
for x in prim:
    if x["library"] in hi: yrh[x["year"]].append(x)
R["by_year_restricted_ge90"] = {str(k): block(v) for k, v in sorted(yrh.items())}
(OUT / "abstract_coverage.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
for name, d in (("library", R["by_library"]), ("year", R["by_year"])):
    with open(OUT / f"abstract_coverage_by_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); keys = list(next(iter(d.values())).keys()); w.writerow([name] + keys)
        for k, v in d.items(): w.writerow([k] + [v[q] for q in keys])
with open(OUT / "persistence_changed.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "title", "year", "abstract_source", "old", "new"]); w.writerows(changed)
print(json.dumps({k: R[k] for k in ("overall", "libraries_ge90", "restricted_ge90", "excluded_lt90")}, indent=1))
for k, v in R["by_library"].items(): print(k, v["primary"], v["with_abstract"], v["coverage_pct"], v["time_stated"], v["persistence_new"], v["abstract_openalex"], v["abstract_other"])
for k, v in R["by_year"].items(): print(k, v["primary"], v["with_abstract"], v["coverage_pct"])
