"""Round 3, item AY: persistence and lead-time shares of the systematic map by period, and the 2026 persistence records.
Compute: CPU only; JSON bookkeeping, no model, no GPU.

Inputs  benchmark/results/prisma_summary.json   primary_with_abstract_by_year (n, flag:persistence, horizon:*)
        bib_sources/prisma_screening_decisions.json  rows with year, families, horizon, abstract_source
        bib_sources/prisma_screening_input.json       OpenAlex abstracts (Semantic Scholar / Crossref abstracts live in a
                                                      private cache that is not in the folder)
Definitions (prisma_analyse.py, r2rev_map_counts.py): denominator = primary studies with an abstract;
  persistence = families["persistence"] (regex persistence | naive | naive not followed by Bayes);
  lead time stated = horizon == "time".
Output  benchmark/results/r3rev/map_years.json, map_years_2026_persistence.csv
"""
import csv, json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmark" / "results"
OUT = RES / "r3rev"
OUT.mkdir(exist_ok=True)
PERS_RX = re.compile(r"persistence|\bnaive\b(?![\s-]+bayes)|naïve(?![\s-]+bayes)", re.I)
# Manual judgments after reading the title and the matched sentence of each of the 22 records (round 3).
# genuine = persistence / naive forecast named as baseline, benchmark or result; false / not a baseline = other sense
JUDGE = {
    "W7119909616": "genuine (baseline persistence model)", "W7148251448": "genuine (benchmark persistence)",
    "W7161181179": "genuine (naive persistence baseline)", "W7162322072": "genuine (baseline)",
    "W7162659303": "genuine (must outperform persistence)", "W7163172937": "genuine (compared model)",
    "W7164201396": "unverifiable (abstract only in private cache)", "W7165753304": "genuine (compared with persistence)",
    "W7170065381": "genuine (naive persistence baseline)", "W7202070482": "genuine (persistence-based comparator)",
    "W7202096758": "genuine (naive persistence baseline)", "W7203858725": "genuine (persistence among models)",
    "W7203902174": "genuine (naive persistence model)", "W7207578955": "genuine (simple persistence model)",
    "W7213925691": "not a baseline comparison (delta learning vs latest observation)",
    "W7220952771": "genuine (skill relative to persistence)", "W7222110391": "genuine (persistence benchmarked)",
    "W7223853141": "genuine (persistence forecast baseline)", "W7224183430": "genuine (naive model benchmark)",
    "W7239391330": "false match (temporal persistence = autocorrelation parameter)",
    "W7240105388": "false match (persistence of lagged predictors, autocorrelation sense)",
    "W7249542058": "genuine (persistence forecast result at 24 h)"}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


S = json.loads((RES / "prisma_summary.json").read_text(encoding="utf-8"))["primary_with_abstract_by_year"]


def agg(years):
    n = sum(S[str(y)]["n"] for y in years if str(y) in S)
    ps = sum(S[str(y)].get("flag:persistence", 0) for y in years if str(y) in S)
    tl = sum(S[str(y)].get("horizon:time", 0) for y in years if str(y) in S)
    r = lambda k: {"k": k, "n": n, "pct": round(100 * k / n, 1), "ci95_wilson_pct": wilson(k, n)} if n else None
    return {"persistence": r(ps), "lead_time": r(tl)}


out = {"definition": "primary studies with an abstract; persistence = flag:persistence; lead time = horizon:time",
       "note_2026": "the search ran on 11 December 2026, so 2026 is a partial year"}
out["pooled_2010_2026"] = agg(range(2010, 2027))
out["2010_2022"] = agg(range(2010, 2023))
out["2023_2026"] = agg(range(2023, 2027))
for y in (2023, 2024, 2025, 2026):
    out[str(y)] = agg([y])
out["years_present"] = sorted(S)
pp = out["pooled_2010_2026"]
out["check_pooled"] = {"expected": "94 of 2429 (3.9%), 512 of 2429 (21.1%)",
                       "reproduced": pp["persistence"]["k"] == 94 and pp["persistence"]["n"] == 2429 and pp["lead_time"]["k"] == 512}

# ---- the 2026 persistence records
dec = json.loads((ROOT / "bib_sources" / "prisma_screening_decisions.json").read_text(encoding="utf-8"))
inp = {r["id"]: r for r in json.loads((ROOT / "bib_sources" / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]}
rows = [x for x in dec if x["decision"] == "include" and x["kind"] == "primary" and x["abstract_source"] != "none"
        and x["year"] == 2026 and x["families"]["persistence"]]
out["n_2026_flagged_records"] = len(rows)
csvrows = []
for x in rows:
    ab = inp[x["id"]]["abstract"] or ""
    text = (x["title"] or "") + " " + ab
    m = PERS_RX.search(text)
    ctx = ""
    if m:
        ctx = " ".join(text[:m.start()].split()[-6:] + [m.group(0)] + text[m.end():].split()[:7])
        assert len(ctx.split()) <= 15
    csvrows.append({"id": x["id"], "title": x["title"], "abstract_source": x["abstract_source"],
                    "abstract_in_openalex": bool(ab), "matched_term": m.group(0) if m else "",
                    "matched_phrase": ctx, "judgment": JUDGE[x["id"].split("/")[-1]]})
with open(OUT / "map_years_2026_persistence.csv", "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=list(csvrows[0]))
    wr.writeheader(); wr.writerows(csvrows)
J = [c["judgment"] for c in csvrows]
out["judgment_counts"] = {"genuine": sum(j.startswith("genuine") for j in J),
                          "false_or_not_a_baseline": sum(j.startswith(("false", "not a baseline")) for j in J),
                          "unverifiable": sum(j.startswith("unverifiable") for j in J), "total": len(J)}
out["genuine_share_2026"] = {"k": out["judgment_counts"]["genuine"], "n": out["2026"]["persistence"]["n"],
                             "pct": round(100 * out["judgment_counts"]["genuine"] / out["2026"]["persistence"]["n"], 1)}
out["n_2026_abstract_not_in_openalex"] = sum(not c["abstract_in_openalex"] for c in csvrows)
(OUT / "map_years.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("check_pooled", "n_2026_flagged_records", "judgment_counts", "genuine_share_2026")}, indent=1))
for i, c in enumerate(csvrows):
    print(i, c["judgment"][:25], "|", c["matched_phrase"])
