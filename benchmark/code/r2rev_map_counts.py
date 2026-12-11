"""Round 2, item AS: traceable counts for the systematic map (Sec. 3) with 95% intervals.
Compute: CPU only; JSON bookkeeping, no model, no GPU.

Inputs  bib_sources/prisma_screening_decisions.json  one row per screened record (3,876)
        benchmark/results/prisma_summary.json         reported kappa and agreement counts of the blind second screening
        benchmark/results/r1rev/abstract_coverage.json  lead-time and persistence shares (Wilson intervals)
        bib_sources/audit.json, audit_recode.json     the two codings of the 14-paper appraisal
Output  benchmark/results/r2rev/map_counts.json

Interval methods
  proportions: Wilson score interval (as in r1rev_abstract_coverage.py).
  kappa of the screening check: the paired decisions of the 300 records are NOT saved in the repository (the second
  pass wrote jsonl files to a scratch folder that is not part of the folder), so only the reported agreement counts and
  kappa are available. The chance agreement pe follows from them, pe = (po - kappa) / (1 - kappa), and two intervals
  are given: (i) kappa +/- 1.96 SE with SE = sqrt(po (1 - po) / (n (1 - pe)^2)) (Cohen's large-sample approximation
  with pe held fixed), (ii) the Wilson interval of po mapped through (po - pe) / (1 - pe) (pe held fixed). Both ignore
  the sampling variability of pe and are approximate.
  appraisal (n = 14): the pairs are saved; Wilson intervals for the agreement and a paper-level percentile bootstrap
  (B = 10000, seed 0) for kappa.
"""
import json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
SRC, RES = ROOT / "bib_sources", ROOT / "benchmark" / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def wilson_frac(k, n, z=1.96):
    a, b = wilson(k, n, z)
    return [a / 100, b / 100]


dec = json.loads((SRC / "prisma_screening_decisions.json").read_text(encoding="utf-8"))
out = {"n_screened": len(dec)}
t = [x for x in dec if x["abstract_source"] == "none"]
a = [x for x in dec if x["abstract_source"] != "none"]
inc = lambda L: sum(x["decision"] == "include" for x in L)
out["title_only"] = {"screened": len(t), "included": inc(t), "rate_pct": round(100 * inc(t) / len(t), 1),
                     "rate_ci95_wilson_pct": wilson(inc(t), len(t))}
out["with_abstract"] = {"screened": len(a), "included": inc(a), "rate_pct": round(100 * inc(a) / len(a), 1),
                        "rate_ci95_wilson_pct": wilson(inc(a), len(a))}
prim = [x for x in dec if x["decision"] == "include" and x["kind"] == "primary"]
out["included_total"] = inc(dec)
out["included_by_kind"] = dict(Counter(x["kind"] for x in dec if x["decision"] == "include"))
out["primary_total"] = len(prim)
out["primary_without_abstract"] = sum(x["abstract_source"] == "none" for x in prim)
out["primary_with_abstract"] = sum(x["abstract_source"] != "none" for x in prim)
w = [x for x in prim if x["abstract_source"] != "none"]
tl = sum(x["horizon"] == "time" for x in w)
ps = sum(x["families"]["persistence"] for x in w)
out["lead_time_share"] = {"k": tl, "n": len(w), "pct": round(100 * tl / len(w), 1), "ci95_wilson_pct": wilson(tl, len(w))}
out["persistence_share"] = {"k": ps, "n": len(w), "pct": round(100 * ps / len(w), 1), "ci95_wilson_pct": wilson(ps, len(w))}
cov = json.load(open(RES / "r1rev" / "abstract_coverage.json"))["overall"]
out["check_against_abstract_coverage_json"] = {"time_ci": cov["time_ci"], "persistence_ci": cov["persistence_ci"],
                                               "match": cov["time_ci"] == out["lead_time_share"]["ci95_wilson_pct"] and
                                               cov["persistence_ci"] == out["persistence_share"]["ci95_wilson_pct"],
                                               "method": "Wilson score interval (r1rev_abstract_coverage.py: wilson())"}
out["share_denominator_note"] = ("Shares are of primary studies WITH an abstract (n = %d); the 982 primary studies without "
                                 "abstract are outside the denominator." % len(w))

# ---- kappa of the blind second screening (pairs not saved: analytic intervals from the reported counts)
summ = json.load(open(RES / "prisma_summary.json"))["validation"]


def kappa_from_counts(n, agree, kappa):
    po = agree / n
    pe = (po - kappa) / (1 - kappa)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    lo_w, hi_w = wilson_frac(agree, n)
    return {"n": n, "agreements": agree, "po": round(po, 4), "kappa_reported": kappa, "pe_implied": round(pe, 4),
            "kappa_ci95_normal": [round(kappa - 1.96 * se, 3), round(min(1.0, kappa + 1.96 * se), 3)],
            "se": round(se, 4),
            "kappa_ci95_wilson_po": [round((lo_w - pe) / (1 - pe), 3), round((hi_w - pe) / (1 - pe), 3)]}


out["screening_check"] = {
    "pairs_saved": False,
    "note": "paired decisions of the 300 records and 273 horizon statements are not in the repository; intervals are analytic from the reported counts (pe backed out of po and kappa), approximate",
    "decisions": kappa_from_counts(summ["n"], summ["decision_agreement"], summ["decision_kappa"]),
    "horizon_statements": kappa_from_counts(summ["horizon_n"], summ["horizon_agreement"], summ["horizon_kappa"])}

# ---- appraisal, n = 14
import audit_agreement as _aa  # noqa  (re-derives the pairs; writes bib_sources/audit_agreement.json identically)
FIELDS, keys, norm, first_horizon, kappa = _aa.FIELDS, _aa.keys, _aa.norm, _aa.first_horizon, _aa.kappa
A, B = _aa.a, _aa.b
rng = np.random.default_rng(0)
ap = {}
for f in FIELDS:
    x = [first_horizon(A[k]) if f == "horizon" else norm(f, A[k][f]) for k in keys]
    y = [norm("horizon", B[k]["horizon_explicit"]) if f == "horizon" else norm(f, B[k][f]) for k in keys]
    po, kp = kappa(x, y)
    k_ag = sum(i == j for i, j in zip(x, y))
    bs, degenerate = [], 0
    for _ in range(10000):
        idx = rng.integers(0, len(x), len(x))
        xb, yb = [x[i] for i in idx], [y[i] for i in idx]
        if len(set(xb) | set(yb)) < 2:
            degenerate += 1          # one category only: kappa undefined
            continue
        bs.append(kappa(xb, yb)[1])
    bs = np.array(bs)
    ap[f] = {"agreements": k_ag, "n": len(x), "agreement": round(po, 3),
             "agreement_ci95_wilson": [round(v, 3) for v in wilson_frac(k_ag, len(x))],
             "kappa": round(kp, 3),
             "kappa_boot_ci95": [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)] if len(bs) else None,
             "boot_degenerate_share": round(degenerate / 10000, 3),
             "categories": sorted(set(x) | set(y))}
tot = sum(v["agreements"] for v in ap.values())
ap_all = {"agreements": tot, "n": 14 * len(FIELDS), "agreement": round(tot / (14 * len(FIELDS)), 3),
          "agreement_ci95_wilson_ignoring_clustering": [round(v, 3) for v in wilson_frac(tot, 14 * len(FIELDS))]}
out["appraisal_n14"] = {"per_property": ap, "overall": ap_all,
    "verdict": "Per-property intervals at n = 14 are very wide (Wilson for 14/14 is about [0.78, 1.00]; the kappa bootstrap is unstable when one category dominates); report agreement counts, not kappa intervals, and state that kappa at n = 14 is descriptive. The overall 81/84 interval treats the six properties as independent and ignores clustering within papers."}
(RES / "r2rev").mkdir(exist_ok=True)
(RES / "r2rev" / "map_counts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
