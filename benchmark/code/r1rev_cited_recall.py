"""R1.2 (item D): recall of the map's search estimated on the works cited in the review (148 at round 1, 154 at the final check).
CPU only (bookkeeping and a Wilson interval; no array work).
Inputs : benchmark/results/r1rev/cited_works_raw.json (r1rev_cited_works.py), cited_crossref.json (r1rev_cited_crossref.py)
Judgement of eligibility is by the author-analyst from the bibliography title, venue and Crossref abstract (where one is
deposited); it is recorded in the dictionaries below so that it can be audited and changed.
Outputs: benchmark/results/r1rev/cited_works_recall.csv, cited_works_recall.json
"""
import csv, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmark" / "results" / "r1rev"
raw = json.loads((OUT / "cited_works_raw.json").read_text(encoding="utf-8"))

ELIGIBLE_MISSED = {
    "valldecabres2018very": "forecasts wind speed 5 min ahead from scanning lidar (Crossref abstract); title says 'near-coastal flow', no 'wind speed'",
    "azizezzat2019spatiotemporal": "forecasts wind speed (predictand named in abstract); title says 'wind forecast', no 'wind speed'",
    "browell2018improved": "very short-term wind speed forecasting at several sites (abstract); title says 'wind forecasting', no 'wind speed'",
    "hering2010powering": "space-time wind speed forecasting (2010; judged from title and venue, no deposited abstract); title says 'wind forecasting'",
    "qian2019decomposition": "review of decomposition hybrids for wind energy (speed and power) forecasting; judged from title and venue; title says 'wind energy forecasting'",
}
BORDERLINE = {
    "schulz2022gusts": "post-processing of wind gust forecasts (gust is a wind speed maximum); title has no 'wind speed'",
    "olson2019wfip2": "NWP model development for wind energy forecasting (hub-height wind); no speed forecast study as such",
    "shaw2019wfip2": "project overview, mesoscale model improvement for wind forecasts; no speed forecast study as such",
    "pinson2013wind": "overview of wind energy forecasting challenges (mostly power); title has no 'wind speed'",
}
WIND_POWER = ("hanifi2020critical tawn2022vst tuncar2024review manzano2025windreview foley2012current gallego2015ramp "
              "theuer2020minutescale dowell2016veryshortterm pinson2012veryshortterm ziel2016forecasting zhao2018correlationconstrained "
              "chen2014wind windfm2025 sweeney2020future hong2020energyforecasting ferdaus2026foundation ferdaus2026multimodal "
              "valueoriented messner2020evaluation zhang2014review zater2026tsfm kath2021conformal bessa2017uncertainty "
              "kaljevic2026covariate kaas2026peak giebel2011state zhou2024sdwpf effenberger2022collection huang2026tyanwp").split()
ORG = "gwec2026 ecmwf2025aifsens plumley2022kelmarsh ndbc44025 jager1996m2 iea2023recommended openmeteo2023 iec2017powercurve".split()


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


rows = []
for r in raw:
    k, y = r["key"], int(r["year"] or 0)
    if r["in_map_doi"]:
        el, why = "yes", "in map (DOI found among the included records)"
    elif k in ELIGIBLE_MISSED:
        el, why = "yes", "MISSED: not among the 4,475 identified records (title lacks the query words); " + ELIGIBLE_MISSED[k]
    elif k in BORDERLINE:
        el, why = "borderline", "not identified (title lacks the query words); " + BORDERLINE[k]
    elif k in ORG:
        el, why = "no", "dataset, report, standard or website of an organization"
    elif y < 2010:
        el, why = "no", "published " + str(y) + " (before the 2010-2026 window)" + ("; would be an eligible wind speed forecasting review otherwise" if k in ("lei2009review", "wu2007literature") else "")
    elif k in WIND_POWER:
        el, why = "no", "wind or energy power forecasting, review or dataset without a wind speed forecast, or not wind-specific"
    else:
        el, why = "no", "not a wind speed forecasting study (general method, weather model, statistics or data reference)"
    rows.append({"key": k, "title": r["title"], "year": r["year"], "in_map": "yes" if r["in_map_doi"] else "no", "eligible": el, "reason": why,
                 "identified_by_doi": r["doi_identified"], "title_match_in_identified": r["title_match_status"] or ""})
with open(OUT / "cited_works_recall.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
inmap = sum(r["in_map"] == "yes" for r in rows)
elig_out = sum(r["eligible"] == "yes" and r["in_map"] == "no" for r in rows)
bord = sum(r["eligible"] == "borderline" for r in rows)
res = {"cited": len(rows), "in_map": inmap, "other_methods": len(rows) - inmap,
       "eligible_in_map": inmap, "eligible_not_in_map": elig_out, "borderline_not_in_map": bord,
       "recall_pct": round(100 * inmap / (inmap + elig_out), 1), "recall_wilson95": wilson(inmap, inmap + elig_out),
       "recall_if_borderline_eligible_pct": round(100 * inmap / (inmap + elig_out + bord), 1),
       "recall_if_borderline_wilson95": wilson(inmap, inmap + elig_out + bord),
       "pre2010_would_be_eligible": ["lei2009review", "wu2007literature"],
       "missed_keys": sorted(ELIGIBLE_MISSED), "borderline_keys": sorted(BORDERLINE),
       "cited_found_by_doi_among_identified": sum(r["identified_by_doi"] for r in rows),
       "cited_with_title_match_in_identified_but_not_map": sum(1 for r in rows if r["title_match_in_identified"] and r["in_map"] == "no")}
(OUT / "cited_works_recall.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
