"""R1.2 (item D): classify the 148 cited works against the map. CPU only (JSON/regex bookkeeping, one set of
Crossref lookups in r1rev_cited_crossref.py). Writes benchmark/results/r1rev/cited_works_raw.json (key, title,
year, type, venue, doi, in_map by DOI, title match against identified / screened / included / removed lists)."""
import json, re, difflib, unicodedata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
bbl = (ROOT / "Manuscript_revised.bbl").read_text(encoding="utf-8")
cited = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
bib = (ROOT / "ref-revised.bib").read_text(encoding="utf-8")
ent = {}
for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib, re.S):
    ent[m.group(2)] = (m.group(1).lower(), m.group(3))
def fld(body, name):
    m = re.search(r"\b" + name + r"\s*=\s*(\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}|\"([^\"]*)\"|(\d+))", body, re.I | re.S)
    if not m: return ""
    return re.sub(r"\s+", " ", (m.group(2) or m.group(3) or m.group(4) or "")).strip()
def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()); s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\\[a-z]+|[{}$\\]", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()
S = json.loads((ROOT / "benchmark/results/prisma_summary.json").read_text(encoding="utf-8"))
dec = json.loads((ROOT / "bib_sources/prisma_screening_decisions.json").read_text(encoding="utf-8"))
allrec = json.loads((ROOT / "bib_sources/prisma_search_openalex.json").read_text(encoding="utf-8"))["records"]
inp = json.loads((ROOT / "bib_sources/prisma_screening_input.json").read_text(encoding="utf-8"))
rem = {}
for why, lst in inp["removed"].items():
    for r in lst: rem[r["id"]] = why
def dn(d): return (d or "").lower().replace("https://doi.org/", "").strip()
inc_doi = {dn(x["doi"]) for x in dec if x["decision"] == "include" and x.get("doi")}
scr_doi = {dn(x["doi"]) for x in dec if x.get("doi")}
id_doi = {dn(r["doi"]): r for r in allrec if r.get("doi")}
idx = {"identified": [(norm(r["title"] or ""), r["id"]) for r in allrec]}
dec_by_id = {x["id"]: x for x in dec}
def best(t):
    nt = norm(t); bestr = (0, None)
    for nr, i in idx["identified"]:
        if nr == nt: return 1.0, i
    for nr, i in idx["identified"]:
        if abs(len(nr) - len(nt)) < 0.3 * len(nt) + 5:
            q = difflib.SequenceMatcher(None, nt, nr).ratio()
            if q > bestr[0]: bestr = (q, i)
    return bestr
out = []
for k in cited:
    et, body = ent[k]
    t = fld(body, "title"); doi = fld(body, "doi").lower()
    row = {"key": k, "etype": et, "title": t, "year": fld(body, "year"), "venue": fld(body, "journal") or fld(body, "booktitle") or fld(body, "howpublished") or fld(body, "publisher"),
           "doi": doi, "in_map_doi": doi in inc_doi, "doi_screened": doi in scr_doi}
    q, i = best(t) if t else (0, None)
    row["title_match"] = round(q, 3); row["title_match_id"] = i
    row["title_match_status"] = (("included" if dec_by_id.get(i, {}).get("decision") == "include" else "excluded" if i in dec_by_id else "removed:" + rem.get(i, "?")) if q >= 0.9 else "")
    row["doi_identified"] = doi in id_doi
    out.append(row)
(ROOT / "benchmark/results/r1rev/cited_works_raw.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(len(out), sum(r["in_map_doi"] for r in out), sum(r["doi_identified"] for r in out), sum(bool(r["title_match_status"]) for r in out))
print([ (r["key"], r["title_match_status"]) for r in out if r["title_match_status"] and not r["in_map_doi"]])
print(sum(1 for r in out if not r["doi"]), "without doi")
