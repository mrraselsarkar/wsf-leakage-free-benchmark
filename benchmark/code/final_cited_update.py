"""Final editorial check (2026-12-14): recount the overlap between the reference list and the systematic map after
six works were cited in later revisions. Same logic as the reference block of prisma_analyse.py, applied to the
released screening decisions, so the screening agents' raw output and the abstracts are not needed.
CPU only (JSON and regex bookkeeping, no array work).

Inputs : Manuscript_revised.bbl, ref-revised.bib, bib_sources/prisma_screening_decisions.json,
         benchmark/results/prisma_summary.json
Output : benchmark/results/prisma_summary.json (reference keys alone are rewritten; every other key is kept)
Usage  : python -I final_cited_update.py
"""
import collections, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmark" / "results"
S = json.loads((RES / "prisma_summary.json").read_text(encoding="utf-8"))
rows = json.loads((ROOT / "bib_sources" / "prisma_screening_decisions.json").read_text(encoding="utf-8"))
inc = [x for x in rows if x["decision"] == "include"]

bbl = (ROOT / "Manuscript_revised.bbl").read_text(encoding="utf-8")
cited = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
bib = (ROOT / "ref-revised.bib").read_text(encoding="utf-8").replace("\r\n", "\n")
dois, kind_of = {}, {}
for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib, re.S):
    key, body, etype = m.group(2), m.group(3), m.group(1).lower()
    dm = re.search(r"\bdoi\s*=\s*[{\"]([^}\"]+)", body, re.I)
    if dm:
        dois[key] = dm.group(1).strip().lower()
    study = etype in ("article", "inproceedings", "incollection") or (etype == "misc" and re.search(r"arxiv", body, re.I))
    kind_of[key] = "citation_searching" if study else "organizations_websites"
inc_doi = {x["doi"].lower().replace("https://doi.org/", ""): x for x in inc if x.get("doi")}
all_doi = {x["doi"].lower().replace("https://doi.org/", "") for x in rows if x.get("doi")}
in_map = [k for k in cited if dois.get(k) in inc_doi]
before = {k: S.get(k) for k in ("references_cited", "references_in_map", "references_other_methods",
                                "references_other_methods_split")}
S["references_cited"] = len(cited)
S["references_in_map"] = len(in_map)
S["references_in_map_keys"] = in_map
S["references_screened_not_in_map"] = [k for k in cited if dois.get(k) in all_doi and dois.get(k) not in inc_doi]
S["references_other_methods"] = len(cited) - len(in_map)
S["references_other_methods_split"] = dict(collections.Counter(
    kind_of.get(k, "organizations_websites") for k in cited if k not in in_map))
S["references_organizations_keys"] = [k for k in cited if k not in in_map
                                      and kind_of.get(k) == "organizations_websites"]
(RES / "prisma_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
print("before", json.dumps(before))
print("after ", json.dumps({k: S[k] for k in before}))
print("screened but not in map:", S["references_screened_not_in_map"])
print("organizations:", S["references_organizations_keys"])
