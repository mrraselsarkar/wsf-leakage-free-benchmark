"""Title-and-abstract screen of the two audit samples (open-access sample and top-journal sample).

For the 50 most-cited records of each OpenAlex query, flags whether the title or abstract names a
signal decomposition, a metaheuristic optimiser or a persistence/naive reference. Abstracts are
rebuilt from OpenAlex inverted indexes. Records without an abstract are screened on the title alone.

Usage: python -I audit_abstracts.py -> bib_sources/audit_abstract_screen.json
"""
import json, re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "bib_sources"
DECOMP = re.compile(r"\b(c?eemdan|iceemdan|eemd|emd|vmd|svmd|wavelet|empirical mode|variational mode|"
                    r"singular spectrum|decompos\w*)\b", re.I)
META = re.compile(r"(metaheuristic|meta-heuristic|swarm|genetic algorithm|grey wolf|gray wolf|whale optimi|"
                  r"sparrow|dragonfly|particle swarm|\bpso\b|\bgwo\b|\bwoa\b|bat algorithm|firefly|cuckoo|"
                  r"harris hawk|dung beetle|salp|chimp|sine cosine|differential evolution|marine predator|"
                  r"slime mould|arithmetic optimi|aquila|dipper throated|crow search|moth|optimi[sz]ation algorithm|"
                  r"optimi[sz]er\b|evolutionary algorithm|bio-inspired|nature-inspired)", re.I)
PERS = re.compile(r"\b(persistence|naive|naïve)\b", re.I)


def abstract(r):
    inv = r.get("abstract_inverted_index") or {}
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def screen(records, n=50):
    out = []
    for r in records[:n]:
        text = (r.get("title") or "") + " " + abstract(r)
        out.append({"doi": r.get("doi"), "title": r.get("title"), "cited_by": r.get("cited_by_count"),
                    "has_abstract": bool(r.get("abstract_inverted_index")),
                    "decomposition": bool(DECOMP.search(text)), "metaheuristic": bool(META.search(text)),
                    "persistence": bool(PERS.search(text))})
    k = len(out)
    summ = {f: sum(x[f] for x in out) for f in ("decomposition", "metaheuristic", "persistence", "has_abstract")}
    summ["n"] = k
    return summ, out


# publication years 2023-2026, queried on 2 December 2026 (the 2023-2025 responses of 24-25 November stay alongside)
oa = json.load(open(SRC / "audit_openalex_response_2023_2026.json", encoding="utf-8"))["results"]
tj = json.load(open(SRC / "audit_top_openalex_response_2023_2026.json", encoding="utf-8"))["works_query"]
tj = [r for page in tj.values() for r in page["response"]["results"]]
res = {}
for name, recs in (("open_access_sample", oa), ("top_journal_sample", tj)):
    s, rows = screen(recs)
    res[name] = {"summary": s, "records": rows}
    print(name, s)
json.dump(res, open(SRC / "audit_abstract_screen.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
