"""Identification and removal before screening for the PRISMA flow diagram (Fig. 1).

Reads bib_sources/prisma_search_openalex.json (from prisma_search.py) and
 1. assigns each record to one publisher library by the host organization of its primary source,
 2. removes, in this order, records of an ineligible document type, records not in English and duplicates,
 3. writes the records left for screening to bib_sources/prisma_screening_input.json.

Usage: python -I prisma_prepare.py
"""
import json, re, collections
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "bib_sources"
KEEP_TYPES = {"article", "conference-paper", "review", "preprint", "book-chapter"}

# library groups, matched against the host organization and its parents (first match wins)
LIBRARIES = [
    ("Elsevier", ["Elsevier BV"]),
    ("IEEE", ["Institute of Electrical and Electronics Engineers"]),
    ("Springer Nature", ["Springer Nature", "Springer Science+Business Media"]),
    ("MDPI", ["Multidisciplinary Digital Publishing Institute"]),
    ("Wiley", ["Wiley"]),
    ("Taylor & Francis", ["Informa", "Taylor & Francis"]),
    ("SAGE", ["SAGE Publishing"]),
    ("IOP Publishing", ["IOP Publishing", "Institute of Physics"]),
    ("AIP Publishing", ["American Institute of Physics"]),
    ("IET", ["Institution of Engineering and Technology"]),
    ("ACM", ["Association for Computing Machinery"]),
]


def library(r):
    s = (r.get("primary_location") or {}).get("source") or {}
    if s.get("type") == "repository":
        return "Repositories and preprint servers"
    names = set(s.get("host_organization_lineage_names") or []) | {s.get("host_organization_name")}
    for lib, keys in LIBRARIES:
        if names & set(keys):
            return lib
    if not s:
        return "Source not recorded"
    return "Other publishers"


def abstract(r):
    inv = r.get("abstract_inverted_index") or {}
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def quality(r):
    """Preference when duplicates collide: published version, then abstract, then citations."""
    return (r["type"] != "preprint", library(r) != "Repositories and preprint servers",
            bool(r.get("abstract_inverted_index")), r.get("cited_by_count") or 0)


def main():
    D = json.loads((SRC / "prisma_search_openalex.json").read_text(encoding="utf-8"))
    R = D["records"]
    ident = collections.Counter(library(r) for r in R)

    removed = {"ineligible_type": [], "not_english": [], "duplicate": []}
    left = []
    for r in R:
        if r["type"] not in KEEP_TYPES or r.get("is_retracted"):
            removed["ineligible_type"].append({"id": r["id"], "type": r["type"], "title": r.get("title")})
        elif r.get("language") not in ("en", None):
            removed["not_english"].append({"id": r["id"], "language": r.get("language"), "title": r.get("title")})
        else:
            left.append(r)

    # duplicates: same DOI, or same normalized title (titles under six words must also share the year)
    groups = collections.defaultdict(list)
    for r in left:
        t = norm_title(r.get("title"))
        key = ("t", t) if len(t.split()) >= 6 else ("t", t, r.get("publication_year"))
        groups[key].append(r)
    by_doi = collections.defaultdict(list)
    for r in left:
        if r.get("doi"):
            by_doi[r["doi"].lower()].append(r)
    parent = {r["id"]: r["id"] for r in left}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in list(groups.values()) + list(by_doi.values()):
        for r in g[1:]:
            parent[find(r["id"])] = find(g[0]["id"])
    clusters = collections.defaultdict(list)
    for r in left:
        clusters[find(r["id"])].append(r)
    screen = []
    for c in clusters.values():
        c.sort(key=quality, reverse=True)
        screen.append(c[0])
        for r in c[1:]:
            removed["duplicate"].append({"id": r["id"], "kept": c[0]["id"], "title": r.get("title")})

    screen.sort(key=lambda r: r["id"])
    out = [{"id": r["id"], "doi": r.get("doi"), "title": r.get("title"), "year": r.get("publication_year"),
            "type": r["type"], "library": library(r),
            "venue": ((r.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "cited_by": r.get("cited_by_count"), "abstract": abstract(r)} for r in screen]
    summary = {
        "query_date": D["query_date"], "query_filter": D["query_filter"],
        "identified": len(R), "identified_by_library": dict(ident.most_common()),
        "removed_ineligible_type": len(removed["ineligible_type"]),
        "removed_ineligible_type_by_type": dict(collections.Counter(x["type"] for x in removed["ineligible_type"]).most_common()),
        "removed_not_english": len(removed["not_english"]),
        "removed_duplicates": len(removed["duplicate"]),
        "screened": len(out),
        "screened_by_library": dict(collections.Counter(x["library"] for x in out).most_common()),
        "screened_without_abstract": sum(1 for x in out if not x["abstract"]),
    }
    (SRC / "prisma_screening_input.json").write_text(json.dumps(
        {"summary": summary, "removed": removed, "records": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    noabs = collections.Counter(x["library"] for x in out if not x["abstract"])
    print("without abstract by library:", dict(noabs.most_common()))


if __name__ == "__main__":
    main()
