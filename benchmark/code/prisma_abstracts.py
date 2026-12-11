"""Fill missing abstracts of the records to be screened, from Semantic Scholar and then Crossref (by DOI).

The abstracts of these two services may be under copyright, so they are cached outside the released data.
Usage: python -I prisma_abstracts.py <cache.json>
"""
import json, re, sys, time, html, urllib.error, urllib.parse, urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "bib_sources"
UA = {"User-Agent": "generic-research-client/1.0", "Content-Type": "application/json"}
cache_path = Path(sys.argv[1])
cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

recs = json.loads((SRC / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]
todo = [r for r in recs if not r["abstract"] and r.get("doi") and r["id"] not in cache]
print("missing abstracts with DOI:", len(todo))


def doi(r):
    return r["doi"].replace("https://doi.org/", "")


def request(url, data=None, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(int(e.headers.get("Retry-After") or 0) or 5 * (k + 1))
                continue
            raise
        except urllib.error.URLError:
            time.sleep(5 * (k + 1))
    return None


# 1) Semantic Scholar batch endpoint, 400 DOIs per request
for i in range(0, len(todo), 400):
    chunk = todo[i:i + 400]
    res = request("https://api.semanticscholar.org/graph/v1/paper/batch?fields=abstract",
                  json.dumps({"ids": ["DOI:" + doi(r) for r in chunk]}).encode())
    got = 0
    for r, p in zip(chunk, res or []):
        if p and p.get("abstract"):
            cache[r["id"]] = {"source": "semantic_scholar", "abstract": p["abstract"]}
            got += 1
    print(f"S2 {i}: {got} of {len(chunk)}")
    time.sleep(3)
cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

# 2) Crossref for the rest; Elsevier (prefix 10.1016) deposits no abstracts there, so its DOIs are skipped
rest = [r for r in todo if r["id"] not in cache and not doi(r).startswith("10.1016/")]
print("Crossref lookups:", len(rest))
for n, r in enumerate(rest):
    res = request("https://api.crossref.org/works/" + urllib.parse.quote(doi(r)))
    ab = ((res or {}).get("message") or {}).get("abstract")
    if ab:
        ab = html.unescape(re.sub(r"<[^>]+>", " ", ab))
        ab = re.sub(r"\s+", " ", ab).strip()
        ab = re.sub(r"^(Abstract|ABSTRACT)\s*", "", ab)
        if len(ab.split()) >= 25:
            cache[r["id"]] = {"source": "crossref", "abstract": ab}
    if n % 100 == 0:
        print("crossref", n, "cached", len(cache))
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
print("abstracts added:", len(cache))
