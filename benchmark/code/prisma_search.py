"""Systematic search for the PRISMA flow diagram (Fig. 1).

Queries OpenAlex once for every record whose title names wind speed (or wind velocity) together with a
forecasting term, published 2010-2026, all document types. OpenAlex indexes the libraries of Elsevier
(ScienceDirect), Springer Nature, IEEE, ACM, Wiley, MDPI, Taylor & Francis and the other publishers, so the
records are later split by publisher. The raw records and the query are saved as released data.

Usage: python -I prisma_search.py -> bib_sources/prisma_search_openalex.json
"""
import datetime, json, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "bib_sources" / "prisma_search_openalex.json"
UA = {"User-Agent": "generic-research-client/1.0"}
QUERY = ('title.search:("wind speed" OR "wind velocity") AND '
         '(forecast OR forecasting OR prediction OR predict OR nowcasting),publication_year:2010-2026')
SELECT = ("id,doi,title,publication_year,publication_date,type,language,primary_location,"
          "abstract_inverted_index,cited_by_count,is_retracted")


def get(params, tries=8):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":,|()\"*")
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return json.load(r), url
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            if e.code in (401, 429, 500, 502, 503):
                wait = int(e.headers.get("Retry-After") or 0) or 5 * (k + 1)
                print(f"HTTP {e.code}, waiting {wait} s: {body!r}")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("OpenAlex kept refusing the request")


# Basic paging (page=1, 2, ...), which OpenAlex allows without a key up to 10,000 results.
# Results are sorted by publication date; the run checks that every id arrives exactly once.
records, page, first_url, total = [], 1, None, None
while total is None or len(records) < total:
    d, url = get({"filter": QUERY, "select": SELECT, "per-page": 200, "page": page, "sort": "publication_date:asc"})
    first_url = first_url or url
    total = d["meta"]["count"]
    if not d["results"]:
        break
    records += d["results"]
    print(len(records), "of", total)
    page += 1
    time.sleep(3)  # anonymous boolean searches with more than five operators: at most one per second
ids = [r["id"] for r in records]
print("unique ids:", len(set(ids)), "of", len(ids))

OUT.write_text(json.dumps({
    "query_filter": QUERY,
    "query_url_first_page": first_url,
    "query_date": datetime.date.today().isoformat(),
    "user_agent": UA["User-Agent"],
    "n_records": len(records),
    "records": records,
}, ensure_ascii=False), encoding="utf-8")
print("saved", OUT, len(records))
