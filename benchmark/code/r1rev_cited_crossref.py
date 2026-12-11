"""R1.2 (item D): Crossref metadata (title, container, year, type, abstract if deposited) for the cited works that
are NOT in the map and that could plausibly meet the map's eligibility rule. CPU/network only, no array work.
User-Agent is generic; no personal data is sent. Output: benchmark/results/r1rev/cited_crossref.json
Usage: python -I r1rev_cited_crossref.py"""
import json, re, time, urllib.request, urllib.parse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
raw = json.loads((ROOT / "benchmark/results/r1rev/cited_works_raw.json").read_text(encoding="utf-8"))
CAND = ("qian2019decomposition hanifi2020critical tawn2022vst tuncar2024review manzano2025windreview foley2012current "
        "gallego2015ramp pinson2013wind valldecabres2018very theuer2020minutescale azizezzat2019spatiotemporal "
        "browell2018improved hering2010powering schulz2022gusts olson2019wfip2 shaw2019wfip2 chen2014wind "
        "pinson2012veryshortterm dowell2016veryshortterm zhao2018correlationconstrained ziel2016forecasting "
        "ferdaus2026foundation sweeney2020future hong2020energyforecasting gilbert2021access vannitsem2021postprocessing "
        "troccoli2012long thogersen2007measure effenberger2022collection").split()
out = {}
for r in raw:
    if r["key"] not in CAND or not r["doi"]:
        continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(r["doi"], safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": "generic-research-client/1.0"})
    try:
        m = json.loads(urllib.request.urlopen(req, timeout=30).read())["message"]
        ab = re.sub(r"<[^>]+>", " ", m.get("abstract", "") or "")
        out[r["key"]] = {"doi": r["doi"], "title": (m.get("title") or [""])[0], "container": (m.get("container-title") or [""])[0],
                         "type": m.get("type"), "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0],
                         "language": m.get("language"), "abstract": re.sub(r"\s+", " ", ab).strip()}
    except Exception as e:
        out[r["key"]] = {"doi": r["doi"], "error": str(e)}
    time.sleep(0.3)
(ROOT / "benchmark/results/r1rev/cited_crossref.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for k, v in out.items():
    print(k, v.get("year"), v.get("type"), "abs" if v.get("abstract") else "-", v.get("error", ""))
