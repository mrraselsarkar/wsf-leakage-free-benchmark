"""Publication counts per year from OpenAlex (title + abstract search) for the review-method figure.

Usage: python -I bibliometrics.py
Writes results/bibliometrics.csv and results/bibliometrics_query.json (queries + retrieval date).
"""
import sys, json, time, datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
import pandas as pd
from common import RES, write_json

BASE = '("wind speed" OR "wind power") AND (forecasting OR prediction OR forecast)'
TOPICS = {
    "All wind forecasting": BASE,
    "Deep learning": BASE + ' AND (LSTM OR "deep learning" OR transformer OR "neural network")',
    "Decomposition hybrids": BASE + ' AND (VMD OR EMD OR CEEMDAN OR "mode decomposition" OR wavelet)',
    "Probabilistic": BASE + ' AND (probabilistic OR quantile OR "prediction interval" OR "uncertainty quantification")',
    "Foundation models and LLMs": BASE + ' AND ("foundation model" OR "large language model" OR "pre-trained model")',
}
YEARS = "2010-2026"
URL = "https://api.openalex.org/works"
HDR = {"User-Agent": "wsf-review-bibliometrics/1.0"}

rows = []
for name, q in TOPICS.items():
    params = {"filter": f"title_and_abstract.search:{q},publication_year:{YEARS},type:article|review",
              "group_by": "publication_year"}
    r = requests.get(URL, params=params, headers=HDR, timeout=120)
    r.raise_for_status()
    for g in r.json()["group_by"]:
        rows.append({"topic": name, "year": int(g["key"]), "count": int(g["count"])})
    time.sleep(1)

df = pd.DataFrame(rows).pivot(index="year", columns="topic", values="count").fillna(0).astype(int).sort_index()
df.to_csv(RES / "bibliometrics.csv")
write_json(RES / "bibliometrics_query.json", {"source": "OpenAlex API (https://api.openalex.org)",
                                              "retrieved": datetime.date.today().isoformat(),
                                              "field": "title_and_abstract.search", "types": "article|review",
                                              "years": YEARS, "queries": TOPICS})
print(df.to_string())
