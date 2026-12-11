"""Table of published gains over persistence (bib_sources/evidence.json -> tables/tab_evidence.tex).

For every study, the skill over persistence (1 - model error / persistence error, in %) is summarised
as a range within four lead-time bands. RMSE-type errors are used where a study reports them, MAE-type
errors otherwise; CRPS rows are ignored. Pooled errors (averaged over all steps up to the horizon) are
marked. Usage: python -I make_evidence_table.py
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ev = json.load(open(ROOT / "bib_sources" / "evidence.json", encoding="utf-8"))["studies"]
LAB = {  # key: (short method label, target, site)
    "valldecabres2018very": ("Lidar advection", "Speed", "Coastal, Denmark"),
    "theuer2020minutescale": ("Lidar advection", "Power", "Offshore, Germany"),
    "dowell2016veryshortterm": ("Sparse vector autoregression", "Power", "22 farms, Australia"),
    "pinson2012veryshortterm": ("Logit-normal autoregression", "Power", "Offshore, Denmark"),
    "zhao2018correlationconstrained": ("Sparse vector autoregression", "Power", "25 farms, Denmark"),
    "bentsen2023spatiotemporal": ("Graph network with Transformer", "Speed", "Offshore, Norway"),
    "vassallo2021utilizing": ("ARIMA with random forest", "Speed", "Complex terrain, Portugal"),
    "ziel2016forecasting": ("Periodic lasso, history alone", "Power", "Turbines, Germany"),
    "zhu2014spacetime": ("Regime-switching space-time", "Speed", "Pacific Northwest, USA"),
    "azizezzat2019spatiotemporal": ("Regime-switching space-time", "Speed", "Wind farm, USA"),
    "browell2018improved": ("Regime-switching autoregression", "Speed", "23 stations, UK"),
    "gneiting2006calibrated": ("Regime-switching space-time", "Speed", "Pacific Northwest, USA"),
    "hering2010powering": ("Space-time with direction", "Speed", "Pacific Northwest, USA"),
    "chen2014wind": ("NWP with Gaussian process", "Power", "3 farms, China"),
}
BANDS = [("le15", 0, 15), ("1to2h", 16, 120), ("3to6h", 121, 360), ("12to48h", 361, 2880)]


def minutes(r):
    if r.get("lead_time_minutes") is not None and "pooled" not in r["lead_time"]:
        return float(r["lead_time_minutes"])
    m = re.search(r"([\d.]+)\s*(min|h)", r["lead_time"])
    v = float(m.group(1)) * (60 if m.group(2) == "h" else 1)
    if "1-24 h" in r["lead_time"]:
        v = 24 * 60
    return v


def fmt(vals):
    lo, hi = min(vals), max(vals)
    f = lambda x: f"{x:.0f}" if abs(x) >= 10 else f"{x:.1f}"
    s = f(lo) if abs(hi - lo) < 0.05 else f"{f(lo)} to {f(hi)}"
    return s.replace("-", "$-$").replace(" to $-$", " to $-$")


rows, summary = [], {}
order = sorted(ev, key=lambda x: min(minutes(r) for r in x["results"]))
for s in order:
    res = [r for r in s["results"] if "CRPS" not in r["metric"].upper()
           and "on-site" not in r["model_name"].lower()]          # proposed model alone, not on-site benchmarks
    rmse = [r for r in res if "RMSE" in r["metric"].upper() or r["metric"].upper().startswith("MSE")]
    use = rmse if rmse else res
    metric = "RMSE" if rmse else "MAE"
    cells = []
    for name, a, b in BANDS:
        v = [r for r in use if a <= minutes(r) <= b]
        if not v:
            cells.append("--")
            continue
        txt = fmt([r["skill_pct"] for r in v])
        if any("pooled" in r["lead_time"] for r in v):
            txt += "$^{p}$"
        cells.append(txt)
        summary.setdefault(name, []).extend(r["skill_pct"] for r in v)
    lab, tgt, site = LAB[s["key"]]
    nwp = any(r.get("model_uses_nwp") for r in s["results"])
    cv = "cross-validation" in json.dumps(s.get("caveats", "")).lower() and s["key"] in ("browell2018improved", "vassallo2021utilizing")
    au = [a.split(",")[0] for a in s["citation"]["authors"]]
    name = au[0] if len(au) == 1 else (f"{au[0]} and {au[1]}" if len(au) == 2 else f"{au[0]} et al.")
    rows.append(f"{name}~\\cite{{{s['key']}}} & {tgt} & {site} & {lab}{'$^{c}$' if cv else ''} & {metric} & "
                + " & ".join(cells) + " \\\\")
lines = ["\\begin{tabularx}{\\textwidth}{L{2.75cm}lL{2.7cm}XlL{1.45cm}L{1.45cm}L{1.45cm}L{1.45cm}}", "\\toprule",
         "\\rowcolor{hdr}\\textbf{Study} & \\textbf{Target} & \\textbf{Site} & \\textbf{Model} & \\textbf{Error} & "
         "\\textbf{5--15 min} & \\textbf{1--2 h} & \\textbf{3--6 h} & \\textbf{8--48 h} \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabularx}"]
(ROOT / "tables" / "tab_evidence.tex").write_text("\n".join(lines), encoding="utf-8")
out = {k: [round(min(v), 1), round(max(v), 1), len(v)] for k, v in summary.items()}
json.dump(out, open(ROOT / "benchmark" / "results" / "evidence_summary.json", "w"), indent=1)
print("\n".join(rows))
print(out)
