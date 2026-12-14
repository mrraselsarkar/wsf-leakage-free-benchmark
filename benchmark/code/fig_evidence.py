"""Review figure "evidence on evaluation practice" (style: paper_style.py).

Panel (a): published gains over persistence against lead time (bib_sources/evidence.json, same selection
rule as make_evidence_table.py) next to the benchmark (results/key_numbers.json and results/metrics.csv).
Panel (b): final codes of the 14 appraised studies, as in tables/supp_coding_table.tex. bib_sources/audit.json
holds the first coding pass; bib_sources/audit_resolution.json gives the final codes where the passes differed.

Usage: python -I fig_evidence.py
Output: <project>/figures/fig_evidence.pdf/.png and results/evidence_figure_data.csv
"""
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import paper_style as ps
from common import RES

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
W = ps.TEXT_WIDTH["elsevier"]
ps.apply(9)

# ------------------------------------------------------------------ panel (a) data
LOW = -30.0                       # lower limit of panel (a); results below it are drawn as triangles on the edge
BENCH_SHIFT = 1.16                # benchmark markers sit slightly right of their lead time
BANDS = [("le15", 0, 15), ("1to2h", 16, 120), ("3to6h", 121, 360), ("12to48h", 361, 2880)]
H_MIN = {"10 min": 10, "1 h": 60, "6 h": 360, "24 h": 1440}
NWP_MODELS = ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]


def minutes(r):
    """Lead time in minutes; pooled errors sit at the longest lead time of the pool (as in the table)."""
    if r.get("lead_time_minutes") is not None and "pooled" not in r["lead_time"]:
        return float(r["lead_time_minutes"])
    m = re.search(r"([\d.]+)\s*(min|h)", r["lead_time"])
    v = float(m.group(1)) * (60 if m.group(2) == "h" else 1)
    if "1-24 h" in r["lead_time"]:
        v = 24 * 60
    return v


def published():
    ev = json.load(open(ROOT / "bib_sources" / "evidence.json", encoding="utf-8"))["studies"]
    rows = []
    for s in ev:
        res = [r for r in s["results"] if "CRPS" not in r["metric"].upper()
               and "on-site" not in r["model_name"].lower()]
        rmse = [r for r in res if "RMSE" in r["metric"].upper() or r["metric"].upper().startswith("MSE")]
        for r in (rmse if rmse else res):
            rows.append(dict(source="published", study=s["key"], lead_min=minutes(r), skill=r["skill_pct"],
                             nwp=r.get("model_uses_nwp") is True, pooled="pooled" in r["lead_time"]))
    df = pd.DataFrame(rows)
    # the points must reproduce the band summary behind the evidence table
    summ = json.load(open(RES / "evidence_summary.json"))
    for name, a, b in BANDS:
        v = df[(df.lead_min >= a) & (df.lead_min <= b)].skill
        assert [round(v.min(), 1), round(v.max(), 1), len(v)] == summ[name], (name, summ[name])
    assert len(df.study.unique()) == 14
    return df


def benchmark():
    k = json.load(open(RES / "key_numbers.json"))["cells"]
    rows = [dict(source="benchmark", study=c.split("|")[0], lead_min=H_MIN[c.split("|")[1]],
                 skill=v["hist_skill"], nwp=False, pooled=False) for c, v in k.items()]
    m = pd.read_csv(RES / "metrics.csv")
    s = m[m.model.isin(NWP_MODELS)]
    for (d, h), g in s.groupby(["dataset", "horizon"]):
        rows.append(dict(source="benchmark", study=d, lead_min=H_MIN[h], skill=round(100 * g.skill.max(), 1),
                         nwp=True, pooled=False))
    df = pd.DataFrame(rows)
    assert len(df[~df.nwp]) == 16 and len(df[df.nwp]) == 4
    return df


pub, ben = published(), benchmark()
pd.concat([pub, ben]).to_csv(RES / "evidence_figure_data.csv", index=False)

# ------------------------------------------------------------------ panel (b) data (final codes, Table A.4 order)
ROWS = [  # key, persistence, m/s, horizon stated, test, decomposition, code/data
    ("elkenawy2023feature", "no", "no", "no", "partly", "none", "partly"),
    ("barjasteh2024hybrid", "no", "no", "no", "no", "unclear", "partly"),
    ("zhang2025machine", "no", "yes", "yes", "no", "none", "yes"),
    ("baris2024robust", "no", "no", "no", "no", "leaky", "yes"),
    ("li2023exploring", "no", "no", "no", "no", "none", "no"),
    ("parmaksiz2023mutation", "no", "no", "yes", "no", "none", "no"),
    ("surendran2023wind", "no", "no", "no", "no", "none", "partly"),
    ("alhussan2023wind", "no", "no", "no", "partly", "none", "partly"),
    ("scheepens2023adapting", "yes", "no", "yes", "no", "none", "yes"),
    ("mollick2024wind", "no", "no", "yes", "no", "none", "partly"),
    ("malakouti2023prediction", "no", "yes", "no", "no", "none", "partly"),
    ("hou2025machine", "no", "no", "yes", "yes", "none", "no"),
    ("xinxin2023short", "no", "no", "no", "no", "leaky", "yes"),
    ("tyass2023wind", "no", "yes", "yes", "no", "none", "no"),
]
COLS = ["Persistence", "Errors in m/s", "Horizon stated", "Significance test", "Decomposition", "Code and data"]
# counts stated in the text of Section 6.3 and in Table A.4
cnt = lambda j, v: sum(r[j] == v for r in ROWS)
assert (cnt(1, "yes"), cnt(2, "yes"), cnt(3, "no")) == (1, 3, 8)
assert (cnt(4, "yes") + cnt(4, "partly"), cnt(4, "partly")) == (3, 2)
assert (cnt(5, "leaky"), cnt(5, "unclear")) == (2, 1)
assert (cnt(6, "yes"), cnt(6, "partly"), cnt(6, "no")) == (4, 6, 4)
aud = {p["key"]: p for p in json.load(open(ROOT / "bib_sources" / "audit.json", encoding="utf-8"))["papers"]}
assert set(r[0] for r in ROWS) <= set(aud)


# The index record of xinxin2023short lists the given name first ("Xinxin, Wang"); the family name is Wang,
# as in the bib entry and Table A.4.
SURNAME = {"xinxin2023short": "Wang"}


def row_label(key):
    c = aud[key]["citation"]
    return f"{SURNAME.get(key, c['authors'][0].split(',')[0])} {c['year']}"


LEAK = "#555555"            # leaky (invalid) designs: dark gray, never red
# Appraisal codes (a literature figure: no red or blue). code: marker, face, edge, size
STYLE = {
    "yes": ("o", ps.EXTRA[0], ps.shade(ps.EXTRA[0], 0.7), 46),      # met: green
    "partly": ("o", ps.EXTRA[1], ps.shade(ps.EXTRA[1], 0.7), 46),   # partly met: orange
    "no": ("o", "white", "#606060", 40),                             # not met: open gray circle
    "leaky": ("X", LEAK, LEAK, 50),                               # leaky (invalid): dark gray cross
    "unclear": ("o", ps.EXTRA[2], ps.shade(ps.EXTRA[2], 0.7), 46),  # unclear: purple
    "none": ("_", "#909090", "#909090", 40),
}

# ------------------------------------------------------------------ draw
fig = plt.figure(figsize=(W, 3.7))
AX_Y, AX_H = 0.34, 0.60
axa = fig.add_axes([0.075, AX_Y, 0.36, AX_H])
axb = fig.add_axes([0.615, AX_Y, 0.375, AX_H])

# panel (a): color = information (blue history alone, red with NWP), fill = source (open published, filled benchmark)
ps.panel_title(axa, 0, "Gains over persistence")
ps.reference_line(axa, 0.0, "Persistence (zero skill)")
SER = [  # label, data, color, filled
    ("Published, history alone", pub[~pub.nwp], ps.BLUE, False),
    ("Benchmark, history alone", ben[~ben.nwp], ps.BLUE, True),
    ("Published, with NWP", pub[pub.nwp], ps.RED, False),
    ("Benchmark, with NWP", ben[ben.nwp], ps.RED, True),
]
for lab, d, col, filled in SER:
    x = d.lead_min * (BENCH_SHIFT if filled else 1.0)
    inside = d.skill >= LOW
    kw = dict(marker="o", s=26, facecolor=col if filled else "white",
              edgecolor=ps.shade(col, 0.7) if filled else col,
              linewidth=0.6 if filled else 0.9, label=lab, zorder=4 if filled else 3)
    axa.scatter(x[inside], d.skill[inside], **kw)
    if (~inside).any():                     # results below the lower limit: triangle on the lower edge
        axa.scatter(x[~inside], np.full((~inside).sum(), LOW + 2.2), **dict(kw, marker="v", s=30, label=None))
axa.set_xscale("log")
axa.set_xticks([5, 15, 60, 360, 1440])
axa.set_xticklabels(["5 min", "15 min", "1 h", "6 h", "24 h"], rotation=25, ha="right", rotation_mode="anchor")
axa.minorticks_off()
axa.set_xlim(3.8, 3800)
axa.set_ylim(LOW, 66)
axa.set_yticks(range(-20, 61, 20))
axa.set_xlabel("Lead time")
axa.set_ylabel("Skill over persistence (%)")

ps.panel_title(axb, 1, "Appraisal of 14 studies")
for i, (key, *codes) in enumerate(ROWS):
    for j, c in enumerate(codes):
        mk, fc, ec, sz = STYLE[c]
        if mk == "_":
            axb.scatter(j, i, marker=mk, s=sz, color=fc, linewidth=1.2, zorder=3)
        else:
            axb.scatter(j, i, marker=mk, s=sz, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=3)
axb.set_xlim(-0.6, len(COLS) - 0.4)
axb.set_ylim(len(ROWS) - 0.4, -0.6)
axb.set_yticks(range(len(ROWS)))
axb.set_yticklabels([row_label(r[0]) for r in ROWS])
axb.set_xticks(range(len(COLS)))
axb.set_xticklabels(COLS, rotation=25, ha="right", rotation_mode="anchor")
axb.tick_params(axis="both", length=2.5)

# one legend band below both panels: series of (a) on the left, codes of (b) on the right
ha, la = axa.get_legend_handles_labels()
hl = dict(zip(la, ha))
order = ["Persistence (zero skill)", "Published, history alone", "Benchmark, history alone",
         "Published, with NWP", "Benchmark, with NWP"]
fig.legend([hl[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.25, 0.17), ncol=2, frameon=False,
           handlelength=1.6, columnspacing=1.4, handletextpad=0.4, labelspacing=0.35)
hb = [Line2D([], [], ls="", marker=STYLE[c][0], markersize=6.2 if STYLE[c][0] not in "_X" else 7.5,
             markerfacecolor=STYLE[c][1], markeredgecolor=STYLE[c][2] if STYLE[c][0] != "_" else STYLE[c][1],
             markeredgewidth=0.8 if STYLE[c][0] != "_" else 1.2)
      for c in ["yes", "partly", "no", "leaky", "unclear", "none"]]
lb = ["Met", "Partly met", "Not met", "Leaky (invalid)", "Unclear", "Not used"]
fig.legend(hb, lb, loc="upper center", bbox_to_anchor=(0.80, 0.17), ncol=2, frameon=False,
           handlelength=1.0, columnspacing=1.6, handletextpad=0.4, labelspacing=0.35)
ps.save(fig, FIG / "fig_evidence")
print("published points:", len(pub), "| benchmark points:", len(ben))
print(pd.concat([pub, ben]).groupby(["source", "nwp"]).skill.agg(["min", "max", "count"]))
