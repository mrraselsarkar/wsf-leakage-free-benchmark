"""Graphical abstract for the Elsevier submission (separate file, not part of the manuscript).

Elsevier asks for at least 1328 x 531 pixels (w x h), readable at 13 x 5 cm. Drawn at 6.5 x 2.5 in with
large text, saved as PDF, PNG and TIFF (600 dpi).
Panel (a): appraisal counts of the final codes (Table A.4; audit_resolution.json over the first pass in audit.json).
Panel (b): range over the four datasets of the skill over persistence (results/metrics.csv, key_numbers.json).

Usage: python -I graphical_abstract.py
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import paper_style as ps
from common import RES, H_LABEL

ROOT = Path(__file__).resolve().parents[2]
ps.apply(11)

# ------------------------------------------------------------------ data
APPRAISAL = [  # label, count of 14 (Section 6.3 and Table A.4)
    ("Persistence baseline", 1), ("Errors in m/s", 3), ("Horizon stated", 6),
    ("Significance test", 3), ("Code and data", 4), ("Leaky decomposition", 2)]
k = json.load(open(RES / "key_numbers.json"))["cells"]
m = pd.read_csv(RES / "metrics.csv")
NWP = ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
rng = {"hist": [], "nwp": [], "leak": []}
for h in H_LABEL:
    v = [c["hist_skill"] for key, c in k.items() if key.endswith("|" + h)]
    rng["hist"].append((min(v), max(v)))
    g = m[(m.horizon == h) & m.model.isin(NWP)].groupby("dataset").skill.max() * 100
    rng["nwp"].append((g.min(), g.max()) if len(g) else None)
    g = m[(m.horizon == h) & (m.model == "VMD-LSTM-leaky-direct")].skill * 100
    rng["leak"].append((g.min(), g.max()))
assert np.isclose(rng["hist"][2][0], 8.2) and np.isclose(rng["hist"][2][1], 17.3)   # "8-17% at 6 hours"
print({s: [None if r is None else tuple(round(x, 1) for x in r) for r in v] for s, v in rng.items()})

# ------------------------------------------------------------------ draw
fig = plt.figure(figsize=(6.5, 2.55))
axa = fig.add_axes([0.235, 0.20, 0.24, 0.68])
axb = fig.add_axes([0.60, 0.33, 0.385, 0.55])

ps.panel_title(axa, 0, "Appraisal of 14 studies")
y = np.arange(len(APPRAISAL))
LEAK = "#555555"                       # leaky (invalid) designs: dark gray, hatch xxx
cols = [LEAK if "Leaky" in lab else ps.GRAY for lab, _ in APPRAISAL]   # counts of studies: gray
axa.barh(y, [n for _, n in APPRAISAL], height=0.62, color=cols, linewidth=0,
         hatch=["xxx" if c == LEAK else "..." for c in cols], edgecolor=[ps.shade(c) for c in cols])
axa.set_yticks(y)
axa.set_yticklabels([lab for lab, _ in APPRAISAL])
axa.set_ylim(len(APPRAISAL) - 0.45, -0.55)
axa.set_xlim(0, 14)
axa.set_xticks([0, 7, 14])
axa.grid(axis="y", visible=False)
axa.grid(axis="x", visible=True, color=ps.GRID)
axa.set_xlabel("Studies")

ps.panel_title(axb, 1, "Benchmark skill over persistence")
SER = [("hist", "History alone", ps.BLUE, "..."), ("nwp", "With NWP", ps.RED, "///"),
       ("leak", "Leaky (invalid)", LEAK, "xxx")]
w = 0.26
for j in range(4):                       # center the bars of each horizon on its tick
    present = [s for s in SER if rng[s[0]][j] is not None]
    for i, (key, lab, col, hat) in enumerate(present):
        r = rng[key][j]
        axb.bar(j + (i - (len(present) - 1) / 2) * w, r[1] - r[0], w * 0.92, bottom=r[0], color=col,
                linewidth=0, hatch=hat, edgecolor=ps.shade(col))
axb.set_xticks(range(4))
axb.set_xticklabels(H_LABEL)
axb.set_ylim(0, 75)
axb.set_yticks([0, 25, 50, 75])
axb.set_ylabel("Skill (%)")
handles = [Patch(facecolor=c, edgecolor=ps.shade(c), hatch=h, linewidth=0, label=l) for _, l, c, h in SER]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.79, 0.15), ncol=2, frameon=False,
           handlelength=1.4, columnspacing=1.0, handletextpad=0.4, labelspacing=0.25)
stem = ROOT / "figures" / "graphical_abstract"
fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
fig.savefig(stem.with_suffix(".tif"), dpi=600, bbox_inches="tight", pad_inches=0.06,
            pil_kwargs={"compression": "tiff_lzw"})
from PIL import Image
# the journal asks for RGB images: drop the (fully opaque) alpha channel of the PNG and TIFF
for ext, dpi, kw in ((".png", 300, {}), (".tif", 600, {"compression": "tiff_lzw"})):
    im = Image.open(stem.with_suffix(ext)).convert("RGB")
    im.save(stem.with_suffix(ext), dpi=(dpi, dpi), **kw)
print("png size (w x h):", Image.open(stem.with_suffix(".png")).size, Image.open(stem.with_suffix(".png")).mode)
