"""Fig. 2: typical lead-time ranges of wind speed forecasting method families.

The ranges summarize the reviewed literature (see the caption in the manuscript); they are
indicative, not measured. Usage: python -I fig_taxonomy.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style as ps

FIG = Path(__file__).resolve().parents[2] / "figures"
W = ps.TEXT_WIDTH["elsevier"]
ps.apply(9)

MIN = 1.0                      # minutes
H, D = 60.0, 1440.0
rows = [  # (label, start, end, new since 2023)
    ("Persistence", 1 / 60, 6 * H, False),
    ("Persistence-climatology blend", 10, 3 * D, False),
    ("Statistical time series", 1, 6 * H, False),
    ("Machine and deep learning", 1, 2 * D, False),
    ("Spatio-temporal and graph models", 10, 1 * D, False),
    ("Time-series foundation models", 10, 2 * D, True),
    ("NWP with post-processing", 3 * H, 10 * D, False),
    ("ML weather prediction", 6 * H, 15 * D, True),
    ("Ensembles, S2S and climatology", 3 * D, 365 * D, False),
]
fig, ax = plt.subplots(figsize=(W, 0.40 * W))
for i, (lab, a, b, new) in enumerate(rows[::-1]):
    col, hat = (ps.EXTRA[0], "///") if new else (ps.EXTRA[1], "...")   # literature figure: no red or blue
    ax.barh(i, np.log10(b) - np.log10(a), left=np.log10(a), height=0.62, color=col, linewidth=0,
            hatch=hat, hatchcolor=ps.shade(col),
            label="Method family since 2023" if new else "Established method family")
for x in (30, 6 * H, 3 * D):
    ax.axvline(np.log10(x), color=ps.GRAY, lw=1.2, ls=(0, (4, 2.5)), label="Horizon boundary", zorder=3)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]])
ticks = [1 / 60, 1, 10, H, 6 * H, D, 3 * D, 15 * D, 90 * D, 365 * D]
names = ["1 s", "1 min", "10 min", "1 h", "6 h", "1 d", "3 d", "15 d", "3 mo", "1 yr"]
ax.set_xticks(np.log10(ticks))
ax.set_xticklabels(names)
ax.set_xlim(np.log10(1 / 60) - 0.1, np.log10(365 * D) + 0.1)
ax.set_xlabel("Forecast lead time (log scale)")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=ps.GRID, lw=0.8)
top = ax.secondary_xaxis("top")
mids = [np.sqrt((1 / 60) * 30), np.sqrt(30 * 6 * H), np.sqrt(6 * H * 3 * D), np.sqrt(3 * D * 365 * D)]
top.set_xticks(np.log10(mids))
top.set_xticklabels(["VST", "ST", "MT", "LT"])
top.tick_params(length=0)
fig.tight_layout()
ps.bottom_legend(fig, [ax], ncol=3, y=-0.005)
ps.save(fig, FIG / "fig1_taxonomy")
