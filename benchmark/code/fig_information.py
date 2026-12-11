"""Results figure "information versus architecture" (style: paper_style.py).

Usage: python -I fig_information.py
Output: <project>/figures/fig5_information.pdf/.png and results/information_figure_data.csv
"""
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
from common import RES, DATASETS, H_LABEL

FIG = Path(__file__).resolve().parents[2] / "figures"
W = ps.TEXT_WIDTH["elsevier"]
ps.apply(9)

SHORT = {"kelmarsh": "Kelmarsh turbine", "sdwpf": "SDWPF farm", "ndbc44025": "NDBC 44025 buoy",
         "nrelm2": "NREL M2 mast"}
HORIZONS = [1, 6, 36, 144]
FAMILIES = {
    "Statistical": ["ARIMA"],
    "Tree": ["LightGBM", "LightGBM-res"],
    "Deep": ["LSTM", "CNN-LSTM", "DLinear", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw",
             "LSTM-res", "DLinear-res"],
}
CHRONOS = "Chronos-2 (ctx 512)"
EXTRA_MODELS = {
    "kelmarsh": ["LightGBM-spatial", "LSTM-spatial", "Chronos-2+cov"],
    "sdwpf": ["LightGBM-spatial", "LSTM-spatial", "Chronos-2+cov"],
    "ndbc44025": ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS", "Chronos-2+cov"],
    "nrelm2": ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS", "Chronos-2+cov"],
}


def compute():
    m = pd.read_csv(RES / "metrics.csv")
    rows = []
    for d in DATASETS:
        for h, hl in zip(HORIZONS, H_LABEL):
            s = m[(m.dataset == d) & (m.h == h)].set_index("model")
            fam = {}
            for f, ms in FAMILIES.items():
                v = s.loc[[k for k in ms if k in s.index], "skill_blend"].dropna()
                if len(v):
                    fam[f] = (v.max(), v.idxmax())
            best = max(fam.values(), key=lambda t: t[0])
            vals = [t[0] for t in fam.values()]
            ex = s.loc[[k for k in EXTRA_MODELS[d] if k in s.index]].dropna(subset=["skill_blend"])
            e = ex["skill_blend"].idxmax()
            rows.append(dict(
                dataset=d, horizon=hl, best_trained=100 * best[0], family_min=100 * min(vals),
                family_max=100 * max(vals), best_trained_model=best[1],
                best_lo=100 * s.loc[best[1], "skill_blend_lo"], best_hi=100 * s.loc[best[1], "skill_blend_hi"],
                chronos=100 * s.loc[CHRONOS, "skill_blend"],
                extra_best=100 * ex.loc[e, "skill_blend"], extra_lo=100 * ex.loc[e, "skill_blend_lo"],
                extra_hi=100 * ex.loc[e, "skill_blend_hi"], extra_model=e))
    return pd.DataFrame(rows)


def main():
    df = compute()
    df.to_csv(RES / "information_figure_data.csv", index=False, float_format="%.3f")
    fig, axes = plt.subplots(1, 4, figsize=(W, 0.38 * W))
    x = np.arange(len(H_LABEL))
    w = 0.36
    for i, (ax, d) in enumerate(zip(axes, DATASETS)):
        r = df[df.dataset == d]
        bt, lo, hi = r.best_trained.to_numpy(), r.best_lo.to_numpy(), r.best_hi.to_numpy()
        ch = r.chronos.to_numpy()
        eb, elo, ehi = r.extra_best.to_numpy(), r.extra_lo.to_numpy(), r.extra_hi.to_numpy()
        xb, xr = x - w / 2, x + w / 2
        ax.bar(xb, bt, w, color=ps.BLUE, linewidth=0, hatch="...", hatchcolor=ps.shade(ps.BLUE),
               label="History alone, best trained model", zorder=2)
        ax.bar(xr, eb, w, color=ps.RED, linewidth=0, hatch="///", hatchcolor=ps.shade(ps.RED),
               label="With neighboring turbines or NWP", zorder=2)
        ax.errorbar(xb, bt, yerr=[bt - lo, hi - bt], fmt="none", ecolor="black", elinewidth=0.9,
                    capsize=2, capthick=0.9, zorder=6)
        ok = ~np.isnan(eb)
        ax.errorbar(xr[ok], eb[ok], yerr=[(eb - elo)[ok], (ehi - eb)[ok]], fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=2, capthick=0.9, zorder=6)
        # Chronos marker sits on the blue bar's position but offset slightly left of the error bar
        ax.plot(xb - 0.0, ch, ls="none", marker="s", ms=4.5, mfc="white", mec=ps.LIGHT_BLUE, mew=1.3,
                label="Chronos-2 zero-shot, history alone", zorder=5)
        ax.axhline(0, color="black", lw=0.6, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(H_LABEL, rotation=25, ha="right", rotation_mode="anchor")
        allv = np.concatenate([lo, hi, ch, elo[ok], ehi[ok], [0]])
        a, b = np.nanmin(allv), np.nanmax(allv)
        pad = 0.08 * (b - a)
        ax.set_ylim(a - pad, b + pad)
        ps.panel_title(ax, i, SHORT[d])
        if i == 0:
            ax.set_ylabel("Skill over blend (%)")
    fig.tight_layout(w_pad=1.0)
    # ps.bottom_legend puts line handles first; keep the order of the series instead
    hl = {lab: h for h, lab in zip(*axes[0].get_legend_handles_labels())}
    order = ["History alone, best trained model",
             "With neighboring turbines or NWP", "Chronos-2 zero-shot, history alone"]
    fig.legend([hl[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, -0.01),
               ncol=3, frameon=False, handlelength=2.2, columnspacing=1.6)
    ps.save(fig, FIG / "fig5_information")


if __name__ == "__main__":
    main()
