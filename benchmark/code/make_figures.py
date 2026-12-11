"""Figures for the revised manuscript (style: paper_style.py, the authors' figure style).

Usage: python -I make_figures.py [bib|map|skill|leak|all]
Output: <project>/figures/*.pdf and *.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style as ps
from common import RES, DATASETS, DS_LABEL, H_LABEL

FIG = Path(__file__).resolve().parents[2] / "figures"
W = ps.TEXT_WIDTH["elsevier"]
ps.apply(9)
LIGHT_GRAY = "#b9b9b9"   # variant of gray (partial year)
LEAK = "#555555"         # leaky (invalid) designs, hatch xxx


def fig_bibliometrics():
    df = pd.read_csv(RES / "bibliometrics.csv", index_col=0)
    years = df.index.to_numpy()
    allw = df["All wind forecasting"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(W, 0.42 * W))
    full = years < 2026
    ax[0].bar(years[full], allw[full], 0.8, color=ps.GRAY, linewidth=0, hatch="...",
              hatchcolor=ps.shade(ps.GRAY), label="Full year")
    ax[0].bar(years[~full], allw[~full], 0.8, color=LIGHT_GRAY, linewidth=0, hatch="xxx",
              hatchcolor=ps.shade(LIGHT_GRAY), label="Partial year")
    ax[0].set_xticks(years[::4])
    ax[0].set_xlabel("Publication year")
    ax[0].set_ylabel("Papers per year")
    ps.panel_title(ax[0], 0, "Wind forecasting papers")
    share = lambda c: 100 * df[c].to_numpy() / allw
    ax[1].plot(years, share("Deep learning"), color=ps.EXTRA[0], lw=1.3, marker="o", ms=3, label="Deep learning")
    ax[1].plot(years, share("Decomposition hybrids"), color=ps.EXTRA[1], lw=1.1, marker="s", ms=3,
               label="Decomposition hybrids")
    ax[1].plot(years, share("Probabilistic"), color=ps.EXTRA[2], lw=1.1, marker="^", ms=3, label="Probabilistic")
    ax[1].set_xticks(years[::4])
    ax[1].set_xlabel("Publication year")
    ax[1].set_ylabel("Share of papers (%)")
    ax[1].set_ylim(0, 42)
    ps.panel_title(ax[1], 1, "Topic share")
    for a in ax:
        a.tick_params(axis="x", rotation=0)
        for lab in a.get_xticklabels():
            lab.set_rotation(25)
            lab.set_ha("right")
            lab.set_rotation_mode("anchor")
    fig.tight_layout(w_pad=2.5)
    ps.bottom_legend(fig, ax, ncol=5, y=-0.01)
    ps.save(fig, FIG / "figS1_bibliometrics")


def fig_map():
    """Systematic map of the PRISMA search: included primary studies per year and methods named."""
    import json
    S = json.loads((RES / "prisma_summary.json").read_text(encoding="utf-8"))
    allp = {int(k): v["n"] for k, v in S["primary_by_year"].items()}
    wab = {int(k): v for k, v in S["primary_with_abstract_by_year"].items()}
    years = np.arange(2010, 2027)
    n_all = np.array([allp.get(y, 0) for y in years])
    fig, ax = plt.subplots(1, 2, figsize=(W, 0.42 * W))
    full = years < 2026
    ax[0].bar(years[full], n_all[full], 0.8, color=ps.GRAY, linewidth=0, hatch="...",
              hatchcolor=ps.shade(ps.GRAY), label="Full year")
    ax[0].bar(years[~full], n_all[~full], 0.8, color=LIGHT_GRAY, linewidth=0, hatch="xxx",
              hatchcolor=ps.shade(LIGHT_GRAY), label="Partial year")
    ax[0].set_ylabel("Studies per year")
    ps.panel_title(ax[0], 0, "Included primary studies")
    n_ab = np.array([wab.get(y, {}).get("n", 0) for y in years])

    def share(flag):
        k = np.array([wab.get(y, {}).get("flag:" + flag, 0) for y in years])
        return 100 * k / np.maximum(n_ab, 1)
    ax[1].plot(years, share("deep"), color=ps.EXTRA[0], lw=1.3, marker="o", ms=3, label="Deep learning")
    ax[1].plot(years, share("decomposition"), color=ps.EXTRA[1], lw=1.1, marker="s", ms=3, label="Decomposition")
    ax[1].plot(years, share("metaheuristic"), color=ps.EXTRA[2], lw=1.1, marker="^", ms=3,
               label="Metaheuristic optimizer")
    ax[1].set_ylabel("Share of abstracts (%)")
    ax[1].set_ylim(0, None)
    ps.panel_title(ax[1], 1, "Methods named in abstracts")
    for a in ax:
        a.set_xlabel("Publication year")
        a.set_xticks(years[::4])
        for lab in a.get_xticklabels():
            lab.set_rotation(25)
            lab.set_ha("right")
            lab.set_rotation_mode("anchor")
    fig.tight_layout(w_pad=2.5)
    ps.bottom_legend(fig, ax, ncol=5, y=-0.01)
    ps.save(fig, FIG / "figA1_map")


SHORT = {"kelmarsh": "Kelmarsh turbine", "sdwpf": "SDWPF farm", "ndbc44025": "NDBC 44025 buoy",
         "nrelm2": "NREL M2 mast"}


def _metrics():
    m = pd.read_csv(RES / "metrics.csv")
    return m, [d for d in DATASETS if d in m.dataset.unique()]


def fig_skill(rows, ylim=(-20, 70)):
    """Skill score vs persistence across horizons, two rows of four panels (one per dataset).
    rows = [(ylabel, {dataset: [(model key, label, color, marker), ...]})]: row 1 holds the models that read
    wind speed history alone (blue), row 2 the models with neighbors or NWP (red).
    Reference forecasts: persistence (gray dotted, zero skill), the blend (gray dashed), climatology (gray open
    diamonds, shown where its skill lies above the lower limit)."""
    m, ds = _metrics()
    fig, axes = plt.subplots(len(rows), len(ds), figsize=(W, 0.62 * W), sharey=True, sharex=True)
    x = np.arange(len(H_LABEL))
    for r_i, (ylab, spec) in enumerate(rows):
        for c_i, d in enumerate(ds):
            ax = axes[r_i, c_i]
            ax.axhline(0, color=ps.GRAY, lw=1.0, ls=(0, (1.5, 2.0)), label="Persistence (zero skill)", zorder=2)
            bl = m[(m.dataset == d) & (m.model == "Blend")].sort_values("h")
            ax.plot(x, 100 * bl.skill.to_numpy(), color=ps.GRAY, lw=1.4, ls=(0, (4, 2.5)),
                    label="Blend reference", zorder=3)
            clim = m[(m.dataset == d) & (m.model == "Climatology")].sort_values("h")
            cs = 100 * clim.skill.to_numpy()
            vis = cs >= ylim[0]
            ax.plot(x[vis], cs[vis], ls="none", marker="D", ms=3.5, mfc="white", mec=ps.GRAY, mew=1.0,
                    label="Climatology", zorder=3)
            for key, lab, col, mk in spec[d]:
                r = m[(m.dataset == d) & (m.model == key)].sort_values("h")
                lw = 1.3 if col == ps.RED else 1.1
                xi = np.array([H_LABEL.index(h) for h in r.horizon])
                ax.plot(xi, 100 * r.skill.to_numpy(), color=col, lw=lw, marker=mk, ms=3.5, label=lab, zorder=4)
            ax.set_xticks(x)
            ax.set_xticklabels(H_LABEL, rotation=25, ha="right", rotation_mode="anchor")
            ax.set_ylim(*ylim)
            ps.panel_title(ax, r_i * len(ds) + c_i, SHORT[d])
            if c_i == 0:
                ax.set_ylabel(ylab)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    ps.bottom_legend(fig, axes, ncol=4, y=-0.005)
    ps.save(fig, FIG / "fig4_skill")


def fig_leak():
    m, ds = _metrics()
    fig, axes = plt.subplots(1, len(ds), figsize=(W, 0.38 * W), sharey=False)
    for i, (ax, d) in enumerate(zip(np.atleast_1d(axes), ds)):
        ser = {}
        for key, lab in (("VMD-LSTM-leaky", "Leaky (invalid): VMD-LSTM, whole series, modes"),
                         ("VMD-LSTM-leaky-direct", "Leaky (invalid): VMD-LSTM, whole series, direct"),
                         ("VMD-LSTM-causal", "VMD-LSTM, window decomposition"), ("LSTM", "LSTM")):
            r = m[(m.dataset == d) & (m.model == key)].sort_values("h")
            ser[lab] = r.RMSE.to_numpy() if len(r) == len(H_LABEL) else np.full(len(H_LABEL), np.nan)
        ps.grouped_bars(ax, H_LABEL, ser, colors=[LEAK, "#9a9a9a", ps.BLUE, ps.LIGHT_BLUE],
                        hatches=["xxx", "+++", "...", "---"])
        ps.panel_title(ax, i, SHORT[d])
        if i == 0:
            ax.set_ylabel("Test RMSE (m/s)")
    fig.tight_layout(w_pad=1.0)
    ps.bottom_legend(fig, axes, ncol=2, y=-0.01)
    ps.save(fig, FIG / "fig6_leakage")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("bib", "all"):
        fig_bibliometrics()
    if what in ("map", "all"):
        fig_map()
    if what in ("skill", "all"):
        HIST = [("ARIMA", "ARIMA", ps.BLUE, "o"), ("Chronos-2 (ctx 512)", "Chronos-2 (zero-shot)", ps.LIGHT_BLUE, "s")]
        NB = [("LightGBM-spatial", "LightGBM-spatial", ps.RED, "v"),
              ("Chronos-2+cov", "Chronos-2 with covariates", ps.LIGHT_RED, "D")]
        NW = [("AIFS-MOS+blend", "AIFS-MOS with blend", ps.RED, "^"),
              ("Chronos-2+cov", "Chronos-2 with covariates", ps.LIGHT_RED, "D")]
        fig_skill([("History alone\nSkill (%)", {d: HIST for d in DATASETS}),
                   ("Extra information\nSkill (%)", {"kelmarsh": NB, "sdwpf": NB, "ndbc44025": NW, "nrelm2": NW})])
    if what in ("leak", "all"):
        fig_leak()
