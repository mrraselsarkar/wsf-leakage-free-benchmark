"""LaTeX tables for the manuscript and its appendices.

Reads results/metrics.csv, application.csv, prob_metrics.csv, seasons.csv, selection.json, the run logs
and data/processed/summary.json. Writes <project>/tables/*.tex.
Usage: python -I make_tables.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import RES, PROC, DATASETS, H_LABEL, HORIZONS, SPLITS, write_json

TAB = Path(__file__).resolve().parents[2] / "tables"
TAB.mkdir(exist_ok=True)
m = pd.read_csv(RES / "metrics.csv")
DS = [d for d in DATASETS if d in m.dataset.unique()]
SHORT = {"kelmarsh": "Kelmarsh turbine", "sdwpf": "SDWPF farm", "ndbc44025": "NDBC 44025 buoy",
         "nrelm2": "NREL M2 mast"}
ORDER = [("Persistence", "Persistence"), ("Climatology", "Climatology"), ("Blend", "Blend reference"),
         ("ARIMA", "ARIMA"), ("LightGBM", "LightGBM"), ("LightGBM-res", "LightGBM-res"),
         ("LightGBM-spatial", "LightGBM-spatial"), ("LSTM", "LSTM"), ("LSTM-res", "LSTM-res"),
         ("LSTM-spatial", "LSTM-spatial"), ("CNN-LSTM", "CNN-LSTM"), ("DLinear", "DLinear"),
         ("DLinear-res", "DLinear-res"), ("PatchTST", "PatchTST"),
         ("VMD-LSTM-causal", "VMD-LSTM (window)"), ("VMD-LSTM-causal-raw", "VMD-LSTM (window, raw)"),
         ("Chronos-2 (ctx 512)", "Chronos-2 (zero-shot)"), ("Chronos-2+cov", "Chronos-2 with covariates"),
         ("IFS-MOS", "IFS-MOS"), ("AIFS-MOS", "AIFS-MOS"), ("AIFS-MOS+blend", "AIFS-MOS with blend"),
         ("LightGBM+IFS", "LightGBM+IFS"), ("LightGBM+AIFS", "LightGBM+AIFS"),
         ("VMD-LSTM-leaky", "VMD-LSTM (whole series, modes)$^\\ddagger$"),
         ("VMD-LSTM-leaky-direct", "VMD-LSTM (whole series, direct)$^\\ddagger$")]
LEAKY = {"VMD-LSTM-leaky", "VMD-LSTM-leaky-direct"}


def cell(ds, model, h, df=m):
    r = df[(df.dataset == ds) & (df.model == model) & (df.h == h)] if "h" in df else \
        df[(df.dataset == ds) & (df.model == model) & (df.horizon == H_LABEL[HORIZONS.index(h)])]
    return None if r.empty else r.iloc[0]


def missing_mark(ds, model, h):
    """Dash: the dataset lacks the inputs of the model (no result at any horizon). n/r: the model was not run at this
    horizon (it has results at other horizons of the same dataset)."""
    return "n/r" if any(cell(ds, model, hh) is not None for hh in HORIZONS) else "--"


def head(n_per, labels, first="\\textbf{Model}"):
    out = ["\\rowcolor{hdr}" + " & ".join([first] + [f"\\multicolumn{{{n_per}}}{{c}}{{\\textbf{{{l}}}}}" for l in labels]) + " \\\\"]
    out.append("".join(f"\\cmidrule(lr){{{2 + n_per * i}-{1 + n_per * (i + 1)}}}" for i in range(len(labels))))
    return out


def save(name, lines):
    (TAB / name).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- Table: RMSE
lines = ["\\begin{tabular}{l" + "r" * (4 * len(DS)) + "}", "\\toprule"]
lines += head(4, [SHORT[d] for d in DS])
lines.append(" & ".join([""] + [h for _ in DS for h in H_LABEL]) + " \\\\")
lines.append("\\midrule")
best = {}
for d in DS:
    for h in HORIZONS:
        c = [cell(d, k, h) for k, _ in ORDER if k not in LEAKY]
        best[(d, h)] = min(x.RMSE for x in c if x is not None)
for key, lab in ORDER:
    if key == "VMD-LSTM-leaky":
        lines.append("\\midrule")
    if all(cell(d, key, h) is None for d in DS for h in HORIZONS):
        continue
    row = [lab]
    for d in DS:
        for h in HORIZONS:
            c = cell(d, key, h)
            if c is None:
                row.append(missing_mark(d, key, h))
                continue
            s = f"{c.RMSE:.2f}"
            if key in LEAKY:
                s = "\\textit{" + s + "}"
            else:
                if bool(c.get("in_mcs", False)) is True:
                    s = "\\textbf{" + s + "}"
                if abs(c.RMSE - best[(d, h)]) < 1e-9:
                    s = "\\cellcolor{best}" + s
            row.append(s)
    lines.append(" & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
save("tab_rmse.tex", lines)

# ---------------------------------------------------------------- Table: application scores
app = pd.read_csv(RES / "application.csv")
AH = [6, 36, 144]
AM = [("Persistence", "Persistence"), ("Climatology", "Climatology"), ("Blend", "Blend reference"),
      ("ARIMA", "ARIMA"), ("LightGBM-res", "LightGBM-res"), ("LightGBM-spatial", "LightGBM-spatial"),
      ("DLinear", "DLinear"), ("LSTM-spatial", "LSTM-spatial"), ("Chronos-2 (ctx 512)", "Chronos-2 (zero-shot)"), ("Chronos-2+cov", "Chronos-2 with covariates"),
      ("AIFS-MOS", "AIFS-MOS"), ("AIFS-MOS+blend", "AIFS-MOS with blend")]
METRIC = {"kelmarsh": ("power_nrmse_pct", "{:.1f}", "min"), "sdwpf": ("CSI", "{:.2f}", "max"),
          "ndbc44025": ("CSI", "{:.2f}", "max"), "nrelm2": ("power_nrmse_pct", "{:.1f}", "min")}
ALAB = {"kelmarsh": "Turbine: power error (\\%)", "sdwpf": "Farm: ramp CSI",
        "ndbc44025": "Buoy: strong-wind CSI", "nrelm2": "Mast: power error (\\%)"}
lines = ["\\begin{tabular}{l" + "r" * (3 * len(DS)) + "}", "\\toprule"]
lines += head(3, [ALAB[d] for d in DS])
lines.append(" & ".join([""] + [H_LABEL[HORIZONS.index(h)] for _ in DS for h in AH]) + " \\\\")
lines.append("\\midrule")
abest = {}
for d in DS:
    col, _, how = METRIC[d]
    for h in AH:
        vals = [cell(d, k, h, app) for k, _ in AM]
        vals = [getattr(v, col) for v in vals if v is not None and np.isfinite(getattr(v, col))]
        abest[(d, h)] = (min if how == "min" else max)(vals)
for key, lab in AM:
    row = [lab]
    for d in DS:
        col, fmt, _ = METRIC[d]
        for h in AH:
            c = cell(d, key, h, app)
            if c is None or not np.isfinite(getattr(c, col)):
                row.append("--")
                continue
            s = fmt.format(getattr(c, col))
            if abs(getattr(c, col) - abest[(d, h)]) < 1e-12:
                s = "\\cellcolor{best}" + s
            row.append(s)
    lines.append(" & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
save("tab_app.tex", lines)

# ---------------------------------------------------------------- Table: probabilistic
p = pd.read_csv(RES / "prob_metrics.csv")
PM = [("LightGBM-CQR", "LightGBM-CQR"), ("LightGBM-ACI", "LightGBM-ACI"), ("Chronos-2", "Chronos-2 (raw)"),
      ("Chronos-2-ACI", "Chronos-2-ACI")]
lines = ["\\begin{tabular}{ll" + "rrr" * len(HORIZONS) + "}", "\\toprule"]
lines.append("\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Model} & " + " & ".join(
    f"\\multicolumn{{3}}{{c}}{{\\textbf{{{h}}}}}" for h in H_LABEL) + " \\\\")
lines.append("".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(HORIZONS))))
lines.append(" & & " + " & ".join(["PICP", "Wink.", "CRPS"] * len(HORIZONS)) + " \\\\")
lines.append("\\midrule")
for d in DS:
    for j, (k, lab) in enumerate(PM):
        row = [SHORT[d] if j == 0 else "", lab]
        for h in HORIZONS:
            r = p[(p.dataset == d) & (p.model == k) & (p.h == h)]
            if r.empty:
                row += ["--"] * 3
                continue
            r = r.iloc[0]
            grp = p[(p.dataset == d) & (p.h == h) & p.model.isin([x for x, _ in PM])]
            w = f"{r.Winkler80:.2f}"
            if abs(r.Winkler80 - grp.Winkler80.min()) < 1e-12:
                w = "\\textbf{" + w + "}"
            c = f"{r.CRPS:.3f}"
            if abs(r.CRPS - grp.CRPS.min()) < 1e-12:
                c = "\\textbf{" + c + "}"
            row += [f"{r.PICP80:.2f}", w, c]
        lines.append(" & ".join(row) + " \\\\")
    if d != DS[-1]:
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]
save("tab_prob.tex", lines)

# ---------------------------------------------------------------- Table: datasets
summ = json.load(open(PROC / "summary.json"))
APP = {"kelmarsh": ("Turbine operation", "Kelmarsh wind farm, UK (onshore)",
                    "Nacelle anemometer, turbine 1 (Senvion MM92, hub 78.5~m)", "\\cite{plumley2022kelmarsh}"),
       "sdwpf": ("Farm dispatch and ramps", "Longyuan farm, China (onshore, 134 turbines)",
                 "Farm-mean nacelle wind speed", "\\cite{zhou2024sdwpf}"),
       "ndbc44025": ("Offshore access", "NDBC buoy 44025, off New York, USA",
                     "Buoy anemometer, about 4~m", "\\cite{ndbc44025}"),
       "nrelm2": ("Hub-height forecasting, complex terrain", "NREL M2 tower, Colorado, USA",
                  "Cup anemometer at 80~m", "\\cite{jager1996m2}")}
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def period(a, b):
    a, b = pd.Timestamp(a), pd.Timestamp(b) - pd.Timedelta(days=1)
    return f"{MON[a.month - 1]} {a.year}--{MON[b.month - 1]} {b.year}" if a.year != b.year else \
        f"{MON[a.month - 1]}--{MON[b.month - 1]} {a.year}"


lines = ["\\begin{tabularx}{\\textwidth}{L{1.9cm}L{2.0cm}XL{2.9cm}L{1.45cm}L{1.45cm}rrrr}", "\\toprule",
         "\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Application} & \\textbf{Site} & \\textbf{Measurement} & "
         "\\textbf{Training} & \\textbf{Test} & \\makecell[r]{\\textbf{Avail.}\\\\\\textbf{(\\%)}} & "
         "\\makecell[r]{\\textbf{Mean}\\\\\\textbf{(m/s)}} & \\makecell[r]{\\textbf{SD}\\\\\\textbf{(m/s)}} & "
         "\\makecell[r]{\\textbf{Test}\\\\\\textbf{origins}} \\\\", "\\midrule"]
for d in DS:
    s0, v, t, e = SPLITS[d]
    lg = json.load(open(RES / "logs" / f"baselines_{d}.json"))
    st = summ[d][str(pd.Timestamp(t).year)]
    trs = lg["train_start"][:10]
    a = APP[d]
    lines.append(f"{SHORT[d]} {a[3]} & {a[0]} & {a[1]} & {a[2]} & {period(trs, v)} & {period(t, e)} & "
                 f"{st['availability_pct']:.1f} & {st['mean']:.2f} & {st['std']:.2f} & {lg['n_test']:,} \\\\")
lines += ["\\bottomrule", "\\end{tabularx}"]
save("tab_datasets.tex", lines)

# ---------------------------------------------------------------- Supplement tables
# Layout: one landscape page per point metric (models x 4 datasets x 4 horizons), short tables for the
# derived scores, and the full record as Supplementary_Data (CSV files and one Excel workbook).
ROOT = Path(__file__).resolve().parents[2]
SUPLAB = dict(ORDER) | {"Chronos-2 (ctx 144)": "Chronos-2 (144-step context)", "IFS-raw": "IFS (raw)",
                        "AIFS-raw": "AIFS (raw)", "PatchTST-mean": "PatchTST (mean anchor)",
                        "PatchTST-last": "PatchTST (last-value anchor)", "LightGBM-dir": "LightGBM with direction",
                        "LightGBM-neigh": "LightGBM with neighbors", "IFS-MOS+blend": "IFS-MOS with blend",
                        "LightGBM-Q": "LightGBM quantile median"}
GROUPS = [("References", ["Persistence", "Climatology", "Blend"]),
          ("Statistical, tree", ["ARIMA", "LightGBM", "LightGBM-res"]),
          ("Deep", ["LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST",
                    "VMD-LSTM-causal", "VMD-LSTM-causal-raw"]),
          ("Spatial", ["LightGBM-spatial", "LSTM-spatial"]),
          ("Foundation", ["Chronos-2 (ctx 512)", "Chronos-2+cov"]),
          ("NWP", ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]),
          ("Variants", ["LightGBM-dir", "LightGBM-neigh", "PatchTST-mean", "PatchTST-last", "Chronos-2 (ctx 144)",
                        "IFS-raw", "AIFS-raw", "IFS-MOS+blend"]),
          ("Leaky", ["VMD-LSTM-leaky", "VMD-LSTM-leaky-direct"])]
MAINSET = [k for k, _ in ORDER if k not in LEAKY]
assert sorted(k for _, g in GROUPS[:6] for k in g) == sorted(MAINSET), "the first six groups must hold the 23 forecasters"
GROUP_OF = {k: g for g, ks in GROUPS for k in ks}
MARK, PHANTOM = "$^{*}$", "\\phantom{$^{*}$}"


def num(x, fmt):
    """Format a number, drop the sign of a zero and typeset a minus sign."""
    s = fmt.format(x)
    if s.lstrip("+-").strip("0.") == "":
        s = s.lstrip("+-")
    return "$-$" + s[1:] if s.startswith("-") else s


def plain(label):
    return label.replace("$^\\ddagger$", " [leaky]")


def wide_point_table(metric, fmt, label, caption, shade=True, dm=False):
    """One landscape page: model groups as rows, 4 datasets x 4 horizons as columns."""
    best = {(d, h): min(getattr(c, metric) for c in (cell(d, k, h) for k in MAINSET) if c is not None)
            for d in DS for h in HORIZONS}
    out = ["\\begin{landscape}", "\\begin{table}[H]", "\\centering", "\\footnotesize",
           "\\setlength{\\tabcolsep}{3.4pt}", f"\\caption{{{caption}}}\\label{{{label}}}",
           "\\begin{tabular}{ll" + "r" * (4 * len(DS)) + "}", "\\toprule",
           "\\rowcolor{hdr}\\textbf{Group} & \\textbf{Model} & " + " & ".join(
               f"\\multicolumn{{4}}{{c}}{{\\textbf{{{SHORT[d]}}}}}" for d in DS) + " \\\\",
           "".join(f"\\cmidrule(lr){{{3 + 4 * i}-{6 + 4 * i}}}" for i in range(len(DS))),
           " & & " + " & ".join(h for _ in DS for h in H_LABEL) + " \\\\"]
    for gname, keys in GROUPS:
        rows = [k for k in keys if any(cell(d, k, h) is not None for d in DS for h in HORIZONS)]
        out.append("\\midrule")
        for i, k in enumerate(rows):
            row = [gname if i == 0 else "", SUPLAB[k]]
            for d in DS:
                for h in HORIZONS:
                    c = cell(d, k, h)
                    if c is None:
                        row.append(missing_mark(d, k, h) + (PHANTOM if dm else ""))
                        continue
                    s = num(getattr(c, metric), fmt)
                    if dm:
                        ref = cell(d, "Persistence", h)
                        sig = (k not in LEAKY and k != "Persistence" and np.isfinite(c.dm_p_holm)
                               and c.dm_p_holm < 0.05 and c.RMSE < ref.RMSE)
                        s += MARK if sig else PHANTOM
                    if shade and k in MAINSET and fmt.format(getattr(c, metric)) == fmt.format(best[(d, h)]):
                        s = "\\cellcolor{best}" + s
                    row.append(s)
            out.append(" & ".join(row) + " \\\\")
    return out + ["\\bottomrule", "\\end{tabular}", "\\end{table}", "\\end{landscape}"]


# numbers that the captions and the main text quote
nonleaky = m[~m.model.isin(LEAKY) & (m.n_seeds > 1)]
max_sd = float(nonleaky.RMSE_sd.max())
mae_diff = [(d, h) for d in DS for h in HORIZONS
            if m[(m.dataset == d) & (m.h == h) & m.model.isin(MAINSET)].set_index("model").RMSE.idxmin()
            != m[(m.dataset == d) & (m.h == h) & m.model.isin(MAINSET)].set_index("model").MAE.idxmin()]
mae_winners = sorted({m[(m.dataset == d) & (m.h == h) & m.model.isin(MAINSET)].set_index("model").MAE.idxmin()
                      for d, h in mae_diff})
write_json(RES / "supp_numbers.json", {"max_seed_sd_leakfree": round(max_sd, 3), "n_mae_best_differs": len(mae_diff),
                                       "mae_diff_cells": [f"{d} {h}" for d, h in mae_diff],
                                       "mae_winners_in_those_cells": mae_winners})

SYMBOLS = ("Variants are ablations and alternative settings outside the main comparison. Rows marked $^\\ddagger$ "
           "decompose the whole series and draw on future values, so these rows are not valid forecasts. A dash marks "
           "a model that needs inputs the dataset lacks, and n/r marks a model that was not run at that horizon.")
save("supp_rmse.tex", wide_point_table(
    "RMSE", "{:.3f}", "tab:s_rmse",
    "Test RMSE (m/s) of every model. Shading marks the lowest RMSE among the 23 leakage-free forecasters in "
    "each column. An asterisk marks a lower squared error than persistence with a Holm-adjusted DM "
    "$p$-value below 0.05. Deep models give the mean over five seeds, and the seed standard deviation of a "
    f"leakage-free model stayed at or below {max_sd:.3f}~m/s. " + SYMBOLS, dm=True))
save("supp_mae.tex", wide_point_table(
    "MAE", "{:.3f}", "tab:s_mae",
    "Test MAE (m/s) of every model. Shading marks the lowest MAE among the 23 leakage-free forecasters in each "
    f"column. The best model by MAE differed from the best by RMSE in {len(mae_diff)} of the 16 columns. MAE rewards "
    "a forecast of the median and RMSE a forecast of the mean. Symbols follow Table~\\ref{tab:s_rmse}."))
save("supp_bias.tex", wide_point_table(
    "bias", "{:+.3f}", "tab:s_bias",
    "Mean error (forecast minus observation, m/s) of every model. Positive values mark forecasts that ran too high "
    "on average. Symbols follow Table~\\ref{tab:s_rmse}.", shade=False))
for old in ("supp_dm.tex",):
    if (TAB / old).exists():
        (TAB / old).unlink()

# ---- seasons: persistence and the models the main text discusses, seasons as column groups
se = pd.read_csv(RES / "seasons.csv")
SEAS = ["DJF", "MAM", "JJA", "SON"]
SEAS_M = ["Persistence", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "DLinear", "Chronos-2 (ctx 512)",
          "AIFS-MOS+blend"]
out = ["\\begin{table}[H]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.4pt}",  # landscape set in the .tex
       "\\caption{Test RMSE (m/s) by meteorological season of the forecast origin for persistence and up to seven other "
       "models. DJF denotes December to February, MAM March to May, JJA June to August and SON September to November. "
       "Shading marks the lowest RMSE of the listed models in each column of a dataset. The SDWPF test period runs "
       "from August to December, so it has no spring values. The data workbook lists every model together with its skill "
       "over persistence and over the blend reference.}\\label{tab:s_season}",
       "\\begin{tabular}{ll" + "r" * 16 + "}", "\\toprule",
       "\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Model} & " + " & ".join(
           f"\\multicolumn{{4}}{{c}}{{\\textbf{{{s}}}}}" for s in SEAS) + " \\\\",
       "".join(f"\\cmidrule(lr){{{3 + 4 * i}-{6 + 4 * i}}}" for i in range(4)),
       " & & " + " & ".join(h for _ in SEAS for h in H_LABEL) + " \\\\"]
for d in DS:
    sub = se[se.dataset == d]
    models = [k for k in SEAS_M if (sub.model == k).any()]
    sbest = {(s, h): sub[(sub.season == s) & (sub.horizon == h) & sub.model.isin(models)].RMSE.min()
             for s in SEAS for h in H_LABEL}
    out.append("\\midrule")
    for i, k in enumerate(models):
        row = [SHORT[d] if i == 0 else "", SUPLAB[k]]
        for s in SEAS:
            for h in H_LABEL:
                x = sub[(sub.model == k) & (sub.season == s) & (sub.horizon == h)]
                if x.empty:
                    row.append("--")
                    continue
                v = float(x.iloc[0].RMSE)
                row.append(("\\cellcolor{best}" if f"{v:.2f}" == f"{sbest[(s, h)]:.2f}" else "") + f"{v:.2f}")
        out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
save("supp_seasons.tex", out)

# ---- application scores: power error and event detection at all four horizons for the models of the main table
POWER = [("kelmarsh", "Kelmarsh turbine"), ("nrelm2", "NREL M2 mast")]
out = ["\\begin{table}[H]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
       "\\caption{Power RMSE in percent of the rated 2,050~kW at all four horizons. Forecasts pass through the empirical "
       "power curve of Kelmarsh turbine 1, and the mast uses the same curve as a reference turbine. Shading marks the "
       "lowest value in each column, and a dash marks a model that was not run for that dataset or horizon. The data "
       "file lists every model.}\\label{tab:s_power}",
       "\\begin{tabular}{l" + "r" * 8 + "}", "\\toprule",
       "\\rowcolor{hdr}\\textbf{Model} & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{\\textbf{{{n}}}}}" for _, n in POWER)
       + " \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
       " & " + " & ".join(h for _ in POWER for h in H_LABEL) + " \\\\", "\\midrule"]
pbest = {(d, h): app[(app.dataset == d) & (app.horizon == h) & app.model.isin([k for k, _ in AM])].power_nrmse_pct.min()
         for d, _ in POWER for h in H_LABEL}
for k, lab in AM:
    row = [SUPLAB.get(k, lab)]
    for d, _ in POWER:
        for h in H_LABEL:
            x = app[(app.dataset == d) & (app.model == k) & (app.horizon == h)]
            if x.empty or not np.isfinite(x.iloc[0].power_nrmse_pct):
                row.append("--")
                continue
            v = float(x.iloc[0].power_nrmse_pct)
            row.append(("\\cellcolor{best}" if f"{v:.1f}" == f"{pbest[(d, h)]:.1f}" else "") + f"{v:.1f}")
    out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

EVENTS = [("sdwpf", "SDWPF farm: ramps"), ("ndbc44025", "NDBC 44025 buoy: strong winds")]
out += ["", "\\begin{table}[H]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}",
        "\\caption{Event scores at all four horizons. A ramp on the farm is a change in wind speed over the lead time above the 90th "
        "percentile of such changes in the training data, and a forecast ramp counts as a hit when its direction matches. A strong wind at the buoy exceeds the 90th percentile of the "
        "data before the test period. Shading marks the highest CSI in each column of a dataset. A dash marks a "
        "horizon without forecasts or a FAR that is undefined because the model forecast no event.}\\label{tab:s_events}",
        "\\begin{tabular}{l" + "rrr" * 4 + "}", "\\toprule",
        "\\rowcolor{hdr}\\textbf{Model} & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{h}}}}}" for h in H_LABEL)
        + " \\\\", "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
        " & " + " & ".join(["POD", "FAR", "CSI"] * 4) + " \\\\"]
for d, title in EVENTS:
    out += ["\\midrule", f"\\multicolumn{{13}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
    sub = app[(app.dataset == d) & app.model.isin([k for k, _ in AM])]
    cbest = {h: sub[sub.horizon == h].CSI.max() for h in H_LABEL}
    for k, lab in AM:
        r = sub[sub.model == k]
        if r.empty:
            continue
        row = [SUPLAB.get(k, lab)]
        for h in H_LABEL:
            x = r[r.horizon == h]
            if x.empty:
                row += ["--"] * 3
                continue
            x = x.iloc[0]
            row += ["--" if not np.isfinite(x[c]) else f"{x[c]:.2f}" for c in ("POD", "FAR")]
            csi = "--" if not np.isfinite(x.CSI) else f"{x.CSI:.2f}"
            if np.isfinite(x.CSI) and f"{x.CSI:.2f}" == f"{cbest[h]:.2f}":
                csi = "\\cellcolor{best}" + csi
            row.append(csi)
        out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
save("supp_app.tex", out)

# ---- probabilistic: interval scores per variant, quantile scores once per model
PV = [("LightGBM", "LightGBM (raw)"), ("LightGBM-CQR", "LightGBM-CQR"), ("LightGBM-ACI", "LightGBM-ACI"),
      ("LightGBM-ACI-0.001", "LightGBM-ACI, $\\gamma=0.001$"), ("LightGBM-ACI-0.02", "LightGBM-ACI, $\\gamma=0.02$"),
      ("Chronos-2", "Chronos-2 (raw)"), ("Chronos-2-CQR", "Chronos-2-CQR"), ("Chronos-2-ACI", "Chronos-2-ACI"),
      ("Chronos-2-ACI-0.001", "Chronos-2-ACI, $\\gamma=0.001$"), ("Chronos-2-ACI-0.02", "Chronos-2-ACI, $\\gamma=0.02$")]
for d in DS:  # calibration must leave the quantile scores unchanged, or the short table below would mislead
    for h in HORIZONS:
        for fam in ("LightGBM", "Chronos-2"):
            g = p[(p.dataset == d) & (p.h == h) & p.model.str.startswith(fam)]
            assert g.CRPS.max() - g.CRPS.min() < 1e-9 and g.pinball.max() - g.pinball.min() < 1e-9, (d, h, fam)
out = ["\\begin{table}[H]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.4pt}",
       "\\caption{Scores of the 80\\% prediction intervals of LightGBM and Chronos-2. PICP is the coverage, PINAW the "
       "width normalized by the range of the test observations and Winkler the interval score in m/s. CQR calibrates the raw "
       "quantiles once on the validation months, and ACI adapts them online with the step size $\\gamma=0.005$ unless "
       "the name states another. Shading marks the lowest Winkler score for each dataset and horizon.}\\label{tab:s_prob}",
       "\\begin{tabular}{l" + "rrr" * 4 + "}", "\\toprule",
       "\\rowcolor{hdr}\\textbf{Variant} & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{h}}}}}" for h in H_LABEL)
       + " \\\\", "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
       " & " + " & ".join(["PICP", "PINAW", "Winkler"] * 4) + " \\\\"]
for d in DS:
    out += ["\\midrule", f"\\multicolumn{{13}}{{@{{}}l}}{{\\textit{{{SHORT[d]}}}}} \\\\"]
    sub = p[(p.dataset == d) & p.model.isin([k for k, _ in PV])]
    wbest = {h: sub[sub.h == h].Winkler80.min() for h in HORIZONS}
    for k, lab in PV:
        row = [lab]
        for h in HORIZONS:
            x = sub[(sub.model == k) & (sub.h == h)]
            if x.empty:
                row += ["--"] * 3
                continue
            x = x.iloc[0]
            w = f"{x.Winkler80:.2f}"
            if f"{x.Winkler80:.2f}" == f"{wbest[h]:.2f}":
                w = "\\cellcolor{best}" + w
            row += [f"{x.PICP80:.2f}", f"{x.PINAW80:.3f}", w]
        out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
out += ["", "\\begin{table}[H]", "\\centering", "\\footnotesize",
        "\\caption{Quantile scores of LightGBM and Chronos-2. CRPS is approximated from the 19 quantiles, and the "
        "pinball loss is averaged over the 10\\%, 50\\% and 90\\% quantiles. Calibration changes the interval bounds "
        "alone, so these scores hold for every variant of a model. Shading marks the lower CRPS for each dataset and "
        "horizon.}\\label{tab:s_quant}",
        "\\begin{tabular}{ll" + "rr" * 4 + "}", "\\toprule",
        "\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Model} & " + " & ".join(
            f"\\multicolumn{{2}}{{c}}{{\\textbf{{{h}}}}}" for h in H_LABEL) + " \\\\",
        "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(4)),
        " & & " + " & ".join(["CRPS", "Pinball"] * 4) + " \\\\"]
for d in DS:
    out.append("\\midrule")
    for j, (k, lab) in enumerate((("LightGBM", "LightGBM"), ("Chronos-2", "Chronos-2"))):
        row = [SHORT[d] if j == 0 else "", lab]
        for h in HORIZONS:
            g = p[(p.dataset == d) & (p.h == h) & p.model.isin(["LightGBM", "Chronos-2"])]
            x = g[g.model == k].iloc[0]
            c = f"{x.CRPS:.3f}"
            if f"{x.CRPS:.3f}" == f"{g.CRPS.min():.3f}":
                c = "\\cellcolor{best}" + c
            row += [c, f"{x.pinball:.3f}"]
        out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
save("supp_prob.tex", out)

# ---- run times
rt = []
for d in DS:
    lg = json.load(open(RES / "logs" / f"baselines_{d}.json"))
    for k, v in lg.get("sec", {}).items():
        rt.append(dict(dataset=d, model=k, sec=v, kind="CPU (4 threads)"))
    f = RES / "logs" / f"deep_{d}.json"
    if f.exists():
        dl = json.load(open(f))
        for k in sorted({x.split("__")[0] for x in dl}):
            secs = [v["sec"] for x, v in dl.items() if x.split("__")[0] == k]
            eps = [v["epochs"] for x, v in dl.items() if x.split("__")[0] == k]
            par = [v["params"] for x, v in dl.items() if x.split("__")[0] == k][0]
            rt.append(dict(dataset=d, model=k, sec=float(np.mean(secs)), kind="GPU, per seed",
                           epochs=float(np.mean(eps)), params=par))
cf = RES / "logs" / "chronos.json"
if cf.exists():
    for k, v in json.load(open(cf)).items():
        if "__" in k:
            d, c = k.split("__")
            rt.append(dict(dataset=d, model=f"Chronos-2 ({c})", sec=v["sec"], kind="GPU, inference"))
rt = pd.DataFrame(rt)
rt.to_csv(RES / "runtimes.csv", index=False)
RTLAB = {"reference": "Persistence, climatology, blend", "LightGBM-Q": "LightGBM quantiles (76 models)",
         "LightGBM-spatial (3 variants)": "LightGBM-spatial and its two ablations",
         "NWP models": "NWP models (MOS and LightGBM with NWP)", "Chronos-2 (ctx512)": "Chronos-2 (zero-shot)",
         "Chronos-2 (ctx144)": "Chronos-2 (144-step context)", "Chronos-2 (cov)": "Chronos-2 with covariates"}
RT_ORDER = ["reference", "ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial", "LightGBM-spatial (3 variants)",
            "LightGBM-Q", "LSTM", "LSTM-res", "LSTM-spatial", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST-mean",
            "PatchTST-last", "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "VMD-LSTM-leaky", "VMD-LSTM-leaky-direct",
            "Chronos-2 (ctx512)", "Chronos-2 (ctx144)", "Chronos-2 (cov)", "NWP models"]
rt["model_name"] = rt.model.map(lambda k: RTLAB.get(k, SUPLAB.get(k, k)))
piv = rt.pivot_table(index="model", columns="dataset", values="sec", aggfunc="first")
order = [k for k in RT_ORDER if k in piv.index] + [k for k in piv.index if k not in RT_ORDER]
lines = ["\\begin{tabular}{l" + "r" * len(DS) + "r}", "\\toprule",
         "\\rowcolor{hdr}\\textbf{Model} & " + " & ".join(f"\\textbf{{{SHORT[d].split()[-1].capitalize()}}}" for d in DS)
         + " & \\textbf{Parameters} \\\\", "\\midrule"]
for k in order:
    par = rt[(rt.model == k) & rt.params.notna()].params if "params" in rt else pd.Series(dtype=float)
    lines.append(" & ".join([RTLAB.get(k, SUPLAB.get(k, k))] + [
        "--" if not np.isfinite(piv.loc[k].get(d, np.nan)) else f"{piv.loc[k][d]:,.0f}" for d in DS]
        + ["--" if par.empty else f"{int(par.iloc[0]):,}"]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
save("supp_runtime.tex", lines)

# ---- robustness, NWP versions and wind regimes
out = ["{\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{longtable}{llp{3.4cm}rrcc}",
       "\\caption{Robustness of the main findings. Best: lowest RMSE among the 23 leakage-free forecasters. Skill: gain "
       "over persistence and over the blend reference in percent with 95\\% stationary block-bootstrap intervals over "
       "days. MCS: size of the 90\\% model confidence set with mean blocks of 3, 5 and 10 days. Sig.: models with a "
       "lower RMSE than persistence whose gain was significant at the 5\\% level after Holm adjustment, out of all "
       "models with a lower RMSE.}\\label{tab:s_robust}\\\\"]
hdr = ("\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Horizon} & \\textbf{Best model} & \\textbf{Skill, persistence} & "
       "\\textbf{Skill, blend} & \\textbf{MCS} & \\textbf{Sig.} \\\\")
out += ["\\toprule", hdr, "\\endfirsthead", "\\toprule", hdr, "\\endhead", "\\midrule"]
for d in DS:
    for h, hl in zip(HORIZONS, H_LABEL):
        sub = m[(m.dataset == d) & (m.h == h) & m.model.isin(MAINSET)]
        b = sub.loc[sub.RMSE.idxmin()]
        better = sub[(sub.model != "Persistence") & (sub.RMSE < float(sub[sub.model == "Persistence"].RMSE.iloc[0]))]
        nsig = int((better.dm_p_holm < 0.05).sum())
        sizes = "/".join(str(int(sub[c].sum())) for c in ("in_mcs_b3", "in_mcs", "in_mcs_b10"))
        pc = lambda x: num(100 * x, "{:.1f}")
        out.append(f"{SHORT[d] if h == HORIZONS[0] else ''} & {hl} & {SUPLAB.get(b.model, b.model)} & "
                   f"{pc(b.skill_pool)} [{pc(b.skill_lo)}, {pc(b.skill_hi)}] & "
                   f"{pc(b.skill_blend)} [{pc(b.skill_blend_lo)}, {pc(b.skill_blend_hi)}] & {sizes} & {nsig}/{len(better)}"
                   + (" \\\\*" if h != HORIZONS[-1] else " \\\\"))  # page breaks only between datasets
    if d != DS[-1]:
        out.append("\\midrule")
out += ["\\bottomrule", "\\end{longtable}", "}"]

nv = pd.read_csv(RES / "nwp_versions.csv")
if not nv.empty:
    out += ["", "\\begin{table}[H]", "\\centering", "\\small",
            "\\caption{NWP-based forecasts before and after the switch to the operational AIFS on 18 February 2025 "
            "(RMSE in m/s, test year 2025).}\\label{tab:s_nwpver}",
            "\\begin{tabular}{lllrrrr}", "\\toprule",
            "\\rowcolor{hdr}\\textbf{Dataset} & \\textbf{Horizon} & \\textbf{Period} & \\textbf{IFS-MOS} & "
            "\\textbf{AIFS-MOS} & \\textbf{AIFS-MOS with blend} & \\textbf{Blend reference} \\\\", "\\midrule"]
    for d in ("ndbc44025", "nrelm2"):
        for hl in ("6 h", "24 h"):
            for per in ("experimental AIFS period", "operational AIFS period"):
                g = nv[(nv.dataset == d) & (nv.horizon == hl) & (nv.period == per)]
                if g.empty:
                    continue
                val = lambda k: f"{g[g.model == k].RMSE.iloc[0]:.2f}" if (g.model == k).any() else "--"
                out.append(f"{SHORT[d]} & {hl} & {per.split()[0]} & {val('IFS-MOS')} & {val('AIFS-MOS')} & "
                           f"{val('AIFS-MOS+blend')} & {g.RMSE_blend.iloc[0]:.2f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

rg = pd.read_csv(RES / "regimes.csv")
RM = ["Persistence", "Blend", "ARIMA", "DLinear", "LightGBM-res", "LightGBM-spatial", "Chronos-2 (ctx 512)",
      "AIFS-MOS+blend"]
RMHEAD = {"Persistence": "Persistence", "Blend": "\\makecell[r]{Blend\\\\reference}", "ARIMA": "ARIMA",
          "DLinear": "DLinear", "LightGBM-res": "\\makecell[r]{LightGBM-\\\\res}",
          "LightGBM-spatial": "\\makecell[r]{LightGBM-\\\\spatial}", "Chronos-2 (ctx 512)": "\\makecell[r]{Chronos-2\\\\(zero-shot)}",
          "AIFS-MOS+blend": "\\makecell[r]{AIFS-MOS\\\\with blend}"}
REG = [("calm (<4 m/s)", "$<$4"), ("moderate (4-12 m/s)", "4--12"), ("strong (>=12 m/s)", "$\\geq$12")]
out += ["", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{longtable}{ll" + "r" * len(RM) + "}",
        "\\caption{RMSE (m/s) by the observed wind speed at the target time, at 1 and 24 hours. The regimes are calm "
        "below 4~m/s, moderate from 4 to 12~m/s and strong at 12~m/s or more. Shading marks the lowest RMSE in each "
        "row, and a dash marks a model that was not run for that dataset or horizon.}\\label{tab:s_regime}\\\\",
        "\\toprule", "\\rowcolor{hdr}\\textbf{Horizon} & \\makecell[l]{\\textbf{Regime}\\\\\\textbf{(m/s)}} & " +
        " & ".join(f"\\textbf{{{RMHEAD[k]}}}" for k in RM) + " \\\\", "\\endhead"]
for d in DS:
    out += ["\\midrule", f"\\multicolumn{{{2 + len(RM)}}}{{@{{}}l}}{{\\textit{{{SHORT[d]}}}}} \\\\*"]
    blk = []
    for hl in ("1 h", "24 h"):
        first = True
        for reg, regtex in REG:
            g = rg[(rg.dataset == d) & (rg.horizon == hl) & (rg.regime == reg)]
            if g.empty:
                continue
            vals = {k: float(g[g.model == k].RMSE.iloc[0]) for k in RM if (g.model == k).any()}
            lo = min(vals.values())
            cells = [("--" if k not in vals else ("\\cellcolor{best}" if f"{vals[k]:.2f}" == f"{lo:.2f}" else "") + f"{vals[k]:.2f}")
                     for k in RM]
            blk.append(f"{hl if first else ''} & {regtex} & " + " & ".join(cells))
            first = False
    out += [r + " \\\\*" for r in blk[:-1]] + [blk[-1] + " \\\\"]  # page breaks only between datasets
out += ["\\bottomrule", "\\end{longtable}", "}"]
save("supp_robust.tex", out)

# ---------------------------------------------------------------- Supplementary Data (CSV files and one workbook)
DATA = ROOT / "Supplementary_Data"
DATA.mkdir(exist_ok=True)
PROB_LAB = dict(PV)


def tidy(df, labels=None):
    df = df.copy()
    lab = labels or (lambda k: plain(SUPLAB.get(k, k)))
    df.insert(1, "dataset_name", df.dataset.map(SHORT))
    df.insert(3, "model_name", df.model.map(lab))
    df.insert(4, "group", df.model.map(lambda k: GROUP_OF.get(k, "Other")))
    return df


fx12 = pd.read_csv(RES / "r3rev" / "events_fixed12.csv")   # written by r3rev_fixed_events.py (run before this script)
C_ID = [("dataset", "Dataset identifier in the code", ""), ("dataset_name", "Dataset name used in the paper", ""),
        ("model", "Model identifier in the code", ""), ("model_name", "Model name used in the paper", ""),
        ("group", "Model group of Table C.1: the first six hold the 23 leakage-free forecasters; Variants are "
                  "ablations and alternative settings; Leaky rows decompose the whole series and are not valid "
                  "forecasts; Other marks models used for intervals alone", ""),
        ("horizon", "Lead time", ""), ("h", "Lead time in 10-minute steps", "steps")]
SHEETS = {
    "point_forecasts": (tidy(m), "Point-forecast scores over the whole test period (Tables C.1 to C.3 and C.9)", C_ID + [
        ("MAE", "Mean absolute error, mean over seeds", "m/s"), ("RMSE", "Root mean square error, mean over seeds", "m/s"),
        ("RMSE_sd", "Standard deviation of the RMSE over seeds (0 for single runs)", "m/s"),
        ("bias", "Mean error, forecast minus observation", "m/s"),
        ("skill", "1 - RMSE / RMSE of persistence", "fraction"),
        ("skill_pool", "Skill over persistence from squared errors pooled over seeds", "fraction"),
        ("skill_lo", "Lower end of the 95% stationary-bootstrap interval of skill_pool (blocks of days, mean 5 days)", "fraction"),
        ("skill_hi", "Upper end of the same interval", "fraction"),
        ("skill_blend", "Skill over the blend reference, pooled over seeds", "fraction"),
        ("skill_blend_lo", "Lower end of its 95% bootstrap interval", "fraction"),
        ("skill_blend_hi", "Upper end of its 95% bootstrap interval", "fraction"),
        ("dm_stat", "Diebold-Mariano statistic against persistence on daily mean squared errors", ""),
        ("dm_p", "Two-sided p-value of the DM test", ""), ("dm_days", "Days used by the DM test", "days"),
        ("dm_lag", "Newey-West lag of the DM test", "days"), ("n_seeds", "Number of seeds", ""),
        ("dm_p_holm", "DM p-value after Holm adjustment over the models of the dataset and horizon", ""),
        ("in_mcs", "Member of the 90% model confidence set (mean block 5 days); empty outside the main comparison", ""),
        ("mcs_p", "MCS p-value", ""), ("in_mcs_b3", "Member of the MCS with mean blocks of 3 days", ""),
        ("in_mcs_b10", "Member of the MCS with mean blocks of 10 days", ""),
        ("n_days", "Days in the MCS loss series", "days"), ("n_candidates", "Models that entered the MCS", "")]),
    "point_forecasts_by_seed": (tidy(pd.read_csv(RES / "metrics_by_seed.csv")), "Point-forecast scores of every seed",
        C_ID + [("seed", "Seed index", ""), ("MAE", "Mean absolute error", "m/s"), ("RMSE", "Root mean square error", "m/s"),
                ("bias", "Mean error, forecast minus observation", "m/s"), ("skill", "1 - RMSE / RMSE of persistence", "fraction")]),
    "seasons": (tidy(se.assign(skill_persistence=1 - se.RMSE / se.RMSE_persistence, skill_blend=1 - se.RMSE / se.RMSE_blend)),
                "RMSE by meteorological season of the forecast origin (Table C.4); seasons with fewer than 1,000 origins are left out",
                C_ID[:-1] + [("season", "DJF, MAM, JJA or SON", ""), ("n", "Forecast origins in the season", ""),
                             ("RMSE", "RMSE in the season, mean over seeds", "m/s"),
                             ("RMSE_persistence", "RMSE of persistence in the season", "m/s"),
                             ("RMSE_blend", "RMSE of the blend reference in the season", "m/s"),
                             ("skill_persistence", "1 - RMSE / RMSE_persistence", "fraction"),
                             ("skill_blend", "1 - RMSE / RMSE_blend", "fraction")]),
    "wind_regimes": (tidy(rg.assign(skill_persistence=1 - rg.RMSE / rg.RMSE_persistence)),
                     "RMSE by the observed wind speed at the target time (Table C.11); regimes with fewer than 200 origins are left out",
                     C_ID[:-1] + [("regime", "Calm below 4 m/s, moderate 4 to 12 m/s, strong 12 m/s or more", ""),
                                  ("n", "Forecast origins in the regime", ""), ("RMSE", "RMSE in the regime, mean over seeds", "m/s"),
                                  ("RMSE_persistence", "RMSE of persistence in the regime", "m/s"),
                                  ("bias", "Mean error in the regime", "m/s"),
                                  ("skill_persistence", "1 - RMSE / RMSE_persistence", "fraction")]),
    "application_scores": (tidy(app), "Application scores (Tables C.5 and C.6)", C_ID[:-1] + [
        ("power_nrmse_pct", "RMSE of power through the empirical power curve, mean over seeds (turbine and mast)", "% of 2,050 kW"),
        ("bias", "Mean error of wind speed (turbine and mast)", "m/s"),
        ("threshold", "Ramp threshold for this lead time on the farm, or strong-wind threshold at the buoy", "m/s"),
        ("event_rate", "Share of test origins with an observed event", "fraction"),
        ("forecast_rate", "Share of test origins with a forecast event, mean over seeds", "fraction"),
        ("POD", "Probability of detection, mean over seeds", "fraction"),
        ("FAR", "False alarm ratio, mean over seeds; empty when no event was forecast", "fraction"),
        ("CSI", "Critical success index, mean over seeds", "fraction")]),
    "application_scores_fixed12": (tidy(fx12), "Strong-wind detection at the buoy with a fixed threshold of 12 m/s (Section 7.4, "
        "robustness check; computed by r3rev_fixed_events.py from the saved forecasts, same seeds and masks as application_scores)",
        C_ID[:-1] + [
        ("threshold", "Fixed strong-wind threshold", "m/s"),
        ("event_rate", "Share of test origins with an observed event (wind speed at the target time of 12 m/s or more)", "fraction"),
        ("forecast_rate", "Share of test origins with a forecast event, mean over seeds", "fraction"),
        ("POD", "Probability of detection, mean over seeds", "fraction"),
        ("FAR", "False alarm ratio, mean over seeds; empty when no event was forecast", "fraction"),
        ("CSI", "Critical success index, mean over seeds", "fraction"),
        ("n_origins", "Test origins scored", ""), ("n_events", "Test origins with an observed event", "")]),
    "probabilistic_scores": (tidy(p, labels=lambda k: plain(PROB_LAB.get(k, k)).replace("$\\gamma=", "gamma=").replace("$", "")),
                             "Scores of the 80% intervals and of the quantiles (Tables C.7 and C.8)", C_ID + [
        ("PICP80", "Coverage of the 80% interval", "fraction"),
        ("PINAW80", "Mean width of the 80% interval divided by the range of the test observations", "fraction"),
        ("Winkler80", "Winkler interval score of the 80% interval", "m/s"),
        ("CRPS", "Continuous ranked probability score from the 19 quantiles", "m/s"),
        ("pinball", "Pinball loss averaged over the 10%, 50% and 90% quantiles", "m/s"),
        ("PICP80_DJF", "Coverage in December to February; empty with fewer than 1,000 origins", "fraction"),
        ("PICP80_MAM", "Coverage in March to May", "fraction"), ("PICP80_JJA", "Coverage in June to August", "fraction"),
        ("PICP80_SON", "Coverage in September to November", "fraction")]),
    "nwp_versions": (tidy(nv), "NWP-based forecasts before and after the switch to the operational AIFS on 18 February 2025 (Table C.10)",
                     C_ID[:-1] + [("period", "Experimental or operational AIFS period of the target time", ""),
                                  ("n", "Target times in the period", ""), ("RMSE", "RMSE of the first run", "m/s"),
                                  ("RMSE_persistence", "RMSE of persistence in the period", "m/s"),
                                  ("RMSE_blend", "RMSE of the blend reference in the period", "m/s")]),
    "runtimes": (rt.assign(dataset_name=rt.dataset.map(SHORT))[["dataset", "dataset_name", "model", "model_name", "sec", "kind", "epochs", "params"]],
                 "Wall-clock time (Table B.2)", [C_ID[0], C_ID[1], C_ID[2], C_ID[3],
                 ("sec", "Wall-clock time; deep models per seed", "s"), ("kind", "Hardware and scope of the time", ""),
                 ("epochs", "Mean epochs until early stopping (deep models)", ""), ("params", "Trainable parameters (deep models)", "")]),
}
dict_rows = []
for name, (df, desc, cols) in SHEETS.items():
    documented = [c for c, _, _ in cols]
    missing = [c for c in df.columns if c not in documented]
    assert not missing, f"{name}: undocumented columns {missing}"
    df[documented].to_csv(DATA / f"{name}.csv", index=False)
    dict_rows += [dict(sheet=name, column=c, description=t, unit=u) for c, t, u in cols]
readme = ["# Supplementary Data", "",
          "Results of the benchmark in \"Wind Speed Forecasting Across Time Horizons: A Critical Review and a "
          "Leakage-Free Benchmark\". Each CSV file below is also a sheet of Supplementary_Data.xlsx. The appendix tables "
          "of the paper show selected rows of these files. All numbers come from the test periods described in "
          "Section 7 of the paper. benchmark/code/make_tables.py writes every file.", ""]
for name, (df, desc, cols) in SHEETS.items():
    readme += [f"## {name}.csv", "", f"{desc}. {len(df):,} rows.", "", "| Column | Description | Unit |", "|---|---|---|"]
    readme += [f"| {c} | {t} | {u} |" for c, t, u in cols] + [""]
(DATA / "README.md").write_text("\n".join(readme), encoding="utf-8")
def write_xlsx_plain(path, sheets):
    """Fallback when openpyxl is not installed: a plain workbook (no styles) from zipfile and XML.
    sheets = [(name, DataFrame)]; NaN and None become empty cells; numbers and booleans keep their type."""
    import re, zipfile
    from xml.sax.saxutils import escape
    bad = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def col(i):
        s = ""
        i += 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        return s

    def cell(r, c, v):
        ref = f"{col(c)}{r}"
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return f'<c r="{ref}" t="b"><v>{int(v)}</v></c>'
        if isinstance(v, (int, float, np.integer, np.floating)):
            return f'<c r="{ref}"><v>{repr(float(v)) if isinstance(v, (float, np.floating)) else int(v)}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(bad.sub("", str(v)))}</t></is></c>'

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(len(sheets))) + "</Types>")
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{escape(n)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, (n, _) in enumerate(sheets)) + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(sheets))) + "</Relationships>")
        for i, (n, df) in enumerate(sheets):
            rows = ["".join(cell(1, c, h) for c, h in enumerate(df.columns))]
            for r, vals in enumerate(df.itertuples(index=False, name=None), start=2):
                rows.append("".join(cell(r, c, v) for c, v in enumerate(vals)))
            body = "".join(f'<row r="{k + 1}">{x}</row>' for k, x in enumerate(rows))
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + body + "</sheetData></worksheet>")


book = [("contents", pd.DataFrame([{"sheet": k, "description": v[1], "rows": len(v[0])} for k, v in SHEETS.items()])),
        ("column_dictionary", pd.DataFrame(dict_rows))]
book += [(name[:31], df[[c for c, _, _ in cols]]) for name, (df, _, cols) in SHEETS.items()]
try:
    import openpyxl  # noqa: F401
    from openpyxl.styles import Alignment, Border, Font, Side
    with pd.ExcelWriter(DATA / "Supplementary_Data.xlsx", engine="openpyxl") as xw:
        for sheet_name, sheet_df in book:
            sheet_df.to_excel(xw, sheet_name=sheet_name, index=False)
        # header style of pandas 2 (bold, thin border, centered); pandas 3 no longer applies it
        thin = Side(style="thin")
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
                cell.alignment = Alignment(horizontal="center", vertical="top")
except ImportError:
    write_xlsx_plain(DATA / "Supplementary_Data.xlsx", book)
print("tables written:", sorted(x.name for x in TAB.glob("*.tex")))
print("data files:", sorted(x.name for x in DATA.iterdir()))
print("supp numbers:", json.load(open(RES / "supp_numbers.json")))
