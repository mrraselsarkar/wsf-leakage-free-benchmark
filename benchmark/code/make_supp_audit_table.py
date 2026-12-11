"""Per-study appraisal table of Appendix A (tables/supp_coding_table.tex) from bib_sources/audit.json.
Citations are written as 'Author et al. (Year)' as in the former supplement; Section 6.3 of the paper cites every study.
Usage: python -I make_supp_audit_table.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
a = {p["key"]: p for p in json.load(open(ROOT / "bib_sources" / "audit.json", encoding="utf-8"))["papers"]}
X = "--"
ROWS = [  # key, horizon (resolution), model family, persistence, m/s, test, decomposition, code/data (final codes)
    ("elkenawy2023feature", "n.s. (hourly)", "MLP, KNN and LSTM ensemble with metaheuristic", X, X, "ANOVA, Wilcoxon", "None", "Data"),
    ("barjasteh2024hybrid", "n.s. (hourly)", "Wavelet transform with BiLSTM and BiGRU stacking", X, X, X, "Unclear", "Data"),
    ("zhang2025machine", "1--24 h (hourly)", "CNN--Transformer", X, "\\cmark", X, "None", "Both"),
    ("baris2024robust", "n.s. (10-h means)", "EMD variant, LSTM and metaheuristic", X, X, X, "Whole series", "Both"),
    ("li2023exploring", "n.s. (15 min)", "Comparison of eight statistical and ML models", X, X, X, "None", "None"),
    ("parmaksiz2023mutation", "1 step (hourly)", "ANFIS with metaheuristic", X, X, X, "None", "None"),
    ("surendran2023wind", "n.s. (3 h)", "CNN--BiLSTM autoencoder with metaheuristic", X, X, X, "None", "Data"),
    ("alhussan2023wind", "n.s. (daily)", "BiLSTM with metaheuristic", X, X, "ANOVA, Wilcoxon", "None", "Data"),
    ("scheepens2023adapting", "1--12 h (hourly)", "ConvLSTM with imbalanced-regression loss", "\\cmark", X, X, "None", "Both"),
    ("mollick2024wind", "3 h (3 h)", "Comparison of 14 ML models", X, X, X, "None", "Data"),
    ("malakouti2023prediction", "n.s.", "LightGBM with grid search", X, "\\cmark", X, "None", "Data"),
    ("hou2025machine", "1--3 steps (10 min, hourly)", "Transformer with residual correction", X, X, "$t$-test", "None", "None"),
    ("xinxin2023short", "n.s. (10 min, hourly)", "ICEEMDAN with LSTM and Informer", X, X, X, "Whole series", "Both"),
    ("tyass2023wind", "1 step (10 min)", "SARIMA and LSTM", X, "\\cmark", X, "None", "None"),
]


FAMILY = {"xinxin2023short": "Wang"}  # PLOS metadata lists the names family-first; the bib entry and reference list use Wang


def label(k):
    c = a[k]["citation"]
    au = [x.split(",")[0] for x in c["authors"]]
    if k in FAMILY:
        au[0] = FAMILY[k]
    name = au[0] if len(au) == 1 else (f"{au[0]} and {au[1]}" if len(au) == 2 else f"{au[0]} et al.")
    return f"{name} ({c['year']})"


lines = ["\\begin{table}[h]", "\\centering",
         "\\caption{Appraisal of evaluation practice in 14 highly cited open-access studies of wind speed forecasting "
         "from 2023 to 2026. Horizon gives the lead time and the data resolution as stated; ``n.s.'' means not stated. "
         "The m/s column records whether errors were reported in m/s. Decomposition records where a signal "
         "decomposition was applied. Model names follow the cited studies, and Section~\\ref{sec:appraisal} cites every study.}"
         "\\label{tab:s_coding}", "\\scriptsize", "\\renewcommand{\\arraystretch}{1.15}",
         "\\begin{tabularx}{\\textwidth}{L{2.7cm}L{2.3cm}Xcccll}", "\\toprule",
         "\\rowcolor{hdr}\\textbf{Study} & \\textbf{Horizon (resolution)} & \\textbf{Model family} & "
         "\\textbf{Persistence} & \\textbf{m/s} & \\textbf{Test} & \\textbf{Decomposition} & \\textbf{Code/data} \\\\",
         "\\midrule"]
for k, *cells in ROWS:
    lines.append(" & ".join([label(k)] + cells) + " \\\\")
lines += ["\\midrule", "\\multicolumn{3}{l}{Count of 14} & 1 & 3 & 3 & 2 whole series & 10 with data \\\\",
          "\\bottomrule", "\\end{tabularx}", "\\end{table}"]
(ROOT / "tables" / "supp_coding_table.tex").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[9:12]))
