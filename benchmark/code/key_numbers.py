"""Key numbers quoted in the manuscript text (results/key_numbers.json). Usage: python -I key_numbers.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import RES, DATASETS, H_LABEL, HORIZONS, write_json
from evaluate import MAIN

m = pd.read_csv(RES / "metrics.csv")
HIST = ["Persistence", "Climatology", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "LSTM", "LSTM-res", "CNN-LSTM",
        "DLinear", "DLinear-res", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "Chronos-2 (ctx 512)"]
RESID = ["LightGBM-res", "LSTM-res", "DLinear-res"]
NWP = ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
g = lambda d, k, h: m[(m.dataset == d) & (m.model == k) & (m.h == h)]
r = lambda d, k, h: float(g(d, k, h).RMSE.iloc[0]) if not g(d, k, h).empty else np.nan
pct = lambda a, b: round(100 * (1 - a / b), 1)
out = {"cells": {}}
for d in DATASETS:
    for h, hl in zip(HORIZONS, H_LABEL):
        sub = m[(m.dataset == d) & (m.h == h) & m.model.isin(MAIN)]
        best = sub.loc[sub.RMSE.idxmin()]
        hist = sub[sub.model.isin(HIST)]
        hb = hist.loc[hist.RMSE.idxmin()]
        res = sub[sub.model.isin(RESID)]
        rb = res.loc[res.RMSE.idxmin()]
        pers, clim, bl = r(d, "Persistence", h), r(d, "Climatology", h), r(d, "Blend", h)
        better = sub[(sub.model != "Persistence") & (sub.RMSE < pers)]
        c = {
            "best": best.model, "best_rmse": round(best.RMSE, 3),
            "best_skill": pct(best.RMSE, pers), "best_skill_ci": [round(100 * best.skill_lo, 1), round(100 * best.skill_hi, 1)],
            "best_vs_clim": pct(best.RMSE, clim), "best_vs_blend": pct(best.RMSE, bl),
            "best_vs_blend_ci": [round(100 * best.skill_blend_lo, 1), round(100 * best.skill_blend_hi, 1)],
            "hist_best": hb.model, "hist_best_rmse": round(hb.RMSE, 3), "hist_skill": pct(hb.RMSE, pers),
            "hist_skill_ci": [round(100 * hb.skill_lo, 1), round(100 * hb.skill_hi, 1)],
            "hist_vs_clim": pct(hb.RMSE, clim), "hist_vs_blend": pct(hb.RMSE, bl),
            "hist_vs_blend_ci": [round(100 * hb.skill_blend_lo, 1), round(100 * hb.skill_blend_hi, 1)],
            "resid_best": rb.model, "resid_vs_blend": pct(rb.RMSE, bl),
            "resid_vs_blend_ci": [round(100 * rb.skill_blend_lo, 1), round(100 * rb.skill_blend_hi, 1)],
            "blend_skill": pct(bl, pers), "clim_skill": pct(clim, pers),
            "mcs": sorted(sub[sub.in_mcs == True].model.tolist()), "mcs_size": int((sub.in_mcs == True).sum()),
            "mcs_size_b3": int((sub.in_mcs_b3 == True).sum()), "mcs_size_b10": int((sub.in_mcs_b10 == True).sum()),
            "n_candidates": int(len(sub)), "n_better": int(len(better)),
            "n_sig_holm": int((better.dm_p_holm < 0.05).sum()),
            "chronos_vs_hist_best": round(100 * (r(d, "Chronos-2 (ctx 512)", h) / hb.RMSE - 1), 1),
            "chronos_vs_clim": round(100 * (r(d, "Chronos-2 (ctx 512)", h) / clim - 1), 1),
            "chronos_cov_vs_plain": pct(r(d, "Chronos-2+cov", h), r(d, "Chronos-2 (ctx 512)", h)),
            "chronos_cov_vs_best": round(100 * (r(d, "Chronos-2+cov", h) / best.RMSE - 1), 1),
            "chronos512_better_144": bool(r(d, "Chronos-2 (ctx 512)", h) < r(d, "Chronos-2 (ctx 144)", h)),
            "patchtst_vs_clim": round(100 * (r(d, "PatchTST", h) / clim - 1), 1),
            "leaky_direct_below_best": pct(r(d, "VMD-LSTM-leaky-direct", h), best.RMSE),
            "leaky_direct_below_hist": pct(r(d, "VMD-LSTM-leaky-direct", h), hb.RMSE),
            "leaky_modes_below_best": pct(r(d, "VMD-LSTM-leaky", h), best.RMSE),
            "leaky_direct_vs_causal": pct(r(d, "VMD-LSTM-leaky-direct", h), r(d, "VMD-LSTM-causal", h)),
            "causal_vs_lstm": round(100 * (r(d, "VMD-LSTM-causal", h) / r(d, "LSTM", h) - 1), 1),
            "causal_raw_vs_lstm": round(100 * (r(d, "VMD-LSTM-causal-raw", h) / r(d, "LSTM", h) - 1), 1),
            "causal_vs_pers": round(100 * (r(d, "VMD-LSTM-causal", h) / pers - 1), 1),
            "deep_sig": [k for k in ("LSTM", "CNN-LSTM", "DLinear", "PatchTST")
                         if r(d, k, h) < pers and float(g(d, k, h).dm_p_holm.iloc[0]) < 0.05],
            "spatial": {k: pct(r(d, k, h), r(d, "LightGBM", h)) for k in ("LightGBM-spatial", "LightGBM-dir", "LightGBM-neigh")},
            "spatial_vs_hist_best": pct(min(r(d, "LightGBM-spatial", h), r(d, "LSTM-spatial", h)), hb.RMSE),
            "nwp": {k: r(d, k, h) for k in NWP + ["IFS-raw", "AIFS-raw", "Chronos-2+cov"]},
            "lgb_vs_res": {"LightGBM": r(d, "LightGBM", h), "LightGBM-res": r(d, "LightGBM-res", h)},
        }
        out["cells"][f"{d}|{hl}"] = c
deep = m[m.model.isin(["LSTM", "CNN-LSTM", "DLinear", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw",
                       "LSTM-res", "DLinear-res", "LSTM-spatial"])]
out["max_seed_sd"] = round(float(deep.RMSE_sd.max()), 3)
cnt = {}
for c in out["cells"].values():
    cnt[c["best"]] = cnt.get(c["best"], 0) + 1
out["best_counts"] = cnt
out["chronos_512_better_cells"] = sum(c["chronos512_better_144"] for c in out["cells"].values())
write_json(RES / "key_numbers.json", out)
for k, c in out["cells"].items():
    print(k, "| best", c["best"], c["best_rmse"], c["best_skill"], c["best_skill_ci"], "vsBl", c["best_vs_blend"],
          c["best_vs_blend_ci"], "| hist", c["hist_best"], c["hist_skill"], c["hist_skill_ci"], "vsBl", c["hist_vs_blend"],
          "| res", c["resid_best"], c["resid_vs_blend"], c["resid_vs_blend_ci"], "| MCS", c["mcs_size_b3"], c["mcs_size"],
          c["mcs_size_b10"], "/", c["n_candidates"], "| sig", c["n_sig_holm"], "/", c["n_better"])
    print("    chr", c["chronos_vs_hist_best"], c["chronos_vs_clim"], "cov", c["chronos_cov_vs_plain"], c["chronos_cov_vs_best"],
          "| leak", c["leaky_direct_below_best"], c["leaky_direct_below_hist"], c["leaky_modes_below_best"], c["leaky_direct_vs_causal"],
          "| caus", c["causal_vs_lstm"], c["causal_raw_vs_lstm"], c["causal_vs_pers"], "| deep", c["deep_sig"],
          "| spat", c["spatial"], c["spatial_vs_hist_best"], "| patch", c["patchtst_vs_clim"])
print({k: v for k, v in out.items() if k != "cells"})
