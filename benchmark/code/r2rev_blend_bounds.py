"""Round 2, item AI: upper bounds on what history-alone models gained over the blend reference at 6 h and 24 h.
Compute: CPU only (read metrics.csv and the saved test forecasts; the 95% stationary block-bootstrap intervals are the
CPU implementation of common.skill_ci with 2000 replicates, the same seeds as evaluate.py, block lengths 3, 5 and 10 days).

History-alone models = the 12 trained or pretrained models of r1rev_blend_inference.HIST_TRAINED (ARIMA, LightGBM, LightGBM-res,
LSTM, LSTM-res, CNN-LSTM, DLinear, DLinear-res, PatchTST, VMD-LSTM-causal, VMD-LSTM-causal-raw, Chronos-2 (ctx 512)); the references
(persistence, climatology, blend) are excluded. "Best" = lowest test RMSE (as in r1rev, family hist_best).
Skill over the blend = 1 - RMSE_model / RMSE_blend (RMSE ratio, origin-weighted over days); the interval is the 95% percentile
interval of the block bootstrap over days.

Outputs (benchmark/results/r2rev/): blend_bounds.csv, blend_bounds.json
Usage: python -I r2rev_blend_bounds.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import (RES, PRED, DATASETS, HORIZONS, H_LABEL, load_series, origins_and_split, targets, skill_ci, dm_daily)

HIST = ["ARIMA", "LightGBM", "LightGBM-res", "LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST",
        "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "Chronos-2 (ctx 512)"]
m = pd.read_csv(RES / "metrics.csv")
OUT = RES / "r2rev"


def load(ds, model, te):
    fs = sorted((PRED / ds).glob(f"{model}.npz")) + sorted((PRED / ds).glob(f"{model}__seed*.npz"))
    A = []
    for f in fs:
        d = np.load(f)
        assert np.array_equal(d["origins"], te)
        A.append(d["y_pred"].astype(float))
    return np.stack(A, axis=2)


rows = []
for ds in DATASETS:
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    Y = targets(ws, te)
    t_org = times[te]
    BL = load(ds, "Blend", te)[:, :, 0]
    for h in (36, 144):
        j = HORIZONS.index(h)
        sub = m[(m.dataset == ds) & (m.h == h) & m.model.isin(HIST)].set_index("model")
        best = sub.RMSE.idxmin()
        ub_model = sub.skill_blend_hi.idxmax()
        eb = BL[:, j] - Y[:, j]
        rec = dict(dataset=ds, horizon=H_LABEL[j], best_hist_model=best, best_rmse=float(sub.loc[best, "RMSE"]),
                   blend_rmse=float(m[(m.dataset == ds) & (m.h == h) & (m.model == "Blend")].RMSE.iloc[0]),
                   skill_blend_pct=100 * float(sub.loc[best, "skill_blend"]),
                   lo_pct_b5=100 * float(sub.loc[best, "skill_blend_lo"]), hi_pct_b5=100 * float(sub.loc[best, "skill_blend_hi"]))
        A = load(ds, best, te)
        E = A[:, j, :] - Y[:, j:j + 1]
        sq = np.mean(E ** 2, axis=1)
        for b in (3, 10):
            est, lo, hi = skill_ci(sq, eb ** 2, t_org, mean_block=b, seed=j + 10)
            rec[f"lo_pct_b{b}"], rec[f"hi_pct_b{b}"] = 100 * lo, 100 * hi
        stat, p, nd, lag = dm_daily(sq, eb ** 2, t_org)
        rec.update(dm_p_vs_blend_unadj=p, dm_days=nd)
        rec["hi_pct_max_block"] = max(rec["hi_pct_b3"], rec["hi_pct_b5"], rec["hi_pct_b10"])
        rec["model_largest_upper_bound"] = ub_model
        rec["largest_upper_bound_pct_b5"] = 100 * float(sub.loc[ub_model, "skill_blend_hi"])
        rec["its_skill_blend_pct"] = 100 * float(sub.loc[ub_model, "skill_blend"])
        rec["max_point_skill_blend_pct_over_12"] = 100 * float(sub.skill_blend.max())
        rec["max_point_skill_model"] = sub.skill_blend.idxmax()
        rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(OUT / "blend_bounds.csv", index=False, float_format="%.3f")
summ = {}
for hl in ("24 h", "6 h"):
    d = df[df.horizon == hl]
    summ[hl] = dict(
        max_point_skill_best_models_pct=float(d.skill_blend_pct.max()),
        max_upper_bound_best_models_b5_pct=float(d.hi_pct_b5.max()),
        max_upper_bound_best_models_any_block_pct=float(d.hi_pct_max_block.max()),
        max_upper_bound_any_of_12_models_b5_pct=float(d.largest_upper_bound_pct_b5.max()),
        max_point_skill_any_of_12_models_pct=float(d.max_point_skill_blend_pct_over_12.max()),
        cells=d[["dataset", "best_hist_model", "skill_blend_pct", "lo_pct_b5", "hi_pct_b5", "hi_pct_b3", "hi_pct_b10", "dm_p_vs_blend_unadj"]]
        .round(3).to_dict("records"))
(OUT / "blend_bounds.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
pd.set_option("display.width", 250)
print(df[["dataset", "horizon", "best_hist_model", "skill_blend_pct", "lo_pct_b5", "hi_pct_b5", "hi_pct_b3", "hi_pct_b10",
          "dm_p_vs_blend_unadj", "model_largest_upper_bound", "largest_upper_bound_pct_b5"]].round(2).to_string())
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in summ.items()}, indent=1))
