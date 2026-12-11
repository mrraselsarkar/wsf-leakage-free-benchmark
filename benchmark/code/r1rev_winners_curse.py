"""R2.1 (item I): winner's curse in Table 8.
Compute location: CPU only. The work is bookkeeping on metrics.csv, the deep-model run logs and three closed-form
reference forecasts on 2-3 validation sets of <= 10^4 origins (no bootstrap, no model fitting), so no GPU is used.

Validation errors that exist (results/logs/deep_<dataset>.json, field val_mse_h = lowest validation MSE of each horizon over
epochs, in units of the squared standard deviation of the training wind speed) cover the deep models only. They are
comparable across deep models of one dataset, because every deep model standardises targets with the same sd and
the residual models add back the blend before scoring. For Persistence, Climatology and Blend the validation MSE is computed
here from the data with the functions of common.py and refs.py (Persistence is clean; Climatology and Blend have parameters
fitted on training plus validation data, so their validation error is slightly flattered).
No validation errors are stored for ARIMA, LightGBM (5 models), Chronos-2 (2 runs) and the NWP corrections (5 models); they are
left out of the validation-selected pool.

Outputs (benchmark/results/r1rev/): winners_curse_cells.csv, winners_curse_models.csv, winners_curse.json
Usage: python -I r1rev_winners_curse.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import RES, PRED, DATASETS, HORIZONS, H_LABEL, load_series, origins_and_split
from refs import reference_set, blend, climatology

OUT = RES / "r1rev"
OUT.mkdir(exist_ok=True)
m = pd.read_csv(RES / "metrics.csv")
MAINSET = ["Persistence", "Climatology", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial", "LSTM", "LSTM-res",
           "LSTM-spatial", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw",
           "Chronos-2 (ctx 512)", "Chronos-2+cov", "IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
assert len(MAINSET) == 23
HIST = ["ARIMA", "LightGBM", "LightGBM-res", "LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST",
        "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "Chronos-2 (ctx 512)", "Climatology", "Blend"]   # key_numbers.py HIST without Persistence
ADDED = {"LightGBM-res", "LSTM-res", "DLinear-res", "LSTM-spatial", "Chronos-2+cov", "LightGBM+AIFS", "AIFS-MOS+blend"}  # Sec. 7.3 "Added variants"
DEEP = ["LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "LSTM-spatial"]
sel = json.loads((RES / "selection.json").read_text(encoding="utf-8"))["choice"]       # PatchTST variant per horizon, by validation loss

# ---- validation MSE (standardised) per dataset, model, horizon
val = {}
for ds in DATASETS:
    log = json.loads((RES / "logs" / f"deep_{ds}.json").read_text(encoding="utf-8"))
    for mod in DEEP + ["PatchTST-mean", "PatchTST-last"]:
        recs = [v for k, v in log.items() if k.rsplit("__seed", 1)[0] == mod and "val_mse_h" in v]
        if recs:
            assert len(recs) == 5, (ds, mod, len(recs))
            val[(ds, mod)] = np.mean([r["val_mse_h"] for r in recs], axis=0)
    val[(ds, "PatchTST")] = np.array([val[(ds, sel[H_LABEL[j]])][j] for j in range(4)])
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    sd = np.nanstd(ws[:cut1])
    Y = np.stack([ws[va + h] for h in HORIZONS], 1)
    tab, rho = reference_set(ds, times, ws, obs, tr, va, cut2)
    per = np.stack([ws[va]] * 4, 1)
    for nm, F in (("Persistence", per), ("Climatology", climatology(tab, times, va)), ("Blend", blend(tab, times, ws, va, rho))):
        val[(ds, nm)] = np.mean((F - Y) ** 2, 0) / sd ** 2
    val[(ds, "n_val")] = len(va)
# equivalence check of the pipeline: a deep model's logged validation MSE of the horizon-1 output should be below the persistence value
chk = {ds: [round(float(val[(ds, "LSTM")][j] / val[(ds, "Persistence")][j]), 3) for j in range(4)] for ds in DATASETS}

# ---- per cell
rows, mrows = [], []
for ds in DATASETS:
    for j, (h, hl) in enumerate(zip(HORIZONS, H_LABEL)):
        sub = m[(m.dataset == ds) & (m.h == h) & m.model.isin(MAINSET)].set_index("model")
        avail = [k for k in MAINSET if k in sub.index]
        best = sub.RMSE.idxmin()
        pool = [k for k in avail if (ds, k) in val]
        vb = min(pool, key=lambda k: val[(ds, k)][j])
        vb_deep = min([k for k in pool if k in DEEP + ["PatchTST"]], key=lambda k: val[(ds, k)][j])
        tb_pool = min(pool, key=lambda k: sub.loc[k, "RMSE"])
        hist = sub.loc[HIST]
        hs, hsb = hist.skill_pool, hist.skill_blend
        vrank_best = (sorted(pool, key=lambda k: val[(ds, k)][j]).index(best) + 1) if best in pool else None
        sp = spearmanr([val[(ds, k)][j] for k in pool], [sub.loc[k, "RMSE"] for k in pool])
        def cellv(k):
            r = sub.loc[k]
            return r.skill_pool, r.skill_lo, r.skill_hi, r.skill_blend, r.skill_blend_lo, r.skill_blend_hi
        rows.append(dict(dataset=ds, horizon=hl, test_best=best, test_best_added_variant=best in ADDED,
                         test_best_skill_pers=100 * sub.loc[best, "skill_pool"], test_best_skill_blend=100 * sub.loc[best, "skill_blend"],
                         n_pool_with_val=len(pool), test_best_in_pool=best in pool, val_rank_of_test_best=vrank_best,
                         val_best=vb, val_best_added_variant=vb in ADDED,
                         val_best_test_skill_pers=100 * sub.loc[vb, "skill_pool"], val_best_pers_lo=100 * sub.loc[vb, "skill_lo"], val_best_pers_hi=100 * sub.loc[vb, "skill_hi"],
                         val_best_test_skill_blend=100 * sub.loc[vb, "skill_blend"], val_best_blend_lo=100 * sub.loc[vb, "skill_blend_lo"], val_best_blend_hi=100 * sub.loc[vb, "skill_blend_hi"],
                         val_best_deep_only=vb_deep, val_best_deep_test_skill_pers=100 * sub.loc[vb_deep, "skill_pool"], val_best_deep_test_skill_blend=100 * sub.loc[vb_deep, "skill_blend"],
                         test_best_in_pool_model=tb_pool, test_best_in_pool_skill_pers=100 * sub.loc[tb_pool, "skill_pool"], test_best_in_pool_skill_blend=100 * sub.loc[tb_pool, "skill_blend"],
                         spearman_val_vs_test_rmse_in_pool=float(sp.statistic),
                         hist_n=len(HIST), hist_median_skill_pers=100 * float(hs.median()), hist_max_skill_pers=100 * float(hs.max()), hist_max_model=hs.idxmax(),
                         hist_median_skill_blend=100 * float(hsb.median()), hist_max_skill_blend=100 * float(hsb.max()), hist_max_blend_model=hsb.idxmax(),
                         n_candidates=len(avail), n_models_without_val=len(avail) - len(pool)))
        for k in avail:
            mrows.append(dict(dataset=ds, horizon=hl, model=k, val_mse_std=(float(val[(ds, k)][j]) if (ds, k) in val else np.nan),
                              test_rmse=float(sub.loc[k, "RMSE"]), skill_pers=100 * sub.loc[k, "skill_pool"], skill_blend=100 * sub.loc[k, "skill_blend"]))
cells = pd.DataFrame(rows)
cells.to_csv(OUT / "winners_curse_cells.csv", index=False, float_format="%.3f")
pd.DataFrame(mrows).to_csv(OUT / "winners_curse_models.csv", index=False, float_format="%.4f")

# mtime of the prediction files: independent evidence on the order in which models were run
mt = {}
for f in (PRED / "kelmarsh").glob("*.npz"):
    mt[f.stem.split("__seed")[0]] = max(mt.get(f.stem.split("__seed")[0], 0), f.stat().st_mtime)
mt_s = {k: time.strftime("%Y-%m-%d %H:%M", time.localtime(v)) for k, v in sorted(mt.items(), key=lambda kv: kv[1])}
summary = dict(table8_best_is_added_variant=int(cells.test_best_added_variant.sum()),
               val_best_is_table8_best=int((cells.val_best == cells.test_best).sum()),
               mean_gap_test_best_minus_val_best_pers=float((cells.test_best_skill_pers - cells.val_best_test_skill_pers).mean()),
               max_gap_pers=float((cells.test_best_skill_pers - cells.val_best_test_skill_pers).max()),
               mean_gap_blend=float((cells.test_best_skill_blend - cells.val_best_test_skill_blend).mean()),
               max_gap_blend=float((cells.test_best_skill_blend - cells.val_best_test_skill_blend).max()),
               val_over_persistence_ratio_of_LSTM_by_horizon=chk, models_without_validation_error=[k for k in MAINSET if (DATASETS[0], k) not in val],
               prediction_file_mtime_kelmarsh=mt_s, n_val_origins={ds: val[(ds, "n_val")] for ds in DATASETS})
(OUT / "winners_curse.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(cells[["dataset", "horizon", "test_best", "test_best_skill_pers", "test_best_skill_blend", "val_best", "val_best_test_skill_pers", "val_best_test_skill_blend",
             "val_rank_of_test_best", "test_best_in_pool_model", "hist_median_skill_pers", "hist_max_skill_pers", "hist_max_model"]].round(1).to_string())
print(json.dumps(summary, indent=1))
