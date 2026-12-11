"""Round 2, item AH: validation-selection check (winner's curse of Table 8) over the FULL pool of 23 leakage-free forecasters.
Compute: CPU only (bookkeeping on metrics.csv, saved validation forecasts and run logs; no fitting, no bootstrap).

Validation error of every model, in squared standard deviations of the training wind speed (the unit of the deep-model logs):
  deep models and PatchTST: lowest validation MSE per horizon over epochs (results/logs/deep_<dataset>.json), as in r1rev;
  Persistence, Climatology, Blend: computed from the data (r1rev; Climatology and Blend are fitted on training plus validation,
     so their validation error is slightly flattered);
  the 11 models that had none in round 1: MSE of the forecasts at the validation origins written by r2rev_val_preds.py
     (results/r2rev/val_preds/). Their flags (clean or optimistic) are in results/r2rev/val_flags.json.
Models are only used where the fidelity check passed (results/r2rev/val_fidelity.csv; see the note).

Per dataset and horizon (16 cells): the validation-selected model, its TEST skill over persistence and over the blend, the
test-best model (= the Table 8 model, the pool is complete), and the gap in skill points. The restricted-pool numbers of
round 1 (12 models with validation error; mean 1.2 and maximum 7.2 points for test-best-in-pool minus validation-best) are
recomputed from the same files for comparison.

Outputs (benchmark/results/r2rev/): winners_curse_full_cells.csv, winners_curse_full_models.csv, winners_curse_full.json
Usage: python -I r2rev_winners_curse.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import RES, DATASETS, HORIZONS, H_LABEL, load_series, origins_and_split, targets
from refs import reference_set, blend, climatology

OUT = RES / "r2rev"
m = pd.read_csv(RES / "metrics.csv")
MAINSET = ["Persistence", "Climatology", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial", "LSTM", "LSTM-res",
           "LSTM-spatial", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw",
           "Chronos-2 (ctx 512)", "Chronos-2+cov", "IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
NEW11 = ["ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial", "Chronos-2 (ctx 512)", "Chronos-2+cov", "IFS-MOS", "AIFS-MOS",
         "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
DEEP = ["LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "LSTM-spatial"]
ADDED = {"LightGBM-res", "LSTM-res", "DLinear-res", "LSTM-spatial", "Chronos-2+cov", "LightGBM+AIFS", "AIFS-MOS+blend"}
OLD_POOL_EXCL = set(NEW11)
sel = json.loads((RES / "selection.json").read_text(encoding="utf-8"))["choice"]
flags = json.loads((OUT / "val_flags.json").read_text(encoding="utf-8"))
fid = pd.read_csv(OUT / "val_fidelity.csv")
TOL = 1e-4
# a model-dataset is accepted when every horizon reproduces to TOL, or (documented exception) when the difference is below 0.01 m/s
# and traced to the optimizer of the ARIMA fit (see the note); the threshold used is stored in the output
ACCEPT_TOL = {"default": TOL, "ARIMA": 1e-2}
acc = {}
for (ds, mod), g in fid.groupby(["dataset", "model"]):
    tol = ACCEPT_TOL.get(mod, ACCEPT_TOL["default"])
    acc[(ds, mod)] = bool(g.max_abs_diff.max() <= tol and g.nan_pattern_equal.all())

val, valflag = {}, {}
for ds in DATASETS:
    log = json.loads((RES / "logs" / f"deep_{ds}.json").read_text(encoding="utf-8"))
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    sd = np.nanstd(ws[:cut1])
    Y = targets(ws, va)
    for mod in DEEP + ["PatchTST-mean", "PatchTST-last"]:
        recs = [v for k, v in log.items() if k.rsplit("__seed", 1)[0] == mod and "val_mse_h" in v]
        if recs:
            val[(ds, mod)] = np.mean([r["val_mse_h"] for r in recs], axis=0)
            valflag[(ds, mod)] = "optimistic (best epoch per horizon chosen on validation)"
    val[(ds, "PatchTST")] = np.array([val[(ds, sel[H_LABEL[j]])][j] for j in range(4)])
    valflag[(ds, "PatchTST")] = "optimistic (variant and epoch chosen on validation)"
    tab, rho = reference_set(ds, times, ws, obs, tr, va, cut2)
    for nm, F, fl in (("Persistence", np.stack([ws[va]] * 4, 1), "clean"),
                      ("Climatology", climatology(tab, times, va), "flattered (fitted on training plus validation)"),
                      ("Blend", blend(tab, times, ws, va, rho), "flattered (fitted on training plus validation)")):
        val[(ds, nm)] = np.mean((F - Y) ** 2, 0) / sd ** 2
        valflag[(ds, nm)] = fl
    for mod in NEW11:
        f = OUT / "val_preds" / ds / f"{mod}.npz"
        if f.exists() and acc.get((ds, mod), False):
            d = np.load(f)
            assert np.array_equal(d["origins_val"], va)
            P = d["y_pred_val"].astype(float)
            with np.errstate(invalid="ignore"):
                val[(ds, mod)] = np.nanmean((P - Y) ** 2, 0) / sd ** 2
            val[(ds, mod)][np.isnan(P).all(0)] = np.nan
            valflag[(ds, mod)] = flags[mod]
    val[(ds, "n_val")] = len(va)

rows, mrows = [], []
for ds in DATASETS:
    for j, (h, hl) in enumerate(zip(HORIZONS, H_LABEL)):
        sub = m[(m.dataset == ds) & (m.h == h) & m.model.isin(MAINSET)].set_index("model")
        avail = [k for k in MAINSET if k in sub.index]
        pool = [k for k in avail if (ds, k) in val and np.isfinite(val[(ds, k)][j])]
        old_pool = [k for k in pool if k not in OLD_POOL_EXCL]
        best = sub.RMSE.idxmin()
        vb = min(pool, key=lambda k: val[(ds, k)][j])
        vb_old = min(old_pool, key=lambda k: val[(ds, k)][j])
        tb_old = min(old_pool, key=lambda k: sub.loc[k, "RMSE"])
        sk = lambda k, c: 100 * float(sub.loc[k, c])
        vrank = sorted(pool, key=lambda k: val[(ds, k)][j]).index(best) + 1 if best in pool else None
        sp = spearmanr([val[(ds, k)][j] for k in pool], [sub.loc[k, "RMSE"] for k in pool])
        rows.append(dict(
            dataset=ds, horizon=hl, n_candidates=len(avail), n_pool_with_val=len(pool),
            test_best=best, test_best_added_variant=best in ADDED, test_best_skill_pers=sk(best, "skill_pool"),
            test_best_skill_blend=sk(best, "skill_blend"),
            val_best=vb, val_best_val_flag=valflag[(ds, vb)], val_best_is_reference=vb in ("Persistence", "Climatology", "Blend"),
            val_best_test_skill_pers=sk(vb, "skill_pool"), val_best_pers_lo=sk(vb, "skill_lo"), val_best_pers_hi=sk(vb, "skill_hi"),
            val_best_test_skill_blend=sk(vb, "skill_blend"), val_best_blend_lo=sk(vb, "skill_blend_lo"), val_best_blend_hi=sk(vb, "skill_blend_hi"),
            gap_pers=sk(best, "skill_pool") - sk(vb, "skill_pool"), gap_blend=sk(best, "skill_blend") - sk(vb, "skill_blend"),
            selection_changes=best != vb, val_rank_of_test_best=vrank, spearman_val_vs_test_rmse=float(sp.statistic),
            old_pool_n=len(old_pool), old_val_best=vb_old, old_test_best_in_pool=tb_old,
            old_gap_pers_pool=sk(tb_old, "skill_pool") - sk(vb_old, "skill_pool"),
            old_gap_pers_table8=sk(best, "skill_pool") - sk(vb_old, "skill_pool")))
        for k in avail:
            mrows.append(dict(dataset=ds, horizon=hl, model=k, val_mse_std=float(val[(ds, k)][j]) if (ds, k) in val else np.nan,
                              val_flag=valflag.get((ds, k), "no validation forecasts"),
                              test_rmse=float(sub.loc[k, "RMSE"]), skill_pers=sk(k, "skill_pool"), skill_blend=sk(k, "skill_blend")))
cells = pd.DataFrame(rows)
cells.to_csv(OUT / "winners_curse_full_cells.csv", index=False, float_format="%.3f")
pd.DataFrame(mrows).to_csv(OUT / "winners_curse_full_models.csv", index=False, float_format="%.4f")
ch = cells[cells.selection_changes]
S = dict(
    pool="all models of the 23 that have a validation forecast accepted by the fidelity check",
    n_cells=len(cells), n_pool_min=int(cells.n_pool_with_val.min()), n_pool_max=int(cells.n_pool_with_val.max()),
    full_pool=dict(
        selection_matches_test_best=int((~cells.selection_changes).sum()), selection_changes=int(cells.selection_changes.sum()),
        mean_gap_pers=float(cells.gap_pers.mean()), max_gap_pers=float(cells.gap_pers.max()),
        max_gap_pers_cell=f"{cells.loc[cells.gap_pers.idxmax(), 'dataset']} {cells.loc[cells.gap_pers.idxmax(), 'horizon']}",
        mean_gap_blend=float(cells.gap_blend.mean()), max_gap_blend=float(cells.gap_blend.max()),
        max_gap_blend_cell=f"{cells.loc[cells.gap_blend.idxmax(), 'dataset']} {cells.loc[cells.gap_blend.idxmax(), 'horizon']}",
        median_gap_pers=float(cells.gap_pers.median()),
        val_best_is_reference_cells=int(cells.val_best_is_reference.sum()),
        val_best_test_skill_over_blend_negative_cells=int((cells.val_best_test_skill_blend < 0).sum()),
        changed_cells=[f"{r.dataset} {r.horizon}: val {r.val_best} -> test {r.test_best} (gap {r.gap_pers:.1f} pers, {r.gap_blend:.1f} blend)"
                       for r in ch.itertuples()]),
    restricted_pool_round1_recomputed=dict(
        mean_gap_pers_test_best_in_pool=float(cells.old_gap_pers_pool.mean()), max_gap_pers_test_best_in_pool=float(cells.old_gap_pers_pool.max()),
        mean_gap_pers_table8_vs_val_best=float(cells.old_gap_pers_table8.mean()), max_gap_pers_table8_vs_val_best=float(cells.old_gap_pers_table8.max()),
        note="round-1 values in the manuscript: 1.2 mean and 7.2 maximum (test-best in the 12-model pool minus validation-best)"),
    fidelity_accepted={f"{k[0]}|{k[1]}": v for k, v in acc.items()}, accept_tolerance=ACCEPT_TOL,
    n_val_origins={ds: val[(ds, "n_val")] for ds in DATASETS})
(OUT / "winners_curse_full.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
print(cells[["dataset", "horizon", "n_pool_with_val", "test_best", "test_best_skill_pers", "val_best", "val_best_test_skill_pers",
             "val_best_test_skill_blend", "gap_pers", "gap_blend", "val_rank_of_test_best"]].round(1).to_string())
print(json.dumps({k: v for k, v in S.items() if k != "fidelity_accepted"}, indent=1))
