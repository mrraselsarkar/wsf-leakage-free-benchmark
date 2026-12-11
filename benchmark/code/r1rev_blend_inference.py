"""R2.5 (item M): inference against the blend, block-length sensitivity of skill intervals, and the two skill estimators.

Compute location
  GPU (torch, CUDA, float64): the stationary-bootstrap statistics of the skill intervals (batched over the B = 2000 replicates).
  The bootstrap index matrices are drawn on the CPU with the same NumPy generator and seed as common.skill_ci
  (common.stationary_bootstrap_index, seeds j and j + 10 for horizon j), so the intervals are comparable with metrics.csv.
  CPU: file I/O, daily aggregation, Diebold-Mariano tests on about 365 (SDWPF about 145) daily values, Holm adjustment, pandas
  bookkeeping on metrics.csv.
The script stops if CUDA is not available. It writes the device, torch and CUDA versions and the wall time to the output JSON.

Checks
  (a) GPU intervals for the first cell are compared with common.skill_ci (CPU) and with skill_lo / skill_hi in metrics.csv.
  (b) the 5-day column of the block-length table must equal metrics.csv for every cell (max abs difference is stored).

Outputs (benchmark/results/r1rev/): blend_inference.json, dm_vs_blend.csv, block_sensitivity.csv, skill_estimators.csv
Usage: python -I r1rev_blend_inference.py
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available: this script must run on the GPU (no CPU fallback).")
import numpy as np
import pandas as pd
from scipy import stats
from common import (RES, PRED, DATASETS, HORIZONS, H_LABEL, load_series, origins_and_split, targets, daily_sums, daily_means,
                    dm_daily, holm, skill_ci, stationary_bootstrap_index)

T0 = time.time()
DEV = torch.device("cuda")
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
OUT = RES / "r1rev"
OUT.mkdir(exist_ok=True)
m = pd.read_csv(RES / "metrics.csv")
MAINSET = ["Persistence", "Climatology", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial", "LSTM", "LSTM-res",
           "LSTM-spatial", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST", "VMD-LSTM-causal", "VMD-LSTM-causal-raw",
           "Chronos-2 (ctx 512)", "Chronos-2+cov", "IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
HIST_TRAINED = ["ARIMA", "LightGBM", "LightGBM-res", "LSTM", "LSTM-res", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST",
                "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "Chronos-2 (ctx 512)"]   # history-alone models that are not references
BLOCKS = (3, 5, 10)
B = 2000


def skill_ci_gpu(sq_model, sq_ref, origin_times, mean_block, seed, B=B, level=0.95):
    """Same estimator and the same NumPy bootstrap draws as common.skill_ci; the replicate sums run on the GPU."""
    S, n = daily_sums(np.column_stack([sq_model, sq_ref]), origin_times)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_index(len(n), mean_block, B, rng)
    St = torch.as_tensor(S, dtype=torch.float64, device=DEV)
    nt = torch.as_tensor(n, dtype=torch.float64, device=DEV)
    it = torch.as_tensor(idx, device=DEV)
    num = St[:, 0][it].sum(1) / nt[it].sum(1)
    den = St[:, 1][it].sum(1) / nt[it].sum(1)
    sk = 1 - torch.sqrt(num / den)
    est = 1 - float(np.sqrt(S[:, 0].sum() / S[:, 1].sum()))
    q = torch.quantile(sk, torch.tensor([(1 - level) / 2, 1 - (1 - level) / 2], dtype=torch.float64, device=DEV)).cpu().numpy()
    return est, float(q[0]), float(q[1])


def dm_vs(l_model, l_ref, times):
    """dm_daily of common.py (Newey-West lag floor(4 (T/100)^(2/9)), t reference) plus the Harvey-Leybourne-Newbold factor
    sqrt((T + 1 - 2 h + h (h - 1) / T) / T) with h = lag + 1 (the truncation lag plays the role of the forecast horizon)."""
    stat, p, T, L = dm_daily(l_model, l_ref, times)
    h = L + 1
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat_h = stat * corr
    p_h = 2 * (1 - stats.t.cdf(abs(stat_h), df=T - 1))
    return float(stat), float(p), float(stat_h), float(p_h), int(T), int(L)


def load(ds, model, te):
    fs = sorted((PRED / ds).glob(f"{model}.npz")) + sorted((PRED / ds).glob(f"{model}__seed*.npz"))
    A = []
    for f in fs:
        d = np.load(f)
        assert np.array_equal(d["origins"], te), (ds, f.name)
        A.append(d["y_pred"].astype(float))
    return np.stack(A, axis=2)


dm_rows, bs_rows = [], []
check = {}
for ds in DATASETS:
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    Y = targets(ws, te)
    t_org = times[te]
    P = {"Persistence": load(ds, "Persistence", te), "Blend": load(ds, "Blend", te)}
    for j, (h, hl) in enumerate(zip(HORIZONS, H_LABEL)):
        sub = m[(m.dataset == ds) & (m.h == h) & m.model.isin(MAINSET)].set_index("model")
        best = sub.RMSE.idxmin()
        hist = sub.loc[[k for k in HIST_TRAINED if k in sub.index]].RMSE.idxmin()
        for nm in (best, hist):
            if nm not in P:
                P[nm] = load(ds, nm, te)
        er, eb = P["Persistence"][:, j, 0] - Y[:, j], P["Blend"][:, j, 0] - Y[:, j]
        sq = {k: np.mean((P[k][:, j, :] - Y[:, j:j + 1]) ** 2, axis=1) for k in (best, hist)}
        # (1) DM against the blend
        for family, nm in (("table8_best", best), ("hist_best", hist)):
            if family == "hist_best" and h != 144:
                continue
            stat, p, stat_h, p_h, T, L = dm_vs(sq[nm], eb ** 2, t_org)
            sp, pp, _, _, _, _ = dm_vs(sq[nm], er ** 2, t_org)
            dm_rows.append(dict(family=family, dataset=ds, horizon=hl, model=nm, days=T, lag=L, dm_stat=stat, p_noHLN=p, dm_stat_HLN=stat_h,
                                p_HLN=p_h, dm_stat_vs_persistence=sp, p_vs_persistence=pp,
                                skill_blend_pct=100 * (1 - np.sqrt(sq[nm].mean() / (eb ** 2).mean()))))
        # (2) block-length sensitivity for the Table 8 best model
        for blk in BLOCKS:
            lo_p = skill_ci_gpu(sq[best], er ** 2, t_org, blk, seed=j)
            lo_b = skill_ci_gpu(sq[best], eb ** 2, t_org, blk, seed=j + 10)
            bs_rows.append(dict(dataset=ds, horizon=hl, model=best, block=blk,
                                pers_est=100 * lo_p[0], pers_lo=100 * lo_p[1], pers_hi=100 * lo_p[2], pers_width=100 * (lo_p[2] - lo_p[1]),
                                blend_est=100 * lo_b[0], blend_lo=100 * lo_b[1], blend_hi=100 * lo_b[2], blend_width=100 * (lo_b[2] - lo_b[1])))
        if not check:   # (a) equivalence with common.skill_ci on the CPU and with metrics.csv, first cell
            cpu = skill_ci(sq[best], er ** 2, t_org, seed=j)
            gpu = skill_ci_gpu(sq[best], er ** 2, t_org, 5, seed=j)
            r = sub.loc[best]
            check = dict(cell=f"{ds} {hl} {best}", cpu_common_skill_ci=cpu, gpu=gpu, metrics_csv=[float(r.skill_pool), float(r.skill_lo), float(r.skill_hi)],
                         max_abs_gpu_vs_cpu=float(np.max(np.abs(np.array(cpu) - np.array(gpu)))),
                         max_abs_cpu_vs_metrics=float(np.max(np.abs(np.array(cpu) - np.array([r.skill_pool, r.skill_lo, r.skill_hi])))))
    print(ds, "done", round(time.time() - T0, 1), "s", flush=True)

dm = pd.DataFrame(dm_rows)
for col, nm in (("p_noHLN", "holm_noHLN"), ("p_HLN", "holm_HLN")):
    dm[nm + "_16cells"] = np.nan
    mask = dm.family == "table8_best"
    dm.loc[mask, nm + "_16cells"] = holm(dm.loc[mask, col].to_numpy())
    dm[nm + "_hist4"] = np.nan
    mask = dm.family == "hist_best"
    dm.loc[mask, nm + "_hist4"] = holm(dm.loc[mask, col].to_numpy())
    dm[nm + "_all20"] = holm(dm[col].to_numpy())
dm.to_csv(OUT / "dm_vs_blend.csv", index=False, float_format="%.5g")
bs = pd.DataFrame(bs_rows)
bs.to_csv(OUT / "block_sensitivity.csv", index=False, float_format="%.3f")
# (b) the 5-day block must reproduce metrics.csv
mm = m.set_index(["dataset", "model", "h"])
diffs = []
for _, r in bs[bs.block == 5].iterrows():
    h = HORIZONS[H_LABEL.index(r.horizon)]
    x = mm.loc[(r.dataset, r.model, h)]
    diffs += [abs(r.pers_est - 100 * x.skill_pool), abs(r.pers_lo - 100 * x.skill_lo), abs(r.pers_hi - 100 * x.skill_hi),
              abs(r.blend_est - 100 * x.skill_blend), abs(r.blend_lo - 100 * x.skill_blend_lo), abs(r.blend_hi - 100 * x.skill_blend_hi)]
check["block5_vs_metrics_csv_max_abs_pct_points_all_16_cells"] = float(max(diffs))

# (3) the two skill estimators in metrics.csv
mm2 = m.copy()
rp = mm2[mm2.model == "Persistence"].set_index(["dataset", "h"]).RMSE
rb = mm2[mm2.model == "Blend"].set_index(["dataset", "h"]).RMSE
key = list(zip(mm2.dataset, mm2.h))
mm2["skill_pers_unpooled"] = 1 - mm2.RMSE.to_numpy() / np.array([rp[k] for k in key])
mm2["d_pers"] = (100 * (mm2.skill - mm2.skill_pool)).abs()
mm2["skill_blend_unpooled"] = 1 - mm2.RMSE.to_numpy() / np.array([rb[k] for k in key])
mm2["d_blend"] = (100 * (mm2.skill_blend_unpooled - mm2.skill_blend)).abs()
mm2["pers_unpooled_vs_col_skill"] = (100 * (mm2.skill_pers_unpooled - mm2.skill)).abs()
mm2 = mm2[mm2.model != "Persistence"]
best_rows = []
for ds in DATASETS:
    for h in HORIZONS:
        sub = m[(m.dataset == ds) & (m.h == h) & m.model.isin(MAINSET)]
        best_rows.append((ds, sub.loc[sub.RMSE.idxmin(), "model"], h))
t8 = mm2.set_index(["dataset", "model", "h"]).loc[best_rows]
est = dict(rows=len(mm2),
           max_abs_skill_vs_skill_pool_pp=float(mm2.d_pers.max()),
           where_pers=mm2.loc[mm2.d_pers.idxmax(), ["dataset", "model", "horizon", "skill", "skill_pool"]].to_dict(),
           mean_abs_pers_pp=float(mm2.d_pers.mean()), p99_abs_pers_pp=float(mm2.d_pers.quantile(0.99)),
           max_abs_pers_table8_best_pp=float(t8.d_pers.max()),
           max_abs_blend_unpooled_vs_skill_blend_pp=float(mm2.d_blend.max()),
           where_blend=mm2.loc[mm2.d_blend.idxmax(), ["dataset", "model", "horizon", "skill_blend", "skill_blend_unpooled"]].to_dict(),
           max_abs_blend_table8_best_pp=float(t8.d_blend.max()),
           note="skill = 1 - mean-over-seeds RMSE / RMSE of persistence (column skill); skill_pool = pooled day-weighted estimator (origins on days with at least 72 origins) used for the intervals. skill_blend has no unpooled column: compared with 1 - RMSE / RMSE_blend from metrics.csv")
mm2[["dataset", "model", "horizon", "skill", "skill_pool", "d_pers", "skill_blend", "skill_blend_unpooled", "d_blend"]].to_csv(
    OUT / "skill_estimators.csv", index=False, float_format="%.5f")

# width summary of the block sensitivity
w = bs.pivot_table(index=["dataset", "horizon"], columns="block", values=["pers_width", "blend_width"])
res = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda, wall_seconds=round(time.time() - T0, 1),
           B=B, seed_numpy_stream="common.skill_ci (default_rng(j) and default_rng(j+10))", checks=check, skill_estimators=est,
           width_ratio_b10_over_b5_pers=[float(x) for x in (w[("pers_width", 10)] / w[("pers_width", 5)]).values],
           width_ratio_b3_over_b5_pers=[float(x) for x in (w[("pers_width", 3)] / w[("pers_width", 5)]).values],
           width_ratio_b10_over_b5_blend=[float(x) for x in (w[("blend_width", 10)] / w[("blend_width", 5)]).values],
           width_ratio_b3_over_b5_blend=[float(x) for x in (w[("blend_width", 3)] / w[("blend_width", 5)]).values])
(OUT / "blend_inference.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(json.dumps(res, indent=1, default=str))
print(dm.round(4).to_string())
print(bs.round(1).to_string())
