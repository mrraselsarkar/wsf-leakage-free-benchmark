"""Score every saved forecast.

Outputs in results/:
  metrics_by_seed.csv  MAE, RMSE, bias and skill per model, seed and horizon
  metrics.csv          seed means and SD; skill over persistence and over the blend with 95% block-bootstrap
                       intervals; Diebold-Mariano test against persistence on daily mean losses (Newey-West,
                       Holm-adjusted within each dataset and horizon); 90% model confidence set membership
                       (mean block 5 days) and its sensitivity to blocks of 3 and 10 days
  seasons.csv          RMSE by meteorological season of the forecast origin
  regimes.csv          RMSE by observed wind speed regime (below 4, 4-12, at least 12 m/s)
  application.csv      power error, ramp and strong-wind contingency scores, bias
  prob_metrics.csv     PICP, PINAW, Winkler score (80%), CRPS from 19 quantiles, pinball loss
  nwp_versions.csv     NWP errors before and after the switch to operational AIFS (18 Feb 2025)
  chronos_median.csv   Chronos-2 RMSE of the returned point forecast and of the 0.5 quantile; the two coincide
                       because the library returns the median as its "mean" (not used in the paper)
  power_curve.csv      empirical power curve of Kelmarsh turbine 1 (training year)

Usage: python -I evaluate.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import (DATASETS, HORIZONS, H_LABEL, QLEVELS, SEASON, PRED, RES, load_series, load_aux,
                    origins_and_split, targets, mae, rmse, pinball, crps_deciles, interval_scores,
                    dm_daily, holm, skill_ci, daily_means, model_confidence_set)

MAIN = ["Persistence", "Climatology", "Blend", "ARIMA", "LightGBM", "LightGBM-res", "LightGBM-spatial",
        "LSTM", "LSTM-res", "LSTM-spatial", "CNN-LSTM", "DLinear", "DLinear-res", "PatchTST",
        "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "Chronos-2 (ctx 512)", "Chronos-2+cov",
        "IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
RATED_KW = 2050.0
STRONG_Q = 0.9
AIFS_SWITCH = pd.Timestamp("2025-02-18")


def power_curve():
    """Method-of-bins curve (0.5 m/s bins, median power, at least 20 records) of Kelmarsh turbine 1 from the
    training year; stops and curtailment to zero (wind speed >= 5 m/s with power <= 10 kW) are removed."""
    times, ws, obs = load_series("kelmarsh")
    aux = load_aux("kelmarsh")
    tr, va, te, cut1, cut2 = origins_and_split("kelmarsh", times, ws, obs)
    v, p = ws[:cut2], aux["power_t1"].to_numpy(float)[:cut2]
    ok = obs[:cut2] & np.isfinite(p) & ~((v >= 5) & (p <= 10))
    edges = np.arange(0, 25.5, 0.5)
    centers, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ok & (v >= a) & (v < b)
        if m.sum() >= 20:
            centers.append(0.5 * (a + b))
            med.append(np.median(p[m]))
    med = np.clip(np.maximum.accumulate(np.clip(med, 0, None)), 0, RATED_KW)
    pc = pd.DataFrame({"ws": centers, "power_kw": med})
    pc.to_csv(RES / "power_curve.csv", index=False)
    return lambda x: np.interp(x, pc["ws"], pc["power_kw"], left=0.0, right=float(med[-1]))


def events(base, val, thr, kind):
    if kind == "ramp":
        d = val - base
        return np.sign(d) * (np.abs(d) >= thr)
    return (val >= thr).astype(float)


def contingency(obs_ev, fc_ev):
    hit = np.sum((obs_ev != 0) & (fc_ev == obs_ev))
    miss = np.sum((obs_ev != 0) & (fc_ev != obs_ev))
    fa = np.sum((fc_ev != 0) & (fc_ev != obs_ev))
    pod = hit / (hit + miss) if hit + miss else np.nan
    far = fa / (hit + fa) if hit + fa else np.nan
    csi = hit / (hit + miss + fa) if hit + miss + fa else np.nan
    return pod, far, csi


def load_models(ds, te):
    groups, extras = {}, {}
    for f in sorted((PRED / ds).glob("*.npz")):
        model, _, seed = f.stem.partition("__seed")
        d = np.load(f)
        assert np.array_equal(d["origins"], te), (ds, f.name)
        groups.setdefault(model, []).append(d["y_pred"].astype(float))
        if "median" in d.files:
            extras[model] = d["median"].astype(float)
    return {m: np.stack(v, axis=2) for m, v in groups.items()}, extras


def main():
    rows, agg, seas, regs, app, prob, mcs_rows, ver, chm = [], [], [], [], [], [], [], [], []
    pcurve = power_curve()
    for ds in DATASETS:
        if not (PRED / ds / "Persistence.npz").exists():
            continue
        times, ws, obs = load_series(ds)
        tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
        Y = targets(ws, te)
        y_range = float(np.nanmax(ws[cut2:]) - np.nanmin(ws[cut2:]))
        P, EX = load_models(ds, te)
        ref, bl = P["Persistence"][:, :, 0], P["Blend"][:, :, 0]
        t_org = times[te]
        season = np.array([SEASON[m] for m in t_org.month])
        thr_ramp = {h: float(np.quantile(np.abs(ws[tr + h] - ws[tr]), 0.9)) for h in HORIZONS}
        thr_strong = float(np.quantile(ws[:cut2][obs[:cut2]], STRONG_Q))
        cell_rows = []
        for model, A in P.items():
            for j, h in enumerate(HORIZONS):
                if not np.isfinite(A[:, j, :]).all():
                    continue
                E = A[:, j, :] - Y[:, j:j + 1]
                er, eb = ref[:, j] - Y[:, j], bl[:, j] - Y[:, j]
                sq = np.mean(E ** 2, axis=1)
                for s in range(E.shape[1]):
                    rows.append(dict(dataset=ds, model=model, seed=s, horizon=H_LABEL[j], h=h, MAE=mae(E[:, s]),
                                     RMSE=rmse(E[:, s]), bias=float(np.mean(E[:, s])),
                                     skill=1 - rmse(E[:, s]) / rmse(er)))
                r_seeds = [rmse(E[:, s]) for s in range(E.shape[1])]
                sk, sk_lo, sk_hi = skill_ci(sq, er ** 2, t_org, seed=j)
                sb, sb_lo, sb_hi = skill_ci(sq, eb ** 2, t_org, seed=j + 10)
                stat, p, ndays, lag = dm_daily(sq, er ** 2, t_org) if model != "Persistence" else (np.nan, np.nan, 0, 0)
                rec = dict(dataset=ds, model=model, horizon=H_LABEL[j], h=h,
                           MAE=np.mean([mae(E[:, s]) for s in range(E.shape[1])]),
                           RMSE=np.mean(r_seeds), RMSE_sd=np.std(r_seeds, ddof=1) if len(r_seeds) > 1 else 0.0,
                           bias=float(np.mean(E)), skill=1 - np.mean(r_seeds) / rmse(er),
                           skill_pool=sk, skill_lo=sk_lo, skill_hi=sk_hi,
                           skill_blend=sb, skill_blend_lo=sb_lo, skill_blend_hi=sb_hi,
                           dm_stat=stat, dm_p=p, dm_days=ndays, dm_lag=lag, n_seeds=E.shape[1])
                agg.append(rec)
                cell_rows.append(rec)
                for sn in ("DJF", "MAM", "JJA", "SON"):
                    m = season == sn
                    if m.sum() < 1000:
                        continue
                    seas.append(dict(dataset=ds, model=model, horizon=H_LABEL[j], season=sn, n=int(m.sum()),
                                     RMSE=np.mean([rmse(E[m, s]) for s in range(E.shape[1])]),
                                     RMSE_persistence=rmse(er[m]), RMSE_blend=rmse(eb[m])))
                for rg, (a, b) in {"calm (<4 m/s)": (0, 4), "moderate (4-12 m/s)": (4, 12),
                                   "strong (>=12 m/s)": (12, 99)}.items():
                    m = (Y[:, j] >= a) & (Y[:, j] < b)
                    if m.sum() < 200:
                        continue
                    regs.append(dict(dataset=ds, model=model, horizon=H_LABEL[j], regime=rg, n=int(m.sum()),
                                     RMSE=np.mean([rmse(E[m, s]) for s in range(E.shape[1])]),
                                     RMSE_persistence=rmse(er[m]), bias=float(np.mean(E[m]))))
                arec = dict(dataset=ds, model=model, horizon=H_LABEL[j])
                if ds in ("kelmarsh", "nrelm2"):
                    pe = [rmse(pcurve(A[:, j, s]) - pcurve(Y[:, j])) / RATED_KW * 100 for s in range(A.shape[2])]
                    arec["power_nrmse_pct"] = float(np.mean(pe))
                    arec["bias"] = float(np.mean(E))
                if ds in ("sdwpf", "ndbc44025"):
                    if ds == "sdwpf":
                        ob = events(ws[te], Y[:, j], thr_ramp[h], "ramp")
                        fc = lambda s: events(ws[te], A[:, j, s], thr_ramp[h], "ramp")
                        arec["threshold"] = thr_ramp[h]
                    else:
                        ob = events(None, Y[:, j], thr_strong, "exceed")
                        fc = lambda s: events(None, A[:, j, s], thr_strong, "exceed")
                        arec["threshold"] = thr_strong
                    sc = np.array([contingency(ob, fc(s)) for s in range(A.shape[2])], dtype=float)
                    arec.update(event_rate=float(np.mean(ob != 0)),
                                forecast_rate=float(np.mean([np.mean(fc(s) != 0) for s in range(A.shape[2])])),
                                POD=np.nanmean(sc[:, 0]) if np.isfinite(sc[:, 0]).any() else np.nan,
                                FAR=np.nanmean(sc[:, 1]) if np.isfinite(sc[:, 1]).any() else np.nan,
                                CSI=np.nanmean(sc[:, 2]) if np.isfinite(sc[:, 2]).any() else np.nan)
                app.append(arec)
                if model in ("IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+AIFS"):
                    tt = times[te + h]
                    for lab, m in (("experimental AIFS period", tt < AIFS_SWITCH), ("operational AIFS period", tt >= AIFS_SWITCH)):
                        ver.append(dict(dataset=ds, model=model, horizon=H_LABEL[j], period=lab, n=int(m.sum()),
                                        RMSE=rmse(E[m, 0]), RMSE_persistence=rmse(er[m]), RMSE_blend=rmse(eb[m])))
                if model in EX:
                    chm.append(dict(dataset=ds, model=model, horizon=H_LABEL[j], RMSE_mean=rmse(E[:, 0]),
                                    RMSE_median=rmse(EX[model][:, j] - Y[:, j])))
        # Holm adjustment of the DM p-values within each horizon of this dataset
        cr = pd.DataFrame(cell_rows)
        for h in HORIZONS:
            m = (cr.h == h) & cr.dm_p.notna()
            adj = holm(cr.loc[m, "dm_p"].to_numpy())
            for (i, row), a in zip(cr[m].iterrows(), adj):
                for r in agg:
                    if r["dataset"] == ds and r["model"] == row.model and r["h"] == h:
                        r["dm_p_holm"] = float(a)
        # model confidence sets with three mean block lengths
        for j, h in enumerate(HORIZONS):
            cand = [m for m in MAIN if m in P and np.isfinite(P[m][:, j, :]).all()]
            L = np.column_stack([np.mean((P[m][:, j, :] - Y[:, j:j + 1]) ** 2, axis=1) for m in cand])
            Ld = daily_means(L, t_org)
            res = {b: model_confidence_set(Ld, alpha=0.10, B=2000, mean_block=b, seed=j) for b in (3, 5, 10)}
            for k, m in enumerate(cand):
                mcs_rows.append(dict(dataset=ds, model=m, horizon=H_LABEL[j], in_mcs=bool(res[5][0][k]),
                                     mcs_p=float(res[5][1][k]), in_mcs_b3=bool(res[3][0][k]),
                                     in_mcs_b10=bool(res[10][0][k]), n_days=int(Ld.shape[0]), n_candidates=len(cand)))
        for f in sorted((PRED / ds / "prob").glob("*.npz")):
            d = np.load(f)
            Q, D = d["q"].astype(float), d["dec"].astype(float)
            for j, h in enumerate(HORIZONS):
                y = Y[:, j]
                cov, pinaw, wink = interval_scores(y, Q[:, j, 0], Q[:, j, 2], alpha=0.2, y_range=y_range)
                Ds = np.sort(D[:, j], axis=1)
                pin = np.mean([pinball(y, Ds[:, QLEVELS.index(a)], a) for a in (0.1, 0.5, 0.9)])
                inside = (y >= Q[:, j, 0]) & (y <= Q[:, j, 2])
                rec = dict(dataset=ds, model=f.stem, horizon=H_LABEL[j], h=h, PICP80=cov, PINAW80=pinaw,
                           Winkler80=wink, CRPS=crps_deciles(y, Ds), pinball=pin)
                for sn in ("DJF", "MAM", "JJA", "SON"):
                    if (season == sn).sum() >= 1000:
                        rec[f"PICP80_{sn}"] = float(inside[season == sn].mean())
                prob.append(rec)
        print(ds, "done", flush=True)
    pd.DataFrame(rows).to_csv(RES / "metrics_by_seed.csv", index=False)
    a = pd.DataFrame(agg).merge(pd.DataFrame(mcs_rows), on=["dataset", "model", "horizon"], how="left")
    a.sort_values(["dataset", "h", "RMSE"]).to_csv(RES / "metrics.csv", index=False)
    for name, obj in (("seasons", seas), ("regimes", regs), ("application", app), ("prob_metrics", prob),
                      ("nwp_versions", ver), ("chronos_median", chm)):
        pd.DataFrame(obj).to_csv(RES / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    for ds in a.dataset.unique():
        t = a[a.dataset == ds].pivot(index="model", columns="h", values="RMSE").round(3)
        mm = a[a.dataset == ds].pivot(index="model", columns="h", values="in_mcs")
        print(f"\n=== {ds}  RMSE (m/s), mean over seeds; * = in 90% MCS ===")
        print(t.astype(str).where(mm != True, t.astype(str) + "*").sort_values(1).to_string())


if __name__ == "__main__":
    main()
