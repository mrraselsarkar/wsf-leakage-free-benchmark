"""Reference forecasts, ARIMA and LightGBM models (point, quantiles, residual, spatial and NWP-based).

Models (all use data available at the origin; nothing from the test period is used to fit):
  Persistence      v(t+h) = v(t)
  Climatology      month-by-hour mean of all observed data before the test period (refs.py)
  Blend            reference of Nielsen et al. (1998) (refs.py)
  ARIMA            ARMA(p, q) on the standardised series (d = 0, no constant), order by AIC on the
                   last 60 days of training; forecasts from the Kalman-filtered state, parameters fixed
  LightGBM         direct model per horizon on 23 features of the 24-h history
  LightGBM-Q       19 quantile models per horizon (levels 0.05-0.95) for CQR, ACI and the CRPS
  LightGBM-res     LightGBM on the residual of the blend reference, with calendar and climatology features
  LightGBM-spatial LightGBM plus neighbouring turbines (Kelmarsh) or turbine clusters (SDWPF) and direction
  LightGBM-dir / LightGBM-neigh   ablations: direction alone / neighbours or clusters alone
  NWP models (buoy and mast; 6-h and 24-h horizons only, NaN elsewhere):
     IFS-raw, AIFS-raw            10-m NWP wind speed as forecast
     IFS-MOS, AIFS-MOS            y = a + b ws_nwp + c sin(hod) + d cos(hod)
     IFS-MOS+blend, AIFS-MOS+blend  as MOS plus the blend reference as a regressor
     LightGBM+IFS, LightGBM+AIFS  LightGBM features plus NWP wind speed and direction at the valid time
  MOS models are fitted on the training origins where both NWP archives exist.

Usage: python -I run_baselines.py [dataset ...] [--parts=ref,arima,lgb,lgbq,res,spatial,nwp]
"""
import sys, time, warnings, os, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import lightgbm as lgb
from statsmodels.tsa.statespace.sarimax import SARIMAX
from common import (DATASETS, HORIZONS, QLEVELS, RES, PROC, load_series, load_aux,
                    origins_and_split, targets, save_pred, write_json)
from refs import reference_set, climatology, blend, clim_at

warnings.filterwarnings("ignore")
NJOBS = int(os.environ.get("LGB_JOBS", "4"))
BASE = dict(learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.9, reg_lambda=1.0, n_estimators=2000, verbose=-1, random_state=0, n_jobs=NJOBS)
NWP_H = {36: "day1", 144: "day2"}


def persistence(ws, org):
    return np.repeat(ws[org][:, None], len(HORIZONS), axis=1)


def arima(ws, cut1, org_te, log):
    mu, sd = np.nanmean(ws[:cut1]), np.nanstd(ws[:cut1])
    z = (ws - mu) / sd
    sel = z[cut1 - 8640:cut1]                                      # last 60 days of training for order selection
    best = None
    for p in (1, 2, 3, 4):
        for q in (0, 1, 2):
            try:
                r = SARIMAX(sel, order=(p, 0, q), trend="n").fit(disp=False, maxiter=200)
                if best is None or r.aic < best[0]:
                    best = (r.aic, p, q)
            except Exception:
                pass
    _, p, q = best
    res = SARIMAX(z[:cut1], order=(p, 0, q), trend="n").fit(disp=False, maxiter=300)
    full = res.apply(z)                                            # same parameters, filter the whole series
    A = full.filter_results.filtered_state
    Tm = full.filter_results.transition[:, :, 0]
    Z = full.filter_results.design[:, :, 0]
    preds = [(Z @ np.linalg.matrix_power(Tm, h) @ A[:, org_te])[0] for h in HORIZONS]
    log["arima_order"] = [p, 0, q]
    log["arima_params"] = {k: round(float(v), 4) for k, v in zip(res.param_names, res.params)}
    return np.stack(preds, axis=1) * sd + mu


def features(times, ws, org):
    lags = [0, 1, 2, 3, 4, 5, 6, 9, 12, 18, 24, 36, 72, 143]
    X = {f"lag{l}": ws[org - l] for l in lags}
    for w in (6, 36, 144):
        win = ws[org[:, None] - np.arange(w)[None, :]]
        X[f"mean{w}"] = win.mean(1)
        if w < 144:
            X[f"std{w}"] = win.std(1)
    X["d1"] = ws[org] - ws[org - 1]
    X["d6"] = ws[org] - ws[org - 6]
    hod = (times[org].hour * 60 + times[org].minute) / 1440.0
    X["hod_sin"], X["hod_cos"] = np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod)
    return pd.DataFrame(X)


def residual_features(times, ws, org, tab, rho, j, h):
    """Calendar and climatology features for the residual model of horizon h."""
    X = features(times, ws, org)
    doy = np.asarray(times[org + h].dayofyear) / 365.25
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)
    X["clim_target"] = clim_at(tab, times, org + h)
    X["clim_origin"] = clim_at(tab, times, org)
    X["anom_origin"] = ws[org] - X["clim_origin"].to_numpy()
    X["blend"] = blend(tab, times, ws, org, rho)[:, j]
    return X


def spatial_features(name, aux, ws, org, use_dir=True, use_neigh=True):
    X = {}
    if use_dir:
        if name == "kelmarsh":
            th = np.deg2rad(aux["dir_t1"].to_numpy(float))
            X["dir_sin"], X["dir_cos"] = np.sin(th)[org], np.cos(th)[org]
        else:
            X["dir_sin"], X["dir_cos"] = aux["dir_sin"].to_numpy(float)[org], aux["dir_cos"].to_numpy(float)[org]
    if use_neigh:
        cols = [f"ws_t{k}" for k in range(2, 7)] if name == "kelmarsh" else [f"ws_c{k}" for k in range(6)]
        for c in cols:
            v = aux[c].to_numpy(float)
            for l in (0, 1, 3, 6):
                X[f"{c}_lag{l}"] = v[org - l]
            X[f"{c}_minus_target"] = v[org] - ws[org]
            X[f"{c}_d1"] = v[org] - v[org - 1]
    return pd.DataFrame(X)


def fit_lgb(Xtr, ytr, Xva, yva, objective="l2", alpha=None):
    kw = dict(objective=objective, **BASE)
    if alpha is not None:
        kw["alpha"] = alpha
    m = lgb.LGBMRegressor(**kw)
    ok_tr, ok_va = np.isfinite(ytr), np.isfinite(yva)
    m.fit(Xtr[ok_tr], ytr[ok_tr], eval_set=[(Xva[ok_va], yva[ok_va])],
          eval_metric="quantile" if objective == "quantile" else "l2",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def lightgbm_point(Xtr, Ytr, Xva, Yva, Xte, log, tag, horizons=HORIZONS, offset_te=None):
    """Direct model per horizon. X* may be lists (one frame per horizon). offset_te is added to the
    prediction (residual models)."""
    n = len(Xte[0]) if isinstance(Xte, list) else len(Xte)
    out, iters = np.full((n, len(HORIZONS)), np.nan), {}
    pick = lambda X, j: X[j] if isinstance(X, list) else X
    for j, h in enumerate(HORIZONS):
        if h not in horizons:
            continue
        m = fit_lgb(pick(Xtr, j), Ytr[:, j], pick(Xva, j), Yva[:, j])
        out[:, j] = m.predict(pick(Xte, j)) + (0 if offset_te is None else offset_te[:, j])
        iters[h] = int(m.best_iteration_)
    log[f"{tag}_best_iter"] = iters
    return out


def lightgbm_quantiles(Xtr, Ytr, Xva, Yva, Xte):
    Qte = np.zeros((len(Xte), len(HORIZONS), len(QLEVELS)), np.float32)
    Qva = np.zeros((len(Xva), len(HORIZONS), len(QLEVELS)), np.float32)
    for j in range(len(HORIZONS)):
        for k, a in enumerate(QLEVELS):
            m = fit_lgb(Xtr, Ytr[:, j], Xva, Yva[:, j], objective="quantile", alpha=a)
            Qte[:, j, k], Qva[:, j, k] = m.predict(Xte), m.predict(Xva)
    return Qte, Qva


def nwp_models(name, times, ws, tr, va, te, Xb, Ytr, Yva, log, tab, rho, clim_te):
    p = PROC / f"nwp_{name}.csv"
    if not p.exists():
        return
    nwp = pd.read_csv(p, parse_dates=["time"])
    assert len(nwp) == len(ws)
    keys = ("IFS-raw", "AIFS-raw", "IFS-MOS", "AIFS-MOS", "IFS-MOS+blend", "AIFS-MOS+blend")
    out = {m: np.full((len(te), len(HORIZONS)), np.nan) for m in keys}
    lists = {src: ([], [], []) for src in ("ifs", "aifs")}
    Ys = {src: (Ytr.copy(), Yva.copy()) for src in ("ifs", "aifs")}
    B = {s: blend(tab, times, ws, o, rho) for s, o in (("tr", tr), ("va", va), ("te", te))}
    for j, h in enumerate(HORIZONS):
        if h not in NWP_H:
            for src in lists:
                for L, X in zip(lists[src], Xb):
                    L.append(X)
            continue
        d = NWP_H[h]
        cols = {src: {s: nwp[f"{src}_{k}_{d}"].to_numpy(float) for s, k in (("ws", "ws"), ("sin", "dsin"), ("cos", "dcos"))}
                for src in ("ifs", "aifs")}
        both = lambda o: np.isfinite(cols["ifs"]["ws"][o + h]) & np.isfinite(cols["aifs"]["ws"][o + h])
        ftr = tr[both(tr) & np.isfinite(ws[tr + h])]
        btr = B["tr"][both(tr) & np.isfinite(ws[tr + h]), j]
        log[f"nwp_train_origins_h{h}"] = int(len(ftr))
        log[f"nwp_train_start_h{h}"] = str(times[ftr[0]])
        hod = lambda o: 2 * np.pi * ((times[o + h].hour * 60 + times[o + h].minute) / 1440.0)
        for src, tag in (("ifs", "IFS"), ("aifs", "AIFS")):
            v = cols[src]["ws"]
            out[f"{tag}-raw"][:, j] = v[te + h]
            A = lambda o, extra=None: np.column_stack([np.ones(len(o)), v[o + h], np.sin(hod(o)), np.cos(hod(o))]
                                                      + ([] if extra is None else [extra]))
            for suffix, xtr, xte in (("", None, None), ("+blend", btr, B["te"][:, j])):
                coef, *_ = np.linalg.lstsq(A(ftr, xtr), ws[ftr + h], rcond=None)
                pr = A(te, xte) @ coef
                miss = ~np.isfinite(pr)
                pr[miss] = clim_te[miss, j] if suffix == "" else B["te"][miss, j]
                out[f"{tag}-MOS{suffix}"][:, j] = pr
                log[f"{tag}_MOS{suffix}_coef_h{h}"] = [round(float(c), 4) for c in coef]
                log[f"{tag}_MOS{suffix}_missing_test_h{h}"] = int(miss.sum())

            def add(X, o):
                X = X.copy()
                X["nwp_ws"] = cols[src]["ws"][o + h]
                X["nwp_sin"], X["nwp_cos"] = cols[src]["sin"][o + h], cols[src]["cos"][o + h]
                return X
            for L, X, o in zip(lists[src], Xb, (tr, va, te)):
                L.append(add(X, o))
            Ys[src][0][~np.isfinite(cols[src]["ws"][tr + h]), j] = np.nan
            Ys[src][1][~np.isfinite(cols[src]["ws"][va + h]), j] = np.nan
    for k, v in out.items():
        save_pred(name, k, te, v)
    for src, tag in (("ifs", "IFS"), ("aifs", "AIFS")):
        Ltr, Lva, Lte = lists[src]
        save_pred(name, f"LightGBM+{tag}", te,
                  lightgbm_point(Ltr, Ys[src][0], Lva, Ys[src][1], Lte, log, f"lgb_{src}", horizons=list(NWP_H)))


def run(name, parts):
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    logf = RES / "logs" / f"baselines_{name}.json"
    log = json.load(open(logf)) if logf.exists() else {}
    log.update({"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "train_start": str(times[tr[0]]), "val_start": str(times[cut1]), "test_start": str(times[cut2]),
                "test_end": str(times[te[-1]])})
    sec = log.setdefault("sec", {})
    tab, rho = reference_set(name, times, ws, obs, tr, va, cut2)
    log["blend_rho"] = [round(r, 4) for r in rho]
    clim_te = climatology(tab, times, te)
    if "ref" in parts:
        t0 = time.time()
        save_pred(name, "Persistence", te, persistence(ws, te))
        save_pred(name, "Climatology", te, clim_te)
        save_pred(name, "Blend", te, blend(tab, times, ws, te, rho))
        sec["reference"] = round(time.time() - t0, 1)
    if "arima" in parts:
        t0 = time.time()
        save_pred(name, "ARIMA", te, arima(ws, cut1, te, log))
        sec["ARIMA"] = round(time.time() - t0, 1)
    Xtr, Xva, Xte = features(times, ws, tr), features(times, ws, va), features(times, ws, te)
    Ytr, Yva = targets(ws, tr), targets(ws, va)
    if "lgb" in parts:
        t0 = time.time()
        save_pred(name, "LightGBM", te, lightgbm_point(Xtr, Ytr, Xva, Yva, Xte, log, "lgb"))
        sec["LightGBM"] = round(time.time() - t0, 1)
    if "lgbq" in parts:
        t0 = time.time()
        Qte, Qva = lightgbm_quantiles(Xtr, Ytr, Xva, Yva, Xte)
        save_pred(name, "LightGBM-Q", te, Qte[:, :, QLEVELS.index(0.5)], quantiles=Qte,
                  extra={"q_val": Qva, "origins_val": va})
        sec["LightGBM-Q"] = round(time.time() - t0, 1)
    if "res" in parts:
        t0 = time.time()
        R = {s: [residual_features(times, ws, o, tab, rho, j, h) for j, h in enumerate(HORIZONS)]
             for s, o in (("tr", tr), ("va", va), ("te", te))}
        Btr, Bva, Bte = (blend(tab, times, ws, o, rho) for o in (tr, va, te))
        save_pred(name, "LightGBM-res", te, lightgbm_point(R["tr"], Ytr - Btr, R["va"], Yva - Bva, R["te"], log,
                                                           "lgb_res", offset_te=Bte))
        sec["LightGBM-res"] = round(time.time() - t0, 1)
    aux = load_aux(name)
    if "spatial" in parts and aux is not None:
        t0 = time.time()
        for tag, ud, un in (("LightGBM-spatial", True, True), ("LightGBM-dir", True, False),
                            ("LightGBM-neigh", False, True)):
            S = lambda o: pd.concat([features(times, ws, o), spatial_features(name, aux, ws, o, ud, un)], axis=1)
            save_pred(name, tag, te, lightgbm_point(S(tr), Ytr, S(va), Yva, S(te), log, tag.lower()))
        sec["LightGBM-spatial (3 variants)"] = round(time.time() - t0, 1)
    if "nwp" in parts:
        t0 = time.time()
        nwp_models(name, times, ws, tr, va, te, (Xtr, Xva, Xte), Ytr, Yva, log, tab, rho, clim_te)
        sec["NWP models"] = round(time.time() - t0, 1)
    write_json(logf, log)
    print(name, {k: v for k, v in log.items() if not k.startswith("_")}, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    parts = {a[len("--parts="):] for a in args if a.startswith("--parts=")}
    parts = set(",".join(parts).split(",")) if parts else {"ref", "arima", "lgb", "lgbq", "res", "spatial", "nwp"}
    for ds in ([a for a in args if not a.startswith("--")] or DATASETS):
        run(ds, parts)
