"""Round 2, item AH: validation-origin forecasts for the 11 models that had none
(ARIMA, LightGBM, LightGBM-res, LightGBM-spatial, Chronos-2 (ctx 512), Chronos-2+cov, IFS-MOS, AIFS-MOS,
AIFS-MOS+blend, LightGBM+IFS, LightGBM+AIFS), with a fidelity check against the saved TEST forecasts.

Compute location
  CPU: ARIMA (statsmodels), LightGBM (4 threads), the linear MOS fits and all bookkeeping.
  GPU (CUDA only; the script stops with an error when CUDA is missing for the Chronos parts, no CPU fallback):
  Chronos-2 inference. GPU timings are under load because another project shares the GPU.

Fidelity: the fitting and prediction code is the code of run_baselines.py (fit_lgb, features, residual_features,
spatial_features, arima, the MOS and NWP code copied line by line in nwp_both) and of run_chronos.py (run_plain,
run_cov). The same fitted model predicts the validation and the test origins; the test forecasts are compared with the saved
results/preds/<dataset>/<model>.npz and the maximum absolute difference (m/s) per model, dataset and horizon is written to
results/r2rev/val_fidelity.csv. A model is accepted when the maximum is at most 1e-4 m/s.
For Chronos-2 the saved test forecasts are the float32 outputs of a GPU run, so the comparison is to float32 noise.
For Chronos-2+cov the check runs on every 5th test origin (full test inference takes about 20 minutes per run).

Validation-error caveats written to results/r2rev/val_flags.json (optimistic = the validation period influenced the model):
  ARIMA: parameters and order from the training period only (clean).
  LightGBM, -res, -spatial, +IFS, +AIFS: n_estimators chosen by early stopping on the validation period (optimistic);
     -res also has the blend and climatology features fitted on training plus validation data.
  IFS-MOS, AIFS-MOS: least squares on training origins only (clean); the +blend variants use the blend coefficient fitted on
     training plus validation data, and every MOS falls back to climatology (or the blend) where the NWP value is missing.
  Chronos-2 (both): zero-shot, nothing fitted (clean).

Outputs (benchmark/results/r2rev/): val_preds/<dataset>/<model>.npz (origins_val, y_pred_val), val_fidelity.csv,
  val_flags.json, logs/val_preds.log
Usage: python -I r2rev_val_preds.py [dataset ...] [--parts=arima,lgb,nwp,chronos]
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import run_baselines as rb
from common import (DATASETS, HORIZONS, H_LABEL, QLEVELS, RES, PRED, PROC, load_series, load_aux, origins_and_split,
                    targets, write_json)
from refs import reference_set, climatology, blend, clim_at

OUT = RES / "r2rev"
VAL = OUT / "val_preds"
NWP_H = rb.NWP_H
FID = []


def save_val(ds, model, org_va, P):
    d = VAL / ds
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{model}.npz", origins_val=org_va, y_pred_val=np.asarray(P, np.float32))


def fidelity(ds, model, te, P_te, org_check=None):
    """Compare re-computed test forecasts (n_te, 4) with the saved file; org_check = subset of test origins used."""
    saved = np.load(PRED / ds / f"{model}.npz")
    assert np.array_equal(saved["origins"], te)
    S = saved["y_pred"].astype(float)
    if org_check is not None:
        S = S[np.searchsorted(te, org_check)]
    for j, hl in enumerate(H_LABEL):
        a, b = S[:, j], np.asarray(P_te, float)[:, j]
        nan_match = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        ok = np.isfinite(a) & np.isfinite(b)
        FID.append(dict(dataset=ds, model=model, horizon=hl, n=int(ok.sum()), n_nan_saved=int(np.isnan(a).sum()),
                        nan_pattern_equal=nan_match,
                        max_abs_diff=float(np.abs(a[ok] - b[ok]).max()) if ok.any() else np.nan,
                        mean_abs_diff=float(np.abs(a[ok] - b[ok]).mean()) if ok.any() else np.nan))


# ---------------------------------------------------------------- ARIMA with the order stored in the run log of run_baselines
def arima_fixed(ws, cut1, orgs, order):
    """run_baselines.arima without the AIC search (whose winner flips between near-tied orders from one environment to the
    next); the order is the one logged by the original run (results/logs/baselines_<dataset>.json). Same SARIMAX fit,
    same filtering, parameters fixed after the training fit."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    mu, sd = np.nanmean(ws[:cut1]), np.nanstd(ws[:cut1])
    z = (ws - mu) / sd
    p, _, q = order
    res = SARIMAX(z[:cut1], order=(p, 0, q), trend="n").fit(disp=False, maxiter=300)
    full = res.apply(z)
    A = full.filter_results.filtered_state
    Tm = full.filter_results.transition[:, :, 0]
    Z = full.filter_results.design[:, :, 0]
    return [np.stack([(Z @ np.linalg.matrix_power(Tm, h) @ A[:, o])[0] for h in HORIZONS], axis=1) * sd + mu for o in orgs]


# ---------------------------------------------------------------- LightGBM (same fits as run_baselines.lightgbm_point)
def lgb_both(Xtr, Ytr, Xva, Yva, Xte, horizons=HORIZONS, off_va=None, off_te=None):
    pick = lambda X, j: X[j] if isinstance(X, list) else X
    nva = len(Xva[0]) if isinstance(Xva, list) else len(Xva)
    nte = len(Xte[0]) if isinstance(Xte, list) else len(Xte)
    pv, pt, iters = np.full((nva, 4), np.nan), np.full((nte, 4), np.nan), {}
    for j, h in enumerate(HORIZONS):
        if h not in horizons:
            continue
        m = rb.fit_lgb(pick(Xtr, j), Ytr[:, j], pick(Xva, j), Yva[:, j])
        pv[:, j] = m.predict(pick(Xva, j)) + (0 if off_va is None else off_va[:, j])
        pt[:, j] = m.predict(pick(Xte, j)) + (0 if off_te is None else off_te[:, j])
        iters[h] = int(m.best_iteration_)
    return pv, pt, iters


# ---------------------------------------------------------------- NWP (run_baselines.nwp_models, with validation output)
def nwp_both(name, times, ws, tr, va, te, Xb, Ytr, Yva, tab, rho, clim_va, clim_te):
    p = PROC / f"nwp_{name}.csv"
    if not p.exists():
        return {}, {}, {}
    nwp = pd.read_csv(p, parse_dates=["time"])
    keys = ("IFS-MOS", "AIFS-MOS", "IFS-MOS+blend", "AIFS-MOS+blend")
    ov = {m: np.full((len(va), 4), np.nan) for m in keys}
    ot = {m: np.full((len(te), 4), np.nan) for m in keys}
    lists = {src: ([], [], []) for src in ("ifs", "aifs")}
    Ys = {src: (Ytr.copy(), Yva.copy()) for src in ("ifs", "aifs")}
    B = {s: blend(tab, times, ws, o, rho) for s, o in (("tr", tr), ("va", va), ("te", te))}
    iters = {}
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
        hod = lambda o: 2 * np.pi * ((times[o + h].hour * 60 + times[o + h].minute) / 1440.0)
        for src, tag in (("ifs", "IFS"), ("aifs", "AIFS")):
            v = cols[src]["ws"]
            A = lambda o, extra=None: np.column_stack([np.ones(len(o)), v[o + h], np.sin(hod(o)), np.cos(hod(o))]
                                                      + ([] if extra is None else [extra]))
            for suffix, xtr, xva, xte in (("", None, None, None), ("+blend", btr, B["va"][:, j], B["te"][:, j])):
                coef, *_ = np.linalg.lstsq(A(ftr, xtr), ws[ftr + h], rcond=None)
                for out, o, xx, cl, bb in ((ov, va, xva, clim_va, B["va"]), (ot, te, xte, clim_te, B["te"])):
                    pr = A(o, xx) @ coef
                    miss = ~np.isfinite(pr)
                    pr[miss] = cl[miss, j] if suffix == "" else bb[miss, j]
                    out[f"{tag}-MOS{suffix}"][:, j] = pr

            def add(X, o):
                X = X.copy()
                X["nwp_ws"] = cols[src]["ws"][o + h]
                X["nwp_sin"], X["nwp_cos"] = cols[src]["sin"][o + h], cols[src]["cos"][o + h]
                return X
            for L, X, o in zip(lists[src], Xb, (tr, va, te)):
                L.append(add(X, o))
            Ys[src][0][~np.isfinite(cols[src]["ws"][tr + h]), j] = np.nan
            Ys[src][1][~np.isfinite(cols[src]["ws"][va + h]), j] = np.nan
    lg_v, lg_t = {}, {}
    for src, tag in (("ifs", "IFS"), ("aifs", "AIFS")):
        Ltr, Lva, Lte = lists[src]
        pv, pt, it = lgb_both(Ltr, Ys[src][0], Lva, Ys[src][1], Lte, horizons=list(NWP_H))
        lg_v[f"LightGBM+{tag}"], lg_t[f"LightGBM+{tag}"] = pv, pt
        iters[f"LightGBM+{tag}"] = it
    ov.update(lg_v)
    ot.update(lg_t)
    return ov, ot, iters


def run_cpu(name, parts, log):
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    tab, rho = reference_set(name, times, ws, obs, tr, va, cut2)
    Ytr, Yva = targets(ws, tr), targets(ws, va)
    Xtr, Xva, Xte = (rb.features(times, ws, o) for o in (tr, va, te))
    if "arima" in parts:
        t0 = time.time()
        order = json.load(open(RES / "logs" / f"baselines_{name}.json"))["arima_order"]
        pv, pt = arima_fixed(ws, cut1, (va, te), order)
        save_val(name, "ARIMA", va, pv)
        fidelity(name, "ARIMA", te, pt)
        l = {}
        rb.arima(ws, cut1, te[:20], l)                       # order the AIC search picks in this environment (for the note)
        log[f"{name}__ARIMA"] = {"sec": round(time.time() - t0, 1), "order_logged_original_run": order,
                                 "order_aic_search_now": l["arima_order"]}
    if "lgb" in parts:
        t0 = time.time()
        pv, pt, it = lgb_both(Xtr, Ytr, Xva, Yva, Xte)
        save_val(name, "LightGBM", va, pv); fidelity(name, "LightGBM", te, pt)
        log[f"{name}__LightGBM"] = {"best_iter": it}
        R = {s: [rb.residual_features(times, ws, o, tab, rho, j, h) for j, h in enumerate(HORIZONS)]
             for s, o in (("tr", tr), ("va", va), ("te", te))}
        Btr, Bva, Bte = (blend(tab, times, ws, o, rho) for o in (tr, va, te))
        pv, pt, it = lgb_both(R["tr"], Ytr - Btr, R["va"], Yva - Bva, R["te"], off_va=Bva, off_te=Bte)
        save_val(name, "LightGBM-res", va, pv); fidelity(name, "LightGBM-res", te, pt)
        log[f"{name}__LightGBM-res"] = {"best_iter": it}
        aux = load_aux(name)
        if aux is not None:
            S = lambda o: pd.concat([rb.features(times, ws, o), rb.spatial_features(name, aux, ws, o, True, True)], axis=1)
            pv, pt, it = lgb_both(S(tr), Ytr, S(va), Yva, S(te))
            save_val(name, "LightGBM-spatial", va, pv); fidelity(name, "LightGBM-spatial", te, pt)
            log[f"{name}__LightGBM-spatial"] = {"best_iter": it}
        log[f"{name}__LightGBM_sec"] = round(time.time() - t0, 1)
    if "nwp" in parts and (PROC / f"nwp_{name}.csv").exists():
        t0 = time.time()
        clim_va, clim_te = climatology(tab, times, va), climatology(tab, times, te)
        ov, ot, it = nwp_both(name, times, ws, tr, va, te, (Xtr, Xva, Xte), Ytr, Yva, tab, rho, clim_va, clim_te)
        for k in ov:
            save_val(name, k, va, ov[k])
            fidelity(name, k, te, ot[k])
        log[f"{name}__NWP"] = {"sec": round(time.time() - t0, 1), "best_iter": it}


def run_chronos_parts(name, pipe, log):
    import run_chronos as rc
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    t0 = time.time()
    saved = np.load(PRED / name / "Chronos-2 (ctx 512).npz")
    Qv, Mv = rc.run_plain(pipe, ws, va, 512)
    d_q = float(np.abs(Qv - saved["q_val"]).max())
    save_val(name, "Chronos-2 (ctx 512)", va, Mv)
    _, Mt = rc.run_plain(pipe, ws, te, 512)
    fidelity(name, "Chronos-2 (ctx 512)", te, Mt)
    log[f"{name}__ctx512"] = {"max_abs_diff_val_quantiles_vs_saved_q_val": d_q, "sec": round(time.time() - t0, 1)}
    t0 = time.time()
    Qc, Mc = rc.run_cov(pipe, name, ws, va)
    save_val(name, "Chronos-2+cov", va, Mc)
    sub = te[::5]
    _, Mcs = rc.run_cov(pipe, name, ws, sub)
    Sfull = np.full((len(te), 4), np.nan)
    Sfull[::5] = Mcs
    saved = np.load(PRED / name / "Chronos-2+cov.npz")["y_pred"].astype(float)
    for j, hl in enumerate(H_LABEL):
        a, b = saved[::5, j], Mcs[:, j]
        ok = np.isfinite(a) & np.isfinite(b)
        FID.append(dict(dataset=name, model="Chronos-2+cov", horizon=hl, n=int(ok.sum()), n_nan_saved=int(np.isnan(a).sum()),
                        nan_pattern_equal=bool(np.array_equal(np.isnan(a), np.isnan(b))),
                        max_abs_diff=float(np.abs(a[ok] - b[ok]).max()), mean_abs_diff=float(np.abs(a[ok] - b[ok]).mean())))
    log[f"{name}__cov"] = {"sec": round(time.time() - t0, 1), "fidelity_subset": "every 5th test origin"}


FLAGS = {
    "ARIMA": "clean (parameters and order from the training period only)",
    "LightGBM": "optimistic (early stopping on the validation period)",
    "LightGBM-res": "optimistic (early stopping on validation; blend and climatology features fitted on training plus validation)",
    "LightGBM-spatial": "optimistic (early stopping on the validation period)",
    "LightGBM+IFS": "optimistic (early stopping on the validation period)",
    "LightGBM+AIFS": "optimistic (early stopping on the validation period)",
    "IFS-MOS": "clean (least squares on training origins; climatology fallback where NWP is missing)",
    "AIFS-MOS": "clean (least squares on training origins; climatology fallback where NWP is missing)",
    "IFS-MOS+blend": "slightly optimistic (blend coefficient fitted on training plus validation)",
    "AIFS-MOS+blend": "slightly optimistic (blend coefficient fitted on training plus validation)",
    "Chronos-2 (ctx 512)": "clean (zero-shot)",
    "Chronos-2+cov": "clean (zero-shot)",
}

if __name__ == "__main__":
    args = sys.argv[1:]
    parts = {a[len("--parts="):] for a in args if a.startswith("--parts=")}
    parts = set(",".join(parts).split(",")) if parts else {"arima", "lgb", "nwp", "chronos"}
    dss = [a for a in args if not a.startswith("--")] or DATASETS
    pipe = None
    if "chronos" in parts:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available: Chronos-2 inference must run on the GPU (no CPU fallback).")
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    OUT.mkdir(exist_ok=True)
    lf = OUT / "val_preds_log.json"
    log = json.load(open(lf)) if lf.exists() else {}
    for ds in dss:
        t0 = time.time()
        run_cpu(ds, parts, log)
        if pipe is not None:
            run_chronos_parts(ds, pipe, log)
        print(ds, "done", round(time.time() - t0, 1), "s", flush=True)
        write_json(lf, log)
        f = OUT / "val_fidelity.csv"
        new = pd.DataFrame(FID)
        if f.exists() and len(new):
            old = pd.read_csv(f)
            key = ["dataset", "model", "horizon"]
            old = old.merge(new[key].drop_duplicates(), on=key, how="left", indicator=True)
            old = old[old["_merge"] == "left_only"].drop(columns="_merge")
            new = pd.concat([old, new])
        if len(new):
            new.to_csv(f, index=False)
    write_json(OUT / "val_flags.json", FLAGS)
