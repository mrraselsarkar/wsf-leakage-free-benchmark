"""80% prediction intervals: raw quantiles, static conformalised quantile regression (CQR) and
adaptive conformal inference (ACI) of Gibbs and Candes (2021).

CQR: conformity scores s = max(q10 - y, y - q90) on the validation origins; the interval
[q10 - Q, q90 + Q] uses the ceil((n+1)(1-alpha))-th smallest score (Romano et al., 2019).
ACI: the level alpha_t is updated online, alpha_{t+1} = alpha_t + gamma (alpha - err_t), with
gamma = 0.005. The coverage outcome of a forecast is used only once its target time has passed,
so the update for horizon h lags h steps behind (delayed feedback).

Usage: python -I conformal.py [dataset ...]  -> results/preds/<ds>/prob/<model>.npz
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import DATASETS, HORIZONS, DECILES, PRED, load_series, origins_and_split, targets

ALPHA, GAMMA = 0.2, 0.005
GAMMA_SENS = [0.001, 0.02]            # sensitivity of ACI to its step size (supplement)
I10, I50, I90 = DECILES.index(0.1), DECILES.index(0.5), DECILES.index(0.9)
BASES = {"LightGBM": "LightGBM-Q", "Chronos-2": "Chronos-2 (ctx 512)"}


def qhat(s_sorted, level):
    m = len(s_sorted)
    if level >= 1:
        return s_sorted[-1]
    if level <= 0:
        return s_sorted[0]
    k = int(np.ceil(level * (m + 1)))
    return s_sorted[min(max(k, 1), m) - 1]


def aci(lo0, hi0, y, org, h, s_sorted, gamma=GAMMA):
    n = len(y)
    lo, hi, err = np.empty(n), np.empty(n), np.zeros(n)
    a, j, tgt = ALPHA, 0, org + h
    trace = np.empty(n)
    for i in range(n):
        while j < i and tgt[j] <= org[i]:
            a += gamma * (ALPHA - err[j])
            j += 1
        q = qhat(s_sorted, 1 - a)
        lo[i], hi[i] = lo0[i] - q, hi0[i] + q
        if lo[i] > hi[i]:
            lo[i] = hi[i] = 0.5 * (lo0[i] + hi0[i])
        err[i] = float(not (lo[i] <= y[i] <= hi[i]))
        trace[i] = a
    return lo, hi, trace


def run(ds):
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    Yte, Yva = targets(ws, te), targets(ws, va)
    out = PRED / ds / "prob"
    out.mkdir(parents=True, exist_ok=True)
    for tag, base in BASES.items():
        d = np.load(PRED / ds / f"{base}.npz")
        assert np.array_equal(d["origins"], te) and np.array_equal(d["origins_val"], va)
        Q, Qv = np.sort(d["q"].astype(float), axis=2), np.sort(d["q_val"].astype(float), axis=2)
        keys = ["raw", "CQR", "ACI"] + [f"ACI-{g}" for g in GAMMA_SENS]
        res = {k: np.zeros((len(te), len(HORIZONS), 3)) for k in keys}
        alpha_end = []
        for j, h in enumerate(HORIZONS):
            lo0, med, hi0 = Q[:, j, I10], Q[:, j, I50], Q[:, j, I90]
            s = np.sort(np.maximum(Qv[:, j, I10] - Yva[:, j], Yva[:, j] - Qv[:, j, I90]))
            q = qhat(s, 1 - ALPHA)
            res["raw"][:, j] = np.column_stack([lo0, med, hi0])
            res["CQR"][:, j] = np.column_stack([lo0 - q, med, hi0 + q])
            lo, hi, trace = aci(lo0, hi0, Yte[:, j], te, h, s)
            res["ACI"][:, j] = np.column_stack([lo, med, hi])
            alpha_end.append(round(float(trace[-1]), 4))
            for g in GAMMA_SENS:
                lo, hi, _ = aci(lo0, hi0, Yte[:, j], te, h, s, gamma=g)
                res[f"ACI-{g}"][:, j] = np.column_stack([lo, med, hi])
        for k, v in res.items():
            name = tag if k == "raw" else f"{tag}-{k}"
            np.savez_compressed(out / f"{name}.npz", origins=te, y_pred=Q[:, :, I50].astype(np.float32),
                                q=v.astype(np.float32), dec=Q.astype(np.float32))
        print(ds, tag, "ACI final alpha per horizon", alpha_end, flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        run(ds)
