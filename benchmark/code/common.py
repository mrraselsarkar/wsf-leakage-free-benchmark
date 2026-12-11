"""Shared settings and helpers for the wind speed forecasting benchmark.

All series are 10-min wind speed in m/s on a regular grid that covers two calendar years.
For three datasets the first year is used for training (1 January to 31 October) and
validation (1 November to 31 December) and the second year is the test year; SDWPF uses 2021
alone (see SPLITS). Forecasts are issued at an origin t (the last observed time step) for the
horizons in HORIZONS (steps of 10 min).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

BENCH = Path(__file__).resolve().parents[1]
PROC = BENCH / "data" / "processed"
RES = BENCH / "results"
PRED = RES / "preds"

DATASETS = ["kelmarsh", "sdwpf", "ndbc44025", "nrelm2"]
DS_LABEL = {
    "kelmarsh": "Kelmarsh (turbine)",
    "sdwpf": "SDWPF (farm)",
    "ndbc44025": "NDBC 44025 (offshore)",
    "nrelm2": "NREL M2 (mast, 80 m)",
}
# (series start, validation start, test start, series end). SDWPF recorded 2020 at a 15-min
# interval, so its 10-min benchmark uses 2021 alone; its 2020 record serves the climatology only.
SPLITS = {
    "kelmarsh":  ("2019-01-01", "2019-11-01", "2020-01-01", "2021-01-01"),
    "sdwpf":     ("2021-01-01", "2021-07-01", "2021-08-01", "2022-01-01"),
    "ndbc44025": ("2024-01-01", "2024-11-01", "2025-01-01", "2026-01-01"),
    "nrelm2":    ("2024-01-01", "2024-11-01", "2025-01-01", "2026-01-01"),
}
HORIZONS = [1, 6, 36, 144]          # 10 min, 1 h, 6 h, 24 h
H_LABEL = ["10 min", "1 h", "6 h", "24 h"]
LOOKBACK = 144                      # 24 h of 10-min history
SEEDS = [0, 1, 2, 3, 4]
QLEVELS = [round(0.05 * k, 2) for k in range(1, 20)]   # 0.05, 0.10, ..., 0.95
DECILES = QLEVELS                   # kept name: the quantile levels of the probabilistic forecasts
QUANTILES = QLEVELS
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def load_series(name):
    """Return (time index, wind speed with NaN for missing, observed mask).

    `ws` has short gaps (<= 3 steps) forward-filled so that inputs are causal;
    `obs` marks values that were really measured. Targets are scored only where
    obs is True.
    """
    df = pd.read_csv(PROC / f"{name}.csv", parse_dates=["time"])
    obs = df["observed"].to_numpy(bool)
    ws = df["ws"].to_numpy(float)
    return pd.DatetimeIndex(df["time"]), ws, obs


def load_aux(name):
    """Auxiliary inputs on the same grid (neighbouring turbines, direction, power), if any."""
    p = PROC / f"{name}_aux.csv"
    return pd.read_csv(p, parse_dates=["time"]) if p.exists() else None


def load_climsrc(name):
    """Extra pre-test records used for the climatology alone (SDWPF 2020, NDBC 2023), if any."""
    p = PROC / f"{name}_climsrc.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, parse_dates=["time"])
    return pd.Series(d["ws"].to_numpy(float), index=pd.DatetimeIndex(d["time"]))


def boundaries(name, times):
    _, v, t, _ = SPLITS[name]
    cut1 = int(np.searchsorted(times, pd.Timestamp(v)))
    cut2 = int(np.searchsorted(times, pd.Timestamp(t)))
    return cut1, cut2


def origins_and_split(name, times, ws, obs, lookback=LOOKBACK):
    """Valid forecast origins and their chronological train/val/test split.

    An origin t is valid when the full input window ws[t-L+1..t] is finite and every
    target ws[t+h] (h in HORIZONS) was really observed. Training origins have all targets
    before the validation start, validation origins all targets before the test start,
    and test origins lie in the test year with all targets inside it.
    """
    n = len(ws)
    hmax = max(HORIZONS)
    finite = np.isfinite(ws)
    c = np.concatenate([[0], np.cumsum(~finite)])
    t = np.arange(lookback - 1, n - hmax)
    win_ok = (c[t + 1] - c[t + 1 - lookback]) == 0
    tgt_ok = np.all([obs[t + h] for h in HORIZONS], axis=0)
    org = t[win_ok & tgt_ok]
    cut1, cut2 = boundaries(name, times)
    tr = org[org + hmax < cut1]
    va = org[(org >= cut1) & (org + hmax < cut2)]
    te = org[org >= cut2]
    return tr, va, te, cut1, cut2


def windows(ws, origins, lookback=LOOKBACK):
    idx = origins[:, None] + np.arange(-lookback + 1, 1)[None, :]
    return ws[idx]


def targets(ws, origins):
    return np.stack([ws[origins + h] for h in HORIZONS], axis=1)


def save_pred(dataset, model, origins, y_pred, seed=None, quantiles=None, extra=None):
    out = PRED / dataset
    out.mkdir(parents=True, exist_ok=True)
    tag = model if seed is None else f"{model}__seed{seed}"
    payload = {"origins": origins, "y_pred": np.asarray(y_pred, dtype=np.float32)}
    if quantiles is not None:
        payload["q"] = np.asarray(quantiles, dtype=np.float32)   # (n, n_h, n_q)
    if extra:
        payload.update(extra)
    np.savez_compressed(out / f"{tag}.npz", **payload)


# ---------------------------------------------------------------- metrics
def mae(e):
    return float(np.mean(np.abs(e)))


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def pinball(y, q, level):
    d = y - q
    return float(np.mean(np.maximum(level * d, (level - 1) * d)))


def crps_deciles(y, Q, levels=QLEVELS):
    """CRPS approximated by twice the mean quantile score over the given levels (19 levels 0.05-0.95).
    Q: (n, n_levels) forecast quantiles, sorted along the last axis first."""
    Qs = np.sort(Q, axis=1)
    return float(2 * np.mean([pinball(y, Qs[:, k], a) for k, a in enumerate(levels)]))


def interval_scores(y, lo, hi, alpha=0.2, y_range=None):
    cover = float(np.mean((y >= lo) & (y <= hi)))
    width = hi - lo
    pinaw = float(np.mean(width) / y_range) if y_range else float(np.mean(width))
    wink = width + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    return cover, pinaw, float(np.mean(wink))


def dm_test(e_model, e_ref, h):
    """Diebold-Mariano test on squared errors with Newey-West variance (lag h-1)
    and the Harvey-Leybourne-Newbold small-sample correction.
    e_model and e_ref may be (n,) errors or (n, n_seeds); with several seeds the loss is
    the squared error averaged over seeds. Negative statistic: model has lower loss.
    Returns (statistic, two-sided p-value)."""
    e_model, e_ref = np.asarray(e_model, float), np.asarray(e_ref, float)
    lm = np.mean(e_model ** 2, axis=1) if e_model.ndim == 2 else e_model ** 2
    lr = np.mean(e_ref ** 2, axis=1) if e_ref.ndim == 2 else e_ref ** 2
    d = lm - lr
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = np.mean(dc * dc)
    for k in range(1, h):
        w = 1.0 - k / h
        var += 2 * w * np.mean(dc[k:] * dc[:-k])
    var = max(var, 1e-12) / n
    stat = dbar / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= corr
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


def dm_daily(l_model, l_ref, origin_times, min_count=72):
    """Diebold-Mariano test on daily mean loss differentials (squared errors, seed-averaged).
    Newey-West variance with the lag rule floor(4 (T/100)^(2/9)) of Newey and West (1994), which
    covers the memory of 10-min forecast errors across days. Returns (statistic, two-sided p, n_days, lag)."""
    d = daily_means(np.column_stack([l_model - l_ref]), origin_times, min_count)[:, 0]
    T = len(d)
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    dc = d - d.mean()
    var = np.mean(dc * dc)
    for k in range(1, L + 1):
        var += 2 * (1 - k / (L + 1)) * np.mean(dc[k:] * dc[:-k])
    stat = d.mean() / np.sqrt(max(var, 1e-18) / T)
    p = 2 * (1 - stats.t.cdf(abs(stat), df=T - 1))
    return float(stat), float(p), T, L


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def daily_sums(sq, origin_times, min_count=72):
    """Per-day sums of squared errors (n, M) and counts, for days with at least min_count origins."""
    day = pd.DatetimeIndex(origin_times).normalize()
    df = pd.DataFrame(sq)
    g = df.groupby(day)
    cnt = g.size()
    keep = cnt >= min_count
    return g.sum()[keep].to_numpy(), cnt[keep].to_numpy()


def skill_ci(sq_model, sq_ref, origin_times, B=2000, mean_block=5, seed=0, level=0.95):
    """Skill 1 - RMSE_model / RMSE_ref with a stationary block bootstrap over days (origin-weighted RMSE)."""
    S, n = daily_sums(np.column_stack([sq_model, sq_ref]), origin_times)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_index(len(n), mean_block, B, rng)
    num = S[idx, 0].sum(1) / n[idx].sum(1)
    den = S[idx, 1].sum(1) / n[idx].sum(1)
    sk = 1 - np.sqrt(num / den)
    est = 1 - np.sqrt(S[:, 0].sum() / S[:, 1].sum())
    lo, hi = np.quantile(sk, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(est), float(lo), float(hi)


def daily_means(loss, origin_times, min_count=72):
    """Average a (n, M) loss matrix within calendar days; drop days with few origins."""
    day = pd.DatetimeIndex(origin_times).normalize()
    df = pd.DataFrame(loss)
    g = df.groupby(day)
    cnt = g.size()
    m = g.mean()[cnt >= min_count]
    return m.to_numpy()


def stationary_bootstrap_index(n, mean_block, B, rng):
    """Index matrix (B, n) of the stationary bootstrap of Politis and Romano (1994)."""
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    starts = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def model_confidence_set(L, alpha=0.10, B=2000, mean_block=5, seed=0):
    """Model confidence set of Hansen, Lunde and Nason (2011) with the T_max statistic.

    L: (T, M) losses (here daily mean squared errors). Returns (mask of models in the set,
    MCS p-value of every model)."""
    rng = np.random.default_rng(seed)
    T, M = L.shape
    idx = stationary_bootstrap_index(T, mean_block, B, rng)
    Lb = L[idx].mean(axis=1)                                   # (B, M) bootstrap means
    Lbar = L.mean(axis=0)
    alive = list(range(M))
    pvals = np.zeros(M)
    running = 0.0
    while len(alive) > 1:
        a = np.array(alive)
        dbar = Lbar[a] - Lbar[a].mean()
        db = Lb[:, a] - Lb[:, a].mean(axis=1, keepdims=True)
        var = np.mean((db - dbar) ** 2, axis=0)
        t = dbar / np.sqrt(np.maximum(var, 1e-18))
        tmax = t.max()
        tb = ((db - dbar) / np.sqrt(np.maximum(var, 1e-18))).max(axis=1)
        p = float(np.mean(tb >= tmax))
        worst = a[int(np.argmax(t))]
        running = max(running, p)
        pvals[worst] = running
        if p >= alpha:
            break
        alive.remove(worst)
    for i in alive:
        pvals[i] = 1.0 if len(alive) == 1 else max(running, pvals[i])
    inset = np.zeros(M, bool)
    inset[alive] = True
    return inset, pvals


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
