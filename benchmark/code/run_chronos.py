"""Zero-shot Chronos-2 forecasts (no training or fine-tuning on any benchmark data).

Usage: python -I run_chronos.py [dataset ...] [--cov-only]
Compute: Chronos-2 inference runs on CUDA only (the script stops with an error when CUDA is missing; no CPU fallback);
array bookkeeping is on the CPU. --cov-only reruns "Chronos-2+cov" and leaves the two univariate runs untouched.
Point forecast = the median (the "mean" that pipe.predict_quantiles returns is the median: Chronos-2 predicts quantiles and no mean, and the
library sets this output to the 0.5 quantile; see chronos2/pipeline.py, "the median is returned as the mean here"). 19 quantile levels (0.05-0.95) are kept for the CRPS and the 80% interval.
Runs:
  Chronos-2 (ctx 144)   univariate, the 24 h input of the trained models
  Chronos-2 (ctx 512)   univariate, ~3.5 days; also run on the validation origins for conformal calibration
  Chronos-2+cov         512-step context with covariates:
                          Kelmarsh: wind speed of turbines 2-6 and wind direction (past covariates)
                          SDWPF:    six turbine-cluster means and wind direction (past covariates)
                          buoy, mast: AIFS 10-m wind speed as a known-future covariate. A value for valid time
                          T is the forecast issued 24 h before T if T <= t + 12 h, else the one issued 48 h
                          before T, so every covariate value was published before the origin t.
Gap handling (round 2, item AG; the first version interpolated the covariates in both directions over the whole record,
so a gap could be filled with a value from after the origin). Now every input is causal: the target series is the
`ws` of common.load_series (gaps of up to 3 steps = 30 min forward-filled by prepare_data.py, the same input as the
trained models; longer gaps stay NaN); the neighbor, direction and AIFS covariates are forward-filled over at most 3
steps (as prepare_data.py does for the aux file; NWP values are filled along valid time, which only reaches back to
forecasts issued earlier) and anything still missing stays NaN. Chronos-2 handles NaN natively: in the context
(target and past covariates) it builds an observation mask from the NaNs (model.py, `torch.isnan(context)`), and for
future covariates it masks NaN entries (`future_covariates_mask` inferred from NaN). No value is ever imputed from
later data and the neighbor-by-target substitution of the first version was dropped.
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from common import (DATASETS, HORIZONS, QLEVELS, RES, PROC, load_series, load_aux, origins_and_split,
                    save_pred, write_json)

MODEL_ID = "amazon/chronos-2"
HMAX = max(HORIZONS)
HIDX = [h - 1 for h in HORIZONS]
DAY1_STEPS = 72                       # use the day-1 NWP value up to 12 h after the origin


def ctx_index(org, ctx):
    idx = org[:, None] + np.arange(-ctx + 1, 1)[None, :]
    return idx, idx < 0


def run_plain(pipe, ws, org, ctx):
    idx, neg = ctx_index(org, ctx)
    X = ws[np.clip(idx, 0, None)].astype(np.float32)
    X[neg] = np.nan
    qs, ms = [], []
    for i in range(0, len(X), 512):
        q, mean = pipe.predict_quantiles(torch.as_tensor(X[i:i + 512])[:, None, :], prediction_length=HMAX,
                                         quantile_levels=QLEVELS)
        qs.append(torch.stack([qq[0] for qq in q]).float().cpu().numpy())
        ms.append(torch.stack([mm[0] for mm in mean]).float().cpu().numpy())
    Q = np.concatenate(qs)[:, HIDX, :]
    M = np.concatenate(ms)[:, HIDX]
    return Q, M


def ffill3(v):
    """Causal fill: forward fill over at most 3 steps (30 min); remaining gaps stay NaN."""
    return pd.Series(np.asarray(v, float)).ffill(limit=3).to_numpy(np.float32)


def covariates(name, ws):
    """Return (past covariate dict of full-length arrays, future covariate builder or None)."""
    aux = load_aux(name)
    if aux is not None:
        cols = [f"ws_t{k}" for k in range(2, 7)] if name == "kelmarsh" else [f"ws_c{k}" for k in range(6)]
        past = {c: aux[c].to_numpy(float) for c in cols}
        if name == "kelmarsh":
            th = np.deg2rad(aux["dir_t1"].to_numpy(float))
            past["dir_sin"], past["dir_cos"] = np.sin(th), np.cos(th)
        else:
            past["dir_sin"], past["dir_cos"] = aux["dir_sin"].to_numpy(float), aux["dir_cos"].to_numpy(float)
        past = {k: ffill3(v) for k, v in past.items()}
        return past, None
    nwp = pd.read_csv(PROC / f"nwp_{name}.csv")
    d1, d2 = ffill3(nwp["aifs_ws_day1"].to_numpy(float)), ffill3(nwp["aifs_ws_day2"].to_numpy(float))
    return {"aifs": d1}, (d1, d2)


def run_cov(pipe, name, ws, org, ctx=512):
    past, fut = covariates(name, ws)
    idx, neg = ctx_index(org, ctx)
    idxc = np.clip(idx, 0, None)
    qs, ms = [], []
    steps = np.arange(1, HMAX + 1)
    for i in range(0, len(org), 256):
        sl = slice(i, i + 256)
        inputs = []
        for r in range(idx[sl].shape[0]):
            ii = idxc[sl][r]
            tgt = ws[ii].astype(np.float32)
            tgt[neg[sl][r]] = np.nan
            item = {"target": tgt, "past_covariates": {k: v[ii] for k, v in past.items()}}
            if fut is not None:
                o = org[sl][r]
                fidx = o + steps
                item["future_covariates"] = {"aifs": np.where(steps <= DAY1_STEPS, fut[0][fidx], fut[1][fidx])}
            inputs.append(item)
        q, mean = pipe.predict_quantiles(inputs, prediction_length=HMAX, quantile_levels=QLEVELS)
        qs.append(torch.stack([qq[0] for qq in q]).float().cpu().numpy())
        ms.append(torch.stack([mm[0] for mm in mean]).float().cpu().numpy())
    Q = np.concatenate(qs)[:, HIDX, :]
    M = np.concatenate(ms)[:, HIDX]
    return Q, M


def run(pipe, name, log, cov_only=False):
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    for ctx in (() if cov_only else (144, 512)):
        t0 = time.time()
        Q, M = run_plain(pipe, ws, te, ctx)
        extra = {"median": Q[:, :, QLEVELS.index(0.5)]}
        if ctx == 512:
            Qv, _ = run_plain(pipe, ws, va, ctx)
            extra.update({"q_val": Qv, "origins_val": va})
        save_pred(name, f"Chronos-2 (ctx {ctx})", te, M, quantiles=Q, extra=extra)
        log[f"{name}__ctx{ctx}"] = {"n_test": int(len(te)), "sec": round(time.time() - t0, 1)}
        print(name, ctx, log[f"{name}__ctx{ctx}"], flush=True)
    t0 = time.time()
    Q, M = run_cov(pipe, name, ws, te)
    save_pred(name, "Chronos-2+cov", te, M, quantiles=Q, extra={"median": Q[:, :, QLEVELS.index(0.5)]})
    log[f"{name}__cov"] = {"n_test": int(len(te)), "sec": round(time.time() - t0, 1)}
    print(name, "cov", log[f"{name}__cov"], flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: Chronos-2 inference must run on the GPU (no CPU fallback).")
    pipe = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cuda")
    cov_only = "--cov-only" in sys.argv
    log = {"model_id": MODEL_ID}
    try:
        from huggingface_hub import model_info
        log["revision"] = model_info(MODEL_ID).sha
    except Exception as e:                                            # noqa: BLE001
        log["revision"] = f"unknown ({type(e).__name__})"
    for ds in ([a for a in sys.argv[1:] if not a.startswith("--")] or DATASETS):
        run(pipe, ds, log, cov_only)
    if cov_only:                                     # keep the earlier log of the univariate runs
        f = RES / "logs" / "chronos.json"
        old = json.load(open(f)) if f.exists() else {}
        old.update({k: v for k, v in log.items() if k.endswith("__cov")})
        old["cov_rerun_note"] = "Chronos-2+cov rerun in round 2 with the causal fill (item AG); timings under GPU load"
        log = old
    write_json(RES / "logs" / "chronos.json", log)
