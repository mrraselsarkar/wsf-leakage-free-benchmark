"""Round 3, item BB: strong-wind event at the NDBC 44025 buoy scored with a FIXED threshold of 12 m/s.
Compute: CPU only; counting on saved forecasts (benchmark/results/preds/ndbc44025/*.npz), no model is run or trained,
no GPU needed (small bookkeeping).

Loading, split, targets, load_models(), events() and contingency() are imported from evaluate.py / common.py, and the
scoring loop is the evaluate.py loop for the "exceed" event; the threshold is the only change.
Step 1 (sanity): with the percentile threshold (STRONG_Q = 0.9 of observed wind speed before the test period) the code
  must reproduce event_rate, forecast_rate, POD, FAR and CSI of ndbc44025 in results/application.csv.
Step 2: the same scores with thr = 12 m/s.
Outputs  benchmark/results/r3rev/events_fixed12.csv, events_fixed12.json
Usage    python -I benchmark/code/r3rev_fixed_events.py   (from the project root)
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import HORIZONS, H_LABEL, PRED, RES, load_series, origins_and_split, targets
from evaluate import events, contingency, load_models, STRONG_Q

DS, FIXED = "ndbc44025", 12.0
OUT = RES / "r3rev"
OUT.mkdir(exist_ok=True)

times, ws, obs = load_series(DS)
tr, va, te, cut1, cut2 = origins_and_split(DS, times, ws, obs)
Y = targets(ws, te)
P, _ = load_models(DS, te)
pre = ws[:cut2][obs[:cut2]]                       # same mask as evaluate.py (observed values before the test period)
thr_pct = float(np.quantile(pre, STRONG_Q))


def score(thr):
    rows = []
    for model, A in P.items():
        for j, h in enumerate(HORIZONS):
            if not np.isfinite(A[:, j, :]).all():
                continue
            ob = events(None, Y[:, j], thr, "exceed")
            fc = lambda s: events(None, A[:, j, s], thr, "exceed")
            sc = np.array([contingency(ob, fc(s)) for s in range(A.shape[2])], dtype=float)
            rows.append(dict(dataset=DS, model=model, horizon=H_LABEL[j], threshold=thr,
                             event_rate=float(np.mean(ob != 0)),
                             forecast_rate=float(np.mean([np.mean(fc(s) != 0) for s in range(A.shape[2])])),
                             POD=np.nanmean(sc[:, 0]) if np.isfinite(sc[:, 0]).any() else np.nan,
                             FAR=np.nanmean(sc[:, 1]) if np.isfinite(sc[:, 1]).any() else np.nan,
                             CSI=np.nanmean(sc[:, 2]) if np.isfinite(sc[:, 2]).any() else np.nan,
                             n_origins=int(len(ob)), n_events=int(np.sum(ob != 0))))
    return pd.DataFrame(rows)


# ---- step 1: reproduce application.csv with the percentile threshold
ref = pd.read_csv(RES / "application.csv")
ref = ref[ref.dataset == DS]
chk = score(thr_pct).merge(ref, on=["dataset", "model", "horizon"], suffixes=("", "_app"), how="outer", indicator=True)
assert (chk["_merge"] == "both").all(), chk[chk["_merge"] != "both"][["model", "horizon", "_merge"]]
diffs = {}
for c in ("threshold", "event_rate", "forecast_rate", "POD", "FAR", "CSI"):
    a, b = chk[c].to_numpy(float), chk[c + "_app"].to_numpy(float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), c
    diffs[c] = float(np.nanmax(np.abs(a - b))) if (~np.isnan(a)).any() else 0.0
sanity = {"rows_compared": int(len(chk)), "max_abs_diff": diffs, "max_abs_diff_overall": max(diffs.values()),
          "percentile_threshold_ms": thr_pct}

# ---- step 2: fixed 12 m/s
fx = score(FIXED)
fx.to_csv(OUT / "events_fixed12.csv", index=False)

# threshold exceedance rates by period (same masks as the percentile version)
test_obs = ws[cut2:][obs[cut2:]]
rates = {"pre_test_n_observed": int(len(pre)), "test_year_n_observed": int(len(test_obs)),
         "pre_test_start": str(times[0]), "pre_test_end": str(times[cut2 - 1]),
         "percentile_threshold_ms": thr_pct,
         "pct_threshold": {"pre_test": float(np.mean(pre >= thr_pct)), "test_year": float(np.mean(test_obs >= thr_pct))},
         "fixed_12": {"pre_test": float(np.mean(pre >= FIXED)), "test_year": float(np.mean(test_obs >= FIXED)),
                      "pre_test_k": int(np.sum(pre >= FIXED)), "test_year_k": int(np.sum(test_obs >= FIXED))},
         "fixed_12_event_rate_at_target_by_horizon": {r.horizon: [r.event_rate, r.n_events, r.n_origins]
                                                      for r in fx[fx.model == "Persistence"].itertuples()},
         "pct_event_rate_at_target_by_horizon": {r.horizon: float(r.event_rate) for r in ref[ref.model == "Persistence"].itertuples()}}
# months present before the test period
rates["pre_test_months"] = sorted({int(m) for m in times[:cut2][obs[:cut2]].month})

key = {}
hist = ["ARIMA", "LightGBM", "LSTM", "CNN-LSTM", "DLinear", "PatchTST", "VMD-LSTM-causal", "Chronos-2 (ctx 512)"]
nwp = ["IFS-MOS", "AIFS-MOS", "AIFS-MOS+blend", "LightGBM+IFS", "LightGBM+AIFS"]
for hz in ("10 min", "1 h", "6 h", "24 h"):
    d = fx[fx.horizon == hz].set_index("model")
    dp = ref[ref.horizon == hz].set_index("model")
    sel = lambda ms: {m: {"CSI": round(float(d.loc[m, "CSI"]), 4), "POD": round(float(d.loc[m, "POD"]), 4),
                          "FAR": round(float(d.loc[m, "FAR"]), 4),
                          "CSI_percentile": round(float(dp.loc[m, "CSI"]), 4)} for m in ms if m in d.index}
    hh = {m: float(d.loc[m, "CSI"]) for m in hist if m in d.index and np.isfinite(d.loc[m, "CSI"])}
    best_hist = max(hh, key=hh.get) if hh else None
    key[hz] = {"Persistence": sel(["Persistence"]), "Climatology": sel(["Climatology"]), "Blend": sel(["Blend"]),
               "history_alone_models": sel(hist), "best_history_alone": best_hist, "nwp_based": sel(nwp),
               "all_models_ranked_by_CSI_fixed12": [(m, round(float(v), 4)) for m, v in d.CSI.dropna().sort_values(ascending=False).items()][:8]}

out = {"sanity_percentile_vs_application_csv": sanity, "rates": rates, "key_csi": key,
       "note": "event = observed (or forecast) wind speed >= threshold at the target time; scores are seed means as in evaluate.py"}
(OUT / "events_fixed12.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"sanity": sanity, "rates": rates}, indent=1))
for hz in ("1 h", "6 h", "24 h"):
    print(hz, json.dumps(key[hz], indent=None)[:1800])
