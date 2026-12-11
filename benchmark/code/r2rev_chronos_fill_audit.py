"""Round 2, item AG: how much of "Chronos-2 with covariates" touched filled covariate values, under the first version of
run_chronos.covariates() (two-sided interpolation over the whole record; neighbor gaps first replaced by the target series) and
under the causal version now in run_chronos.py (forward fill over at most 3 steps, the rest NaN).
Compute: CPU only (array bookkeeping, no model).

For every dataset, over the TEST origins (512-step context; 144 future steps for the AIFS covariate):
  share of test origins whose context window contains a value that the first version had imputed (interpolated or taken from
  the target) and that is NaN now;
  share of origins where the first version used a value from AFTER the origin: the origin lies inside a gap of a past covariate
  that both the first-version fill (neighbors: aux and target both missing) could not close from earlier data; for the future
  AIFS covariate, any of the 144 future values that was NaN in the archive (it was interpolated between valid times, so it
  could use forecasts issued after the origin);
  share of origins with NaN in the target context (identical in both versions: the target is never filled by Chronos code).
Output: benchmark/results/r2rev/chronos_cov_fill_audit.json
Usage: python -I r2rev_chronos_fill_audit.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import DATASETS, PROC, RES, load_series, load_aux, origins_and_split
import run_chronos as rc


def covariates_v1(name, ws):
    """The first version, verbatim."""
    aux = load_aux(name)
    if aux is not None:
        cols = [f"ws_t{k}" for k in range(2, 7)] if name == "kelmarsh" else [f"ws_c{k}" for k in range(6)]
        past = {c: np.where(np.isfinite(aux[c].to_numpy(float)), aux[c].to_numpy(float), ws) for c in cols}
        if name == "kelmarsh":
            th = np.deg2rad(aux["dir_t1"].to_numpy(float))
            past["dir_sin"], past["dir_cos"] = np.sin(th), np.cos(th)
        else:
            past["dir_sin"], past["dir_cos"] = aux["dir_sin"].to_numpy(float), aux["dir_cos"].to_numpy(float)
        past = {k: pd.Series(v).interpolate(limit_direction="both").to_numpy(np.float32) for k, v in past.items()}
        return past, None
    nwp = pd.read_csv(PROC / f"nwp_{name}.csv")
    d1 = pd.Series(nwp["aifs_ws_day1"].to_numpy(float)).interpolate(limit_direction="both").to_numpy(np.float32)
    d2 = pd.Series(nwp["aifs_ws_day2"].to_numpy(float)).interpolate(limit_direction="both").to_numpy(np.float32)
    return {"aifs": d1}, (d1, d2)


def window_any(flag, org, back):
    """flag: bool array over time; True for origins whose window [t-back+1, t] holds any flagged step."""
    c = np.concatenate([[0], np.cumsum(flag)])
    return (c[org + 1] - c[np.clip(org + 1 - back, 0, None)]) > 0


def future_any(flag, org, ahead):
    c = np.concatenate([[0], np.cumsum(flag)])
    return (c[org + ahead + 1] - c[org + 1]) > 0


out = {}
for ds in DATASETS:
    times, ws, obs = load_series(ds)
    tr, va, te, cut1, cut2 = origins_and_split(ds, times, ws, obs)
    p1, f1 = covariates_v1(ds, ws)
    p2, f2 = rc.covariates(ds, ws)
    nan_now = np.zeros(len(ws), bool)
    for k in p2:
        nan_now |= ~np.isfinite(p2[k])
    # origin inside a gap of any past covariate (first version had to look to the future to close it)
    in_gap = nan_now.copy()
    rec = {"n_test_origins": int(len(te)), "target_context_has_nan_pct": round(100 * float(window_any(~np.isfinite(ws), te, 512).mean()), 2),
           "past_covariate_nan_share_test_period_pct": {k: round(100 * float((~np.isfinite(v[cut2:])).mean()), 2) for k, v in p2.items()},
           "windows_with_a_value_imputed_in_v1_pct": round(100 * float(window_any(nan_now, te, 512).mean()), 2),
           "origin_inside_covariate_gap_pct": round(100 * float(in_gap[te].mean()), 2)}
    if f1 is not None:
        raw1 = pd.read_csv(PROC / f"nwp_{ds}.csv")
        raw_nan1, raw_nan2 = ~np.isfinite(raw1["aifs_ws_day1"].to_numpy(float)), ~np.isfinite(raw1["aifs_ws_day2"].to_numpy(float))
        # future value at valid time o + s comes from day-1 for s <= 72 and from day-2 beyond
        c1 = np.concatenate([[0], np.cumsum(raw_nan1)])
        c2 = np.concatenate([[0], np.cumsum(raw_nan2)])
        n1 = (c1[te + 72 + 1] - c1[te + 1]) > 0
        n2 = (c2[te + 144 + 1] - c2[te + 72 + 1]) > 0
        fut_nan = n1 | n2
        # remaining NaN after the causal fill, in the future window
        c1b = np.concatenate([[0], np.cumsum(~np.isfinite(f2[0]))])
        c2b = np.concatenate([[0], np.cumsum(~np.isfinite(f2[1]))])
        m1 = (c1b[te + 72 + 1] - c1b[te + 1]) > 0
        m2 = (c2b[te + 144 + 1] - c2b[te + 72 + 1]) > 0
        rec["future_aifs_window_had_archive_gap_pct"] = round(100 * float(fut_nan.mean()), 2)
        rec["future_aifs_window_nan_after_causal_fill_pct"] = round(100 * float((m1 | m2).mean()), 2)
        rec["aifs_nan_share_whole_record_pct"] = {"day1": round(100 * float(raw_nan1.mean()), 2), "day2": round(100 * float(raw_nan2.mean()), 2),
                                                  "first_valid_day1": str(pd.read_csv(PROC / f"nwp_{ds}.csv", parse_dates=["time"]).time[~raw_nan1].iloc[0])}
        rec["origins_where_v1_used_a_value_from_after_the_origin_pct"] = round(100 * float(
            (fut_nan | in_gap[te]).mean()), 2)
    else:
        rec["origins_where_v1_used_a_value_from_after_the_origin_pct"] = round(100 * float(in_gap[te].mean()), 2)
    out[ds] = rec
(RES / "r2rev").mkdir(exist_ok=True)
(RES / "r2rev" / "chronos_cov_fill_audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
