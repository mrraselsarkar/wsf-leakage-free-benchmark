"""Archived day-ahead NWP forecasts (ECMWF IFS and the ML model AIFS) for the buoy and the mast.

Source: Open-Meteo Previous Runs API (data CC BY 4.0). "_previous_day1" is the value predicted
24 h before the valid time and "_previous_day2" 48 h before. The 6-h benchmark horizon uses
day-1 values; the 24-h horizon uses day-2 values, because a run issued 24 h before the valid
time is disseminated after the forecast origin.

AIFS: the experimental 'ecmwf_aifs025' archive (to 17 Feb 2025) is joined with the operational
'ecmwf_aifs025_single' archive (from 18 Feb 2025). Both IFS and AIFS use 10-m wind speed and
direction, which both archives provide for the whole period.

Usage: python -I fetch_nwp.py   -> data/raw/nwp/*.json, data/processed/nwp_<dataset>.csv
No personal information is sent; a generic User-Agent is used.
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import requests
from common import PROC, BENCH, SPLITS

RAW = BENCH / "data" / "raw" / "nwp"
RAW.mkdir(parents=True, exist_ok=True)
SITES = {  # lat, lon, offset of the series clock from UTC in hours
    "ndbc44025": (40.251, -73.164, 0),
    "nrelm2": (39.9107, -105.2348, -7),     # M2 data are in MST
}
VARS = ["wind_speed_10m_previous_day1", "wind_speed_10m_previous_day2",
        "wind_direction_10m_previous_day1", "wind_direction_10m_previous_day2"]
MODELS = ["ecmwf_ifs025", "ecmwf_aifs025", "ecmwf_aifs025_single"]
AIFS_SWITCH = pd.Timestamp("2025-02-18")
UA = {"User-Agent": "generic-research-client/1.0"}


def fetch(site, model):
    lat, lon, _ = SITES[site]
    f = RAW / f"{site}_{model}.json"
    if f.exists():
        return json.load(open(f))
    url = ("https://previous-runs-api.open-meteo.com/v1/forecast?"
           f"latitude={lat}&longitude={lon}&hourly={','.join(VARS)}&models={model}"
           "&start_date=2024-01-01&end_date=2025-12-31&wind_speed_unit=ms&timezone=GMT")
    for k in range(5):
        try:
            r = requests.get(url, headers=UA, timeout=300)
            r.raise_for_status()
            js = r.json()
            js["_request_url"] = url
            json.dump(js, open(f, "w"))
            return js
        except Exception as e:                                      # noqa: BLE001
            print("retry", site, model, e)
            time.sleep(20)
    raise RuntimeError(f"failed {site} {model}")


def frame(js):
    h = js["hourly"]
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(h[k]), errors="coerce") for k in VARS})
    df.index = pd.to_datetime(h["time"])
    return df


def to_grid(df, grid_utc):
    """Hourly -> 10-min by linear interpolation in time (speed) and of the u, v components (direction)."""
    out = {}
    for d in ("day1", "day2"):
        sp = df[f"wind_speed_10m_previous_{d}"]
        th = np.deg2rad(df[f"wind_direction_10m_previous_{d}"])
        comp = pd.DataFrame({"sp": sp, "s": np.sin(th), "c": np.cos(th)})
        comp = comp.reindex(comp.index.union(grid_utc)).interpolate(method="time", limit=6).reindex(grid_utc)
        out[f"ws_{d}"] = comp["sp"].to_numpy()
        nrm = np.hypot(comp["s"], comp["c"]).replace(0, np.nan)
        out[f"dsin_{d}"] = (comp["s"] / nrm).to_numpy()
        out[f"dcos_{d}"] = (comp["c"] / nrm).to_numpy()
    return out


if __name__ == "__main__":
    for site, (lat, lon, off) in SITES.items():
        s, _, _, e = SPLITS[site]
        grid_local = pd.date_range(s, e, freq="10min", inclusive="left")
        grid_utc = grid_local - pd.Timedelta(hours=off)
        fr = {m: frame(fetch(site, m)) for m in MODELS}
        aifs = pd.concat([fr["ecmwf_aifs025"][fr["ecmwf_aifs025"].index < AIFS_SWITCH],
                          fr["ecmwf_aifs025_single"][fr["ecmwf_aifs025_single"].index >= AIFS_SWITCH]])
        cols = {}
        for name, df in (("ifs", fr["ecmwf_ifs025"]), ("aifs", aifs)):
            for k, v in to_grid(df, grid_utc).items():
                cols[f"{name}_{k}"] = v
        out = pd.DataFrame(cols, index=grid_local)
        out.index.name = "time"
        out.reset_index().to_csv(PROC / f"nwp_{site}.csv", index=False, float_format="%.4f")
        cov = out.notna().groupby(out.index.year).mean().round(3)
        print(site, "coverage by year\n", cov[["ifs_ws_day1", "ifs_ws_day2", "aifs_ws_day1", "aifs_ws_day2"]])
