"""Build the four 10-min wind speed series (two calendar years each) used in the benchmark.

Usage: python -I prepare_data.py <raw_dir> [dataset ...]

Output: data/processed/<name>.csv with columns time, ws, observed
  ws        wind speed in m/s on a regular 10-min grid; gaps <= 3 steps forward-filled
  observed  True where the value was measured (not filled)
        data/processed/<name>_aux.csv (Kelmarsh, SDWPF): auxiliary inputs on the same grid
Also updates data/processed/summary.json with descriptive statistics per year.
"""
import sys, gzip, zipfile, io, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import PROC, DATASETS, SPLITS, write_json

RAW = Path(sys.argv[1]).resolve()
WANT = sys.argv[2:] or DATASETS
PROC.mkdir(parents=True, exist_ok=True)
VMAX = 40.0
YEARS = {k: tuple(range(int(v[0][:4]), int(v[3][:4]))) for k, v in SPLITS.items()}


def grid_for(name):
    s, _, _, e = SPLITS[name]
    return pd.date_range(s, e, freq="10min", inclusive="left")


def climsrc_out(name, s, note):
    """Pre-test record used for the climatology alone (not for training or testing)."""
    s = s[(s >= 0) & (s <= VMAX)].dropna()
    s = s[~s.index.duplicated(keep="first")].sort_index()
    pd.DataFrame({"time": s.index, "ws": s.values}).to_csv(PROC / f"{name}_climsrc.csv", index=False,
                                                           float_format="%.4f")
    print(name, "climsrc", note, len(s), s.index.min(), s.index.max())
    return {"note": note, "n": int(len(s)), "start": str(s.index.min()), "end": str(s.index.max())}


def finish(name, s, note):
    """s: pandas Series of wind speed indexed by timestamp (any resolution, NaN allowed)."""
    s = s[(s >= 0) & (s <= VMAX)]
    s = s[~s.index.duplicated(keep="first")].sort_index()
    grid = grid_for(name)
    s = s.reindex(grid)
    observed = s.notna()
    ws = s.ffill(limit=3)
    # flat-line check: >= 6 h of identical measured values is treated as a sensor fault
    run = (s.diff().fillna(1) != 0).cumsum()
    runlen = s.groupby(run).transform("size")
    stuck = (runlen >= 36) & s.notna() & (s > 0)
    ws[stuck] = np.nan
    observed &= ~stuck
    out = pd.DataFrame({"time": grid, "ws": ws.values, "observed": observed.values})
    out.to_csv(PROC / f"{name}.csv", index=False, float_format="%.4f")
    info = {"n_steps": int(len(grid)), "start": str(grid[0]), "end": str(grid[-1]), "note": note,
            "stuck_steps_removed": int(stuck.sum())}
    for y in YEARS[name]:
        m = (grid.year == y)
        v = s[m & observed.values]
        info[str(y)] = {"availability_pct": round(100 * float(observed[m].mean()), 2),
                        "mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3),
                        "max": round(float(v.max()), 2), "p95": round(float(v.quantile(0.95)), 2),
                        "lag1_acf": round(float(v.autocorr(1)), 4), "lag144_acf": round(float(v.autocorr(144)), 4)}
    print(name, json.dumps(info))
    return info


def aux_out(name, df):
    grid = grid_for(name)
    df = df[~df.index.duplicated(keep="first")].sort_index().reindex(grid).ffill(limit=3)
    df.index.name = "time"
    df.reset_index().to_csv(PROC / f"{name}_aux.csv", index=False, float_format="%.4f")
    print(name, "aux", list(df.columns), "non-null share", df.notna().mean().round(3).to_dict())


def nrelm2():
    """NREL NWTC M2 met mast, 80 m cup anemometer, 1-min averages -> 10-min means (2024-2025, MST)."""
    files = sorted(f for y in YEARS["nrelm2"] for f in (RAW / "nrel_m2").glob(f"m2_{y}_*.csv"))
    frames = [pd.read_csv(f, usecols=["Year", "DOY", "MST", "Avg Wind Speed @ 80m [m/s]"]) for f in files]
    m2 = pd.concat(frames, ignore_index=True)
    hh, mm = m2["MST"] // 100, m2["MST"] % 100
    ts = pd.to_datetime(m2["Year"].astype(str), format="%Y") + pd.to_timedelta(m2["DOY"] - 1, unit="D") \
        + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="min")
    v = pd.Series(m2["Avg Wind Speed @ 80m [m/s]"].to_numpy(float), index=ts)
    v = v[(v >= 0) & (v <= VMAX)]
    # interval-ending 1-min stamps -> label each 10-min block by its start; need >= 8 valid minutes
    g = v.groupby((v.index - pd.Timedelta(minutes=1)).floor("10min"))
    m10 = g.mean()[g.count() >= 8]
    return finish("nrelm2", m10, "NREL NWTC M2 tower, Boulder CO, 80 m, 1-min to 10-min mean, 2024-2025 (MST)")


def ndbc44025():
    """NDBC buoy 44025 (offshore, south of Long Island NY), 10-min wind at ~4 m, 2024-2025 (UTC).
    The 2024 record starts on 16 April 2024."""
    def read(y):
        with gzip.open(RAW / "ndbc_44025" / f"44025h{y}.txt.gz", "rt") as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        nd = pd.read_csv(io.StringIO("".join(lines)), sep=r"\s+", header=None,
                         usecols=[0, 1, 2, 3, 4, 6], names=["YY", "MM", "DD", "hh", "mm", "WSPD"])
        ts = pd.to_datetime(dict(year=nd.YY, month=nd.MM, day=nd.DD, hour=nd.hh, minute=nd.mm))
        w = pd.Series(nd["WSPD"].to_numpy(float), index=ts.dt.floor("10min"))
        w[w >= 99] = np.nan
        return w
    info = finish("ndbc44025", pd.concat([read(y) for y in YEARS["ndbc44025"]]),
                  "NOAA NDBC buoy 44025, 10-min wind speed at ~4.1 m, 2024-2025 (UTC)")
    info["climsrc"] = climsrc_out("ndbc44025", read(2023), "NDBC 44025 2023 (10-min, climatology only)")
    return info


def sdwpf():
    """SDWPF 134-turbine farm (China Longyuan): farm-mean nacelle wind speed, 2021 (10-min).
    The 2020 part of the release is at a 15-min interval and is kept for the climatology alone.
    Aux: mean wind speed of six spatial clusters of turbines and the farm-mean wind direction."""
    from sklearn.cluster import KMeans
    sd = pd.read_parquet(RAW / "sdwpf" / "sdwpf_2001_2112_full.parquet",
                         columns=["TurbID", "Tmstamp", "Wspd", "Wdir", "Ndir"])
    sd = sd[(sd["Tmstamp"] >= "2020-01-01") & (sd["Tmstamp"] < "2022-01-01")]
    sd = sd[(sd["Wspd"] >= 0) & (sd["Wspd"] <= VMAX)]
    old = sd[sd["Tmstamp"] < "2021-01-01"]
    g0 = old.groupby("Tmstamp")["Wspd"]
    clim2020 = g0.mean()[g0.count() >= 67]
    sd = sd[sd["Tmstamp"] >= "2021-01-01"]
    g = sd.groupby("Tmstamp")["Wspd"]
    farm = g.mean()[g.count() >= 67]                 # at least half of the 134 turbines reporting
    info = finish("sdwpf", farm, "SDWPF farm-mean nacelle wind speed, >= 67 of 134 turbines, 2021")
    clim2020.index = pd.DatetimeIndex(clim2020.index)
    info["climsrc"] = climsrc_out("sdwpf", clim2020, "SDWPF farm mean 2020 (15-min, climatology only)")
    loc = pd.read_csv(RAW / "sdwpf" / "sdwpf_turb_location_elevation.csv")
    km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(loc[["x", "y"]].to_numpy())
    clus = dict(zip(loc["TurbID"], km.labels_))
    sd["c"] = sd["TurbID"].map(clus)
    cm = sd.pivot_table(index="Tmstamp", columns="c", values="Wspd", aggfunc="mean")
    cm.columns = [f"ws_c{int(c)}" for c in cm.columns]
    ang = np.deg2rad((sd["Ndir"] + sd["Wdir"]) % 360)
    sd["s"], sd["co"] = np.sin(ang), np.cos(ang)
    d = sd.groupby("Tmstamp")[["s", "co"]].mean()
    cm["dir_sin"], cm["dir_cos"] = d["s"], d["co"]
    aux_out("sdwpf", cm)
    info["clusters"] = {f"c{k}": int((km.labels_ == k).sum()) for k in range(6)}
    return info


def _kelmarsh_turbine(zf, k):
    member = [n for n in zf.namelist() if f"Turbine_Data_Kelmarsh_{k}_" in n][0]
    with zf.open(member) as fh:
        raw = fh.read().decode("utf-8", errors="replace").splitlines()
    hdr = next(i for i, ln in enumerate(raw) if ln.startswith("# Date and time"))
    df = pd.read_csv(io.StringIO("\n".join(raw[hdr:])), low_memory=False)
    dcol = next(c for c in df.columns if c.startswith("Wind direction (") and "Standard" not in c)
    out = pd.DataFrame({"ws": pd.to_numeric(df["Wind speed (m/s)"], errors="coerce").to_numpy(),
                        "power": pd.to_numeric(df["Power (kW)"], errors="coerce").to_numpy(),
                        "dir": pd.to_numeric(df[dcol], errors="coerce").to_numpy()},
                       index=pd.to_datetime(df["# Date and time"]))
    return out


def kelmarsh():
    """Kelmarsh (UK, 6 x Senvion MM92), turbine 1 nacelle anemometer, 10-min, 2019-2020.
    Aux: power and wind direction of turbine 1, wind speed of turbines 2-6."""
    files = {2019: "Kelmarsh_SCADA_2019_3085.zip", 2020: "Kelmarsh_SCADA_2020_3086.zip"}
    tur = {k: [] for k in range(1, 7)}
    for y in YEARS["kelmarsh"]:
        zf = zipfile.ZipFile(RAW / "kelmarsh" / files[y])
        for k in range(1, 7):
            tur[k].append(_kelmarsh_turbine(zf, k))
    tur = {k: pd.concat(v) for k, v in tur.items()}
    tur = {k: v[~v.index.duplicated(keep="first")].sort_index() for k, v in tur.items()}
    info = finish("kelmarsh", tur[1]["ws"],
                  "Kelmarsh wind farm turbine 1 (Senvion MM92), nacelle wind speed, 10-min, 2019-2020 (UTC)")
    aux = pd.DataFrame({"power_t1": tur[1]["power"], "dir_t1": tur[1]["dir"]})
    for k in range(2, 7):
        s = tur[k]["ws"]
        aux[f"ws_t{k}"] = s.where((s >= 0) & (s <= VMAX))
    aux_out("kelmarsh", aux)
    return info


if __name__ == "__main__":
    path = PROC / "summary.json"
    summary = json.load(open(path)) if path.exists() else {}
    for name in WANT:
        summary[name] = globals()[name]()
    write_json(path, summary)
