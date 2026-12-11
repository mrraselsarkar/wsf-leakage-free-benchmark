"""Round 2, item AG: diff of the regenerated results against the archived ones (benchmark/results/archive_r2/).
Compute: CPU only. Floats are compared with a tolerance of 1e-9 (the same pipeline reproduces itself to about 1e-15);
booleans, strings and integers exactly.
Outputs (benchmark/results/r2rev/): metrics_diff_rows.csv (one row per changed metrics.csv row and column with old and new
value), metrics_diff_summary.json (changed models, rows outside Chronos-2+cov), key_numbers_diff.json (changed fields of
key_numbers.json), other_csv_diff.json (changed rows in the other regenerated CSV files).
Usage: python -I r2rev_metrics_diff.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import RES

A, OUT = RES / "archive_r2", RES / "r2rev"
KEY = ["dataset", "model", "horizon"]


def diff_frames(old, new, key):
    old, new = old.set_index(key), new.set_index(key)
    rows = []
    for idx in sorted(set(old.index) | set(new.index)):
        if idx not in old.index or idx not in new.index:
            rows.append(dict(zip(key, idx if isinstance(idx, tuple) else (idx,)), column="(row)", old="missing" if idx not in old.index else "present",
                             new="missing" if idx not in new.index else "present"))
            continue
        for c in new.columns:
            a, b = old.loc[idx, c], new.loc[idx, c]
            if pd.isna(a) and pd.isna(b):
                continue
            same = False
            try:
                same = bool(np.isclose(float(a), float(b), rtol=0, atol=1e-9)) if not isinstance(a, (bool, np.bool_)) else bool(a == b)
            except (TypeError, ValueError):
                same = a == b
            if not same:
                rows.append(dict(zip(key, idx if isinstance(idx, tuple) else (idx,)), column=c, old=a, new=b))
    return pd.DataFrame(rows)


old, new = pd.read_csv(A / "metrics.csv"), pd.read_csv(RES / "metrics.csv")
d = diff_frames(old, new, KEY)
d.to_csv(OUT / "metrics_diff_rows.csv", index=False)
other = d[d.model != "Chronos-2+cov"] if len(d) else d
summ = {"n_changed_cells_total": int(len(d)),
        "changed_models": sorted(d.model.unique().tolist()) if len(d) else [],
        "rows_outside_chronos_cov": other.to_dict("records") if len(other) else [],
        "n_rows_outside_chronos_cov": int(len(other)),
        "columns_changed_for_chronos_cov": sorted(d[d.model == "Chronos-2+cov"].column.unique().tolist()) if len(d) else []}
(OUT / "metrics_diff_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")

ko, kn = json.loads((A / "key_numbers.json").read_text()), json.loads((RES / "key_numbers.json").read_text())


def walk(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += walk(a.get(k), b.get(k), f"{path}/{k}")
    elif a != b:
        out.append({"path": path, "old": a, "new": b})
    return out


kd = walk(ko, kn)
(OUT / "key_numbers_diff.json").write_text(json.dumps(kd, indent=1), encoding="utf-8")
od = {}
for f, key in (("seasons", ["dataset", "model", "horizon", "season"]), ("regimes", ["dataset", "model", "horizon", "regime"]),
               ("application", ["dataset", "model", "horizon"]), ("chronos_median", ["dataset", "model", "horizon"]),
               ("nwp_versions", ["dataset", "model", "horizon", "period"]), ("prob_metrics", ["dataset", "model", "horizon"]),
               ("metrics_by_seed", ["dataset", "model", "seed", "horizon"])):
    x = diff_frames(pd.read_csv(A / f"{f}.csv"), pd.read_csv(RES / f"{f}.csv"), key)
    od[f] = {"n_changed_cells": int(len(x)), "models": sorted(x.model.unique().tolist()) if len(x) else []}
(OUT / "other_csv_diff.json").write_text(json.dumps(od, indent=1), encoding="utf-8")
print(json.dumps(summ, indent=1, default=str)[:3000])
print("key_numbers fields changed:", len(kd))
print(json.dumps(od, indent=1))
