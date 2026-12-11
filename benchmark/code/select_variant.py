"""Choose the PatchTST instance normalisation separately for each horizon by validation loss alone.

For every horizon, the variant ("mean" or "last" anchoring) with the lower validation MSE averaged
over seeds and datasets is chosen, and the per-seed predictions of the chosen variants are combined
into results/preds/<ds>/PatchTST__seed<s>.npz.

Usage: python -I select_variant.py   -> results/selection.json
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import RES, PRED, DATASETS, SEEDS, H_LABEL, write_json

VARIANTS = ["PatchTST-mean", "PatchTST-last"]
per = {v: [] for v in VARIANTS}                      # list of (dataset, seed, val_mse_h)
for ds in DATASETS:
    f = RES / "logs" / f"deep_{ds}.json"
    if not f.exists():
        continue
    log = json.load(open(f))
    for v in VARIANTS:
        for s in SEEDS:
            r = log.get(f"{v}__seed{s}")
            if r and "val_mse_h" in r:
                per[v].append((ds, s, r["val_mse_h"]))
dsets = sorted({d for v in VARIANTS for d, _, _ in per[v]})
score = {}
for v in VARIANTS:
    # mean over seeds within a dataset, then over datasets, for each horizon
    by_ds = [np.mean([m for d, _, m in per[v] if d == ds], axis=0) for ds in dsets]
    score[v] = np.mean(by_ds, axis=0)
choice = [VARIANTS[int(np.argmin([score[v][j] for v in VARIANTS]))] for j in range(len(H_LABEL))]
for ds in dsets:
    for s in SEEDS:
        parts = {v: np.load(PRED / ds / f"{v}__seed{s}.npz") for v in VARIANTS}
        org = parts[VARIANTS[0]]["origins"]
        y = np.stack([parts[choice[j]]["y_pred"][:, j] for j in range(len(H_LABEL))], axis=1)
        np.savez_compressed(PRED / ds / f"PatchTST__seed{s}.npz", origins=org, y_pred=y)
out = {"rule": "per horizon, lower validation MSE (standardised) averaged over seeds and datasets",
       "datasets": dsets, "choice": dict(zip(H_LABEL, choice)),
       "val_mse": {v: [round(float(x), 5) for x in score[v]] for v in VARIANTS}}
write_json(RES / "selection.json", out)
print(json.dumps(out, indent=2))
