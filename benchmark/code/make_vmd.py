"""Pre-compute VMD inputs for the two VMD-LSTM variants.

leaky : one VMD of the whole series (train+val+test), as done in many published hybrids.
        Windows and future targets are then sliced from these global modes, so every
        input window has "seen" the future through the non-causal decomposition.
causal: VMD of each 24 h input window on its own (only data available at the origin).

Usage: python -I make_vmd.py [dataset ...]
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from common import DATASETS, PROC, LOOKBACK, load_series, origins_and_split, windows
from vmd_batch import vmd_batch, vmd_batch_torch

K, ALPHA = 5, 2000.0


def _chunk(w):
    m, _ = vmd_batch(w, K=K, alpha=ALPHA, tol=1e-7, max_iter=500)
    return m.astype(np.float32)


def run(name):
    t0 = time.time()
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    # leaky: global decomposition of the gap-interpolated full series
    full = pd.Series(ws).interpolate(limit_direction="both").to_numpy()
    gm, gom = vmd_batch(full, K=K, alpha=ALPHA, tol=1e-7, max_iter=500)
    if gm.shape[1] < len(full):                                    # odd length: last point dropped
        gm = np.concatenate([gm, gm[:, -1:]], axis=1)
    # causal: one decomposition per input window (GPU, same algorithm as vmd_batch)
    allorg = np.concatenate([tr, va, te])
    W = windows(ws, allorg)
    parts = [vmd_batch_torch(W[i:i + 2048], K=K, alpha=ALPHA, tol=1e-7, max_iter=500)[0].astype(np.float32)
             for i in range(0, len(W), 2048)]
    cm = np.concatenate(parts, axis=0)                             # (N, K, L)
    np.savez_compressed(PROC / f"vmd_{name}.npz", global_modes=gm.astype(np.float32), global_omega=gom,
                        causal_modes=cm, origins=allorg, n_tr=len(tr), n_va=len(va), n_te=len(te))
    print(name, "global omega", np.round(gom, 4), "causal", cm.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        run(ds)
