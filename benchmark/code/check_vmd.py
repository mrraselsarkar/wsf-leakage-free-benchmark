"""Check vmd_batch against vmdpy on synthetic and windowed signals."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from vmdpy import VMD
from vmd_batch import vmd_batch

rng = np.random.default_rng(0)
T = 144
t = np.arange(T)
sigs = []
for _ in range(8):
    s = 7 + 2 * np.sin(2 * np.pi * t / 144) + 0.8 * np.sin(2 * np.pi * t / 20 + rng.uniform(0, 6)) + 0.4 * rng.standard_normal(T)
    sigs.append(s)
sigs = np.array(sigs)
K, alpha, tol = 5, 2000.0, 1e-7
mb, ob = vmd_batch(sigs, K=K, alpha=alpha, tol=tol)
errs = []
for i, s in enumerate(sigs):
    u, _, om = VMD(s, alpha, 0.0, K, 0, 1, tol)
    order = np.argsort(om[-1])
    u = u[order]
    errs.append(np.max(np.abs(u - mb[i])))
print("max |batched - vmdpy| per signal:", np.round(errs, 6))
print("reconstruction error (batched):", float(np.max(np.abs(mb.sum(1) - sigs))))
from vmd_batch import vmd_batch_torch
mt, _ = vmd_batch_torch(sigs, K=K, alpha=alpha, tol=tol)
print("max |torch - numpy batched|:", float(np.max(np.abs(mt - mb))))
