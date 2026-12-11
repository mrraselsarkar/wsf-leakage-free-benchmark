"""Deep learning models: LSTM, CNN-LSTM, DLinear, PatchTST (two normalisations), VMD-LSTM variants,
blend-residual models and a spatial LSTM.

Usage: python -I run_deep.py <dataset> [model ...]
Compute: training and inference on CUDA only; the script stops with an error when CUDA is missing (no CPU fallback; changed in
round 2, nothing was rerun).
All models: 24 h look-back and one network for the four horizons (10 min, 1 h, 6 h, 24 h).
Loss: MSE on standardised targets with one weight per output equal to the inverse of the
persistence MSE of that output on the training data (normalised to mean 1), so every horizon
counts alike. Adam (lr 1e-3; 1e-4 for PatchTST), batch 512, up to 100 epochs, early stopping
(patience 8) on the same weighted loss on validation data, 5 seeds. For every output the weights of
the epoch with the lowest validation MSE of that output are kept (per-horizon checkpoints).

Residual models (LSTM-res, DLinear-res) predict the residual of the blend reference (refs.py) from the
anomaly window (wind speed minus climatology); the forecast is the blend plus the predicted residual.
LSTM-spatial reads neighbouring turbines (Kelmarsh) or turbine clusters (SDWPF) and the wind direction
as extra input channels.

VMD-LSTM variants (VMD with K = 5 modes, alpha = 2000):
  VMD-LSTM-leaky         modes of the whole series as inputs; predicts each mode, forecasts = sum
  VMD-LSTM-leaky-direct  modes of the whole series as inputs; predicts the wind speed directly
  VMD-LSTM-causal        modes of each 24-h input window as inputs; predicts the wind speed
  VMD-LSTM-causal-raw    as causal, plus the raw input window as a sixth channel
The two leaky designs differ in the target alone; leaky-direct and causal differ in the scope of
the decomposition alone.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import (HORIZONS, LOOKBACK, SEEDS, PROC, RES, load_series, load_aux, origins_and_split,
                    targets, windows, save_pred, write_json)
from refs import reference_set, blend, clim_at

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available: deep models must run on the GPU (no CPU fallback).")
DEV = "cuda"
NH = len(HORIZONS)
ALL = ["LSTM", "CNN-LSTM", "DLinear", "PatchTST-mean", "PatchTST-last", "VMD-LSTM-leaky",
       "VMD-LSTM-leaky-direct", "VMD-LSTM-causal", "VMD-LSTM-causal-raw", "LSTM-res", "DLinear-res",
       "LSTM-spatial"]
EPOCHS = 100


class LSTMNet(nn.Module):
    def __init__(self, nin, nout, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(nin, hid, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hid, nout)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(self.drop(o[:, -1]))


class CNNLSTM(nn.Module):
    def __init__(self, nin, nout, hid=64, ch=32):
        super().__init__()
        self.conv = nn.Conv1d(nin, ch, 3, padding=1)
        self.lstm = nn.LSTM(ch, hid, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hid, nout)

    def forward(self, x):
        h = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        o, _ = self.lstm(h)
        return self.head(self.drop(o[:, -1]))


class DLinear(nn.Module):
    def __init__(self, L, nout, k=25):
        super().__init__()
        self.k = k
        self.lin_s = nn.Linear(L, nout)
        self.lin_t = nn.Linear(L, nout)

    def forward(self, x):
        x = x[..., 0]
        p = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, p), x, x[:, -1:].repeat(1, p)], dim=1)
        trend = F.avg_pool1d(xp.unsqueeze(1), self.k, stride=1).squeeze(1)
        return self.lin_s(x - trend) + self.lin_t(trend)


class PatchTST(nn.Module):
    def __init__(self, L, nout, patch=16, stride=8, d=64, heads=4, layers=3, ff=128, drop=0.1, anchor="mean"):
        super().__init__()
        self.patch, self.stride, self.anchor = patch, stride, anchor
        n_p = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.randn(1, n_p, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(n_p * d, nout))

    def forward(self, x):
        x = x[..., 0]
        # RevIN-style instance normalisation; "last" anchors on the last observed value instead of the mean
        mu = x[:, -1:] if self.anchor == "last" else x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True) + 1e-5
        p = ((x - mu) / sd).unfold(1, self.patch, self.stride)
        h = self.enc(self.embed(p) + self.pos)
        return self.head(h) * sd + mu


def build(model, nin, nout):
    if model.startswith("LSTM") or model.startswith("VMD-LSTM"):
        return LSTMNet(nin, nout)
    if model == "CNN-LSTM":
        return CNNLSTM(nin, nout)
    if model.startswith("DLinear"):
        return DLinear(LOOKBACK, nout)
    if model == "PatchTST-mean":
        return PatchTST(LOOKBACK, nout, anchor="mean")
    if model == "PatchTST-last":
        return PatchTST(LOOKBACK, nout, anchor="last")
    raise ValueError(model)


LR = {"PatchTST-mean": 1e-4, "PatchTST-last": 1e-4}   # Transformer: lower rate as in its original setting


def weights_from(Y, last):
    """Inverse persistence MSE per output column on the training data, normalised to mean 1."""
    w = 1.0 / np.mean((Y - last[:, None]) ** 2, axis=0)
    return (w / w.mean()).astype(np.float32)


def train_eval(model, Xtr, Ytr, Xva, Yva, Xte, seed, w, epochs=EPOCHS, patience=8, bs=512):
    lr = LR.get(model, 1e-3)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(model, Xtr.shape[2], Ytr.shape[1]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xtr, Ytr, Xva, Yva, Xte = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in (Xtr, Ytr, Xva, Yva, Xte))
    wt = torch.as_tensor(w, device=DEV)[None, :]
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait, ep_used, best_cols = np.inf, None, 0, 0, None
    ncol = Ytr.shape[1]
    col_best = np.full(ncol, np.inf)
    col_state = [None] * ncol                                      # per-output checkpoints
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g).to(DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = (wt * (net(Xtr[b]) - Ytr[b]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            se = torch.zeros(Yva.shape[1], device=DEV)
            for i in range(0, len(Xva), 4096):
                se += ((net(Xva[i:i + 4096]) - Yva[i:i + 4096]) ** 2).sum(0)
            cols = (se / len(Yva)).cpu().numpy()
            vl = float((cols * w).mean())
        ep_used = ep + 1
        improved = cols < col_best - 1e-9
        if improved.any():
            snap = {k: v.detach().clone() for k, v in net.state_dict().items()}
            for c in np.where(improved)[0]:
                col_best[c], col_state[c] = cols[c], snap
        if vl < best - 1e-6:
            best, wait, best_cols = vl, 0, cols
        else:
            wait += 1
            if wait >= patience:
                break
    net.eval()
    out = np.zeros((len(Xte), ncol), np.float32)
    cache = {}
    with torch.no_grad():
        for c in range(ncol):
            key = id(col_state[c])
            if key not in cache:
                net.load_state_dict(col_state[c])
                cache[key] = torch.cat([net(Xte[i:i + 4096]) for i in range(0, len(Xte), 4096)]).cpu().numpy()
            out[:, c] = cache[key][:, c]
    nparams = sum(p.numel() for p in net.parameters())
    return out, best, col_best, ep_used, nparams


def run(name, models):
    times, ws, obs = load_series(name)
    tr, va, te, cut1, cut2 = origins_and_split(name, times, ws, obs)
    mu, sd = np.nanmean(ws[:cut1]), np.nanstd(ws[:cut1])
    z = (ws - mu) / sd
    plain = {s: windows(z, o)[:, :, None] for s, o in (("tr", tr), ("va", va), ("te", te))}
    Y = {s: (targets(ws, o) - mu) / sd for s, o in (("tr", tr), ("va", va), ("te", te))}
    w_plain = weights_from(Y["tr"], plain["tr"][:, -1, 0])
    vmd = None
    logf = RES / "logs" / f"deep_{name}.json"
    import json
    log = json.load(open(logf)) if logf.exists() else {}
    cache_in = {}
    for model in models:
        if model == "LSTM-spatial" and load_aux(name) is None:
            continue
        if model.startswith("VMD") and vmd is None:
            vmd = np.load(PROC / f"vmd_{name}.npz")
            assert np.array_equal(vmd["origins"], np.concatenate([tr, va, te]))
        for seed in SEEDS:
            t0 = time.time()
            w = w_plain
            if model.startswith("VMD-LSTM-leaky"):
                gm = vmd["global_modes"]                              # (K, n)
                K = gm.shape[0]
                mm = gm[:, :cut1].mean(1, keepdims=True)
                ms = gm[:, :cut1].std(1, keepdims=True) + 1e-6
                gz = (gm - mm) / ms
                X = {s: np.stack([windows(gz[k], o) for k in range(K)], axis=2) for s, o in (("tr", tr), ("va", va), ("te", te))}
                if model == "VMD-LSTM-leaky":
                    Yl = {s: np.concatenate([targets(gz[k], o) for k in range(K)], axis=1) for s, o in (("tr", tr), ("va", va), ("te", te))}
                    last = np.repeat(np.stack([gz[k][tr] for k in range(K)], 1), NH, axis=1)   # (n, K*NH) mode at origin
                    w = (1.0 / np.mean((Yl["tr"] - last) ** 2, axis=0))
                    w = (w / w.mean()).astype(np.float32)
                    out, vl, vcols, ep, npar = train_eval(model, X["tr"], Yl["tr"], X["va"], Yl["va"], X["te"], seed, w)
                    out = out.reshape(len(te), K, NH) * ms[None, :, :] + mm[None, :, :]
                    pred = out.sum(axis=1)
                else:
                    out, vl, vcols, ep, npar = train_eval(model, X["tr"], Y["tr"], X["va"], Y["va"], X["te"], seed, w)
                    pred = out * sd + mu
            elif model in ("LSTM-res", "DLinear-res"):
                if "res" not in cache_in:
                    tab, rho = reference_set(name, times, ws, obs, tr, va, cut2)
                    clim_all = clim_at(tab, times, np.arange(len(ws)))
                    an = (ws - clim_all) / sd                         # standardised anomaly from climatology
                    Xa = {s: windows(an, o)[:, :, None] for s, o in (("tr", tr), ("va", va), ("te", te))}
                    Bl = {s: blend(tab, times, ws, o, rho) for s, o in (("tr", tr), ("va", va), ("te", te))}
                    Yr = {s: (targets(ws, o) - Bl[s]) / sd for s, o in (("tr", tr), ("va", va), ("te", te))}
                    wr = 1.0 / np.mean(Yr["tr"] ** 2, axis=0)
                    cache_in["res"] = (Xa, Bl, Yr, (wr / wr.mean()).astype(np.float32))
                Xa, Bl, Yr, wr = cache_in["res"]
                X = Xa if model == "DLinear-res" else {s: np.concatenate([plain[s], Xa[s]], axis=2) for s in Xa}
                out, vl, vcols, ep, npar = train_eval(model, X["tr"], Yr["tr"], X["va"], Yr["va"], X["te"], seed, wr)
                pred = Bl["te"] + out * sd
            elif model == "LSTM-spatial":
                if "sp" not in cache_in:
                    aux = load_aux(name)
                    cols = [f"ws_t{k}" for k in range(2, 7)] if name == "kelmarsh" else [f"ws_c{k}" for k in range(6)]
                    ch = [np.where(np.isfinite(aux[c].to_numpy(float)), (aux[c].to_numpy(float) - mu) / sd, z) for c in cols]
                    if name == "kelmarsh":
                        th = np.deg2rad(aux["dir_t1"].to_numpy(float))
                        dsin, dcos = np.sin(th), np.cos(th)
                    else:
                        dsin, dcos = aux["dir_sin"].to_numpy(float), aux["dir_cos"].to_numpy(float)
                    ch += [np.nan_to_num(dsin), np.nan_to_num(dcos)]
                    cache_in["sp"] = {s: np.concatenate([plain[s]] + [windows(c, o)[:, :, None] for c in ch], axis=2)
                                      for s, o in (("tr", tr), ("va", va), ("te", te))}
                X = cache_in["sp"]
                out, vl, vcols, ep, npar = train_eval(model, X["tr"], Y["tr"], X["va"], Y["va"], X["te"], seed, w)
                pred = out * sd + mu
            elif model.startswith("VMD-LSTM-causal"):
                cm = vmd["causal_modes"]                              # (N, K, L) in m/s
                ntr, nva = int(vmd["n_tr"]), int(vmd["n_va"])
                cmt = np.transpose(cm, (0, 2, 1))                     # (N, L, K)
                m_ = cmt[:ntr].mean(axis=(0, 1), keepdims=True)
                s_ = cmt[:ntr].std(axis=(0, 1), keepdims=True) + 1e-6
                cz = (cmt - m_) / s_
                X = {"tr": cz[:ntr], "va": cz[ntr:ntr + nva], "te": cz[ntr + nva:]}
                if model == "VMD-LSTM-causal-raw":
                    X = {s: np.concatenate([X[s], plain[s]], axis=2) for s in X}
                out, vl, vcols, ep, npar = train_eval(model, X["tr"], Y["tr"], X["va"], Y["va"], X["te"], seed, w)
                pred = out * sd + mu
            else:
                out, vl, vcols, ep, npar = train_eval(model, plain["tr"], Y["tr"], plain["va"], Y["va"], plain["te"], seed, w)
                pred = out * sd + mu
            save_pred(name, model, te, pred, seed=seed)
            rec = {"val_wmse": round(vl, 5), "epochs": ep, "params": int(npar), "sec": round(time.time() - t0, 1),
                   "max_epochs": EPOCHS}
            if vcols is not None and len(vcols) == NH:
                rec["val_mse_h"] = [round(float(c), 5) for c in vcols]
            log[f"{model}__seed{seed}"] = rec
            print(name, model, seed, rec, flush=True)
            write_json(logf, log)


if __name__ == "__main__":
    name = sys.argv[1]
    models = sys.argv[2:] or ALL
    run(name, models)
