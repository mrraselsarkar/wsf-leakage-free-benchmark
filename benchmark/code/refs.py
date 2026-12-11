"""Reference forecasts shared by the baselines and the residual models.

Climatology: month-by-hour mean of all observed data before the test period (plus the
climatology-only records: SDWPF 2020, NDBC 2023).
Blend: reference of Nielsen et al. (1998) on anomalies from the climatology,
    v_hat(t+h) = c(t+h) + rho_h * (v(t) - c(t)),
with rho_h the lag-h autocorrelation of the anomalies estimated on the training and validation origins.
"""
import numpy as np
import pandas as pd
from common import HORIZONS, load_climsrc


def clim_table(name, times, ws, obs, cut2):
    s = pd.Series(ws[:cut2][obs[:cut2]], index=times[:cut2][obs[:cut2]])
    extra = load_climsrc(name)
    if extra is not None:
        s = pd.concat([s, extra[extra.index < times[cut2]]])
    tab = s.groupby([s.index.month, s.index.hour]).mean().unstack()
    tab = tab.reindex(index=range(1, 13), columns=range(24))
    tab = tab.T.ffill().bfill().T.ffill().bfill()
    return tab.to_numpy()


def clim_at(tab, times, idx):
    t = times[idx]
    return tab[np.asarray(t.month) - 1, np.asarray(t.hour)]


def climatology(tab, times, org):
    return np.stack([clim_at(tab, times, org + h) for h in HORIZONS], axis=1)


def blend_rho(tab, times, ws, fit_org):
    rho = []
    for h in HORIZONS:
        a0 = ws[fit_org] - clim_at(tab, times, fit_org)
        ah = ws[fit_org + h] - clim_at(tab, times, fit_org + h)
        ok = np.isfinite(a0) & np.isfinite(ah)
        rho.append(float(np.corrcoef(a0[ok], ah[ok])[0, 1]))
    return rho


def blend(tab, times, ws, org, rho):
    return np.stack([clim_at(tab, times, org + h) + r * (ws[org] - clim_at(tab, times, org))
                     for h, r in zip(HORIZONS, rho)], axis=1)


def reference_set(name, times, ws, obs, tr, va, cut2):
    """Climatology table and blend coefficients fitted before the test period."""
    tab = clim_table(name, times, ws, obs, cut2)
    rho = blend_rho(tab, times, ws, np.concatenate([tr, va]))
    return tab, rho
