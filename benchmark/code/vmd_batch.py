"""Memory-light, batched Variational Mode Decomposition (Dragomiretskiy & Zosso, 2014).

Follows the reference algorithm (mirror extension, analytic spectrum, ADMM updates
with Gauss-Seidel sweeps over modes, centre-frequency updates) as in vmdpy, but
keeps only the current iterate and processes a batch of signals at once.
"""
import numpy as np


def vmd_batch(f, K=5, alpha=2000.0, tau=0.0, tol=1e-7, max_iter=500):
    """f: array (B, T) or (T,). Returns modes (B, K, T) ordered by centre frequency, and omega (B, K)."""
    f = np.asarray(f, dtype=float)
    single = f.ndim == 1
    if single:
        f = f[None, :]
    B, T0 = f.shape
    if T0 % 2:
        f = f[:, :-1]
        T0 -= 1
    half = T0 // 2
    fm = np.concatenate([f[:, :half][:, ::-1], f, f[:, half:][:, ::-1]], axis=1)  # (B, 2*T0)
    T = fm.shape[1]
    t = np.arange(1, T + 1) / T
    freqs = t - 0.5 - 1.0 / T
    f_hat = np.fft.fftshift(np.fft.fft(fm, axis=1), axes=1)
    f_hat_plus = f_hat.copy()
    f_hat_plus[:, : T // 2] = 0

    omega = np.tile((0.5 / K) * np.arange(K), (B, 1))            # init=1 (uniform)
    u = np.zeros((B, K, T), dtype=complex)
    lam = np.zeros((B, T), dtype=complex)
    total = u.sum(axis=1)
    pos = slice(T // 2, T)
    active = np.ones(B, dtype=bool)
    for _ in range(max_iter):
        u_old = u.copy()
        for k in range(K):
            others = total - u[:, k, :]
            num = f_hat_plus - others - lam / 2
            den = 1.0 + alpha * (freqs[None, :] - omega[:, k:k + 1]) ** 2
            new = num / den
            total = others + new
            u[:, k, :] = new
            p = np.abs(new[:, pos]) ** 2
            omega[:, k] = (p @ freqs[pos]) / np.maximum(p.sum(axis=1), 1e-30)
        lam = lam + tau * (total - f_hat_plus)
        diff = np.sum(np.abs(u - u_old) ** 2, axis=(1, 2)) / T
        active = diff > tol
        if not active.any():
            break

    # rebuild the full (Hermitian) spectrum and go back to time domain
    u_hat = np.zeros((B, K, T), dtype=complex)
    u_hat[:, :, T // 2:] = u[:, :, T // 2:]
    idx = np.arange(1, T // 2 + 1)[::-1]
    u_hat[:, :, idx] = np.conj(u[:, :, T // 2:])
    u_hat[:, :, 0] = np.conj(u_hat[:, :, -1])
    modes = np.real(np.fft.ifft(np.fft.ifftshift(u_hat, axes=2), axis=2))
    modes = modes[:, :, T // 4: 3 * T // 4]
    order = np.argsort(omega, axis=1)
    modes = np.take_along_axis(modes, order[:, :, None], axis=1)
    omega = np.take_along_axis(omega, order, axis=1)
    if single:
        return modes[0], omega[0]
    return modes, omega


def vmd_batch_torch(f, K=5, alpha=2000.0, tol=1e-7, max_iter=500, device="cuda"):
    """Same algorithm as vmd_batch (tau = 0) on the GPU. f: array (B, T) with even T."""
    import torch
    f = torch.as_tensor(np.asarray(f, dtype=np.float64), device=device)
    B, T0 = f.shape
    assert T0 % 2 == 0
    half = T0 // 2
    fm = torch.cat([f[:, :half].flip(1), f, f[:, half:].flip(1)], dim=1)
    T = fm.shape[1]
    t = torch.arange(1, T + 1, device=device, dtype=torch.float64) / T
    freqs = t - 0.5 - 1.0 / T
    f_hat_plus = torch.fft.fftshift(torch.fft.fft(fm, dim=1), dim=1)
    f_hat_plus[:, : T // 2] = 0
    omega = ((0.5 / K) * torch.arange(K, device=device, dtype=torch.float64)).repeat(B, 1)
    u = torch.zeros((B, K, T), dtype=torch.complex128, device=device)
    total = torch.zeros((B, T), dtype=torch.complex128, device=device)
    fpos = freqs[T // 2:]
    for _ in range(max_iter):
        u_old = u.clone()
        for k in range(K):
            others = total - u[:, k, :]
            new = (f_hat_plus - others) / (1.0 + alpha * (freqs[None, :] - omega[:, k:k + 1]) ** 2)
            total = others + new
            u[:, k, :] = new
            p = new[:, T // 2:].abs() ** 2
            omega[:, k] = (p @ fpos) / p.sum(dim=1).clamp_min(1e-30)
        diff = ((u - u_old).abs() ** 2).sum(dim=(1, 2)) / T
        if not bool((diff > tol).any()):
            break
    u_hat = torch.zeros((B, K, T), dtype=torch.complex128, device=device)
    u_hat[:, :, T // 2:] = u[:, :, T // 2:]
    idx = torch.arange(1, T // 2 + 1, device=device).flip(0)
    u_hat[:, :, idx] = torch.conj(u[:, :, T // 2:])
    u_hat[:, :, 0] = torch.conj(u_hat[:, :, -1])
    modes = torch.fft.ifft(torch.fft.ifftshift(u_hat, dim=2), dim=2).real[:, :, T // 4: 3 * T // 4]
    order = torch.argsort(omega, dim=1)
    modes = torch.take_along_dim(modes, order[:, :, None], dim=1)
    omega = torch.take_along_dim(omega, order, dim=1)
    return modes.cpu().numpy(), omega.cpu().numpy()
