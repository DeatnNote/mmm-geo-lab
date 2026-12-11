"""Media transforms shared by the simulator and the model (numpy versions).

Adstock: normalized geometric carryover over L lags. Weights sum to 1, so a constant
spend level x produces a steady-state adstock of exactly x.
Saturation: logistic saturation on spend scaled by the channel's maximum,
f(x) = (1 - exp(-lam * x)) / (1 + exp(-lam * x)), which rises from 0 toward 1.
"""
from __future__ import annotations

import numpy as np

L_MAX = 8  # adstock lags


def adstock_weights(alpha, l_max: int = L_MAX) -> np.ndarray:
    """Normalized geometric weights. alpha may be a scalar or an array of shape (C,)."""
    alpha = np.atleast_1d(np.asarray(alpha, dtype=float))
    lags = np.arange(l_max)[:, None]
    w = alpha[None, :] ** lags
    return w / w.sum(axis=0, keepdims=True)  # shape (L, C)


def lag_matrix(x: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """x shape (T, C) -> lagged values shape (T, L, C), zero-padded before t=0."""
    T, C = x.shape
    out = np.zeros((T, l_max, C))
    for lag in range(l_max):
        out[lag:, lag, :] = x[: T - lag, :]
    return out


def adstock(x: np.ndarray, alpha, l_max: int = L_MAX) -> np.ndarray:
    """x shape (T, C), alpha shape (C,) -> adstocked x, shape (T, C)."""
    return np.einsum("tlc,lc->tc", lag_matrix(x, l_max), adstock_weights(alpha, l_max))


def saturation(x, lam):
    """Logistic saturation; x already scaled to roughly [0, 1+]."""
    z = np.exp(-np.asarray(lam) * np.asarray(x))
    return (1 - z) / (1 + z)
