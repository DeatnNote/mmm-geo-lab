"""Bayesian media mix model (PyMC), with optional calibration from a geo lift test.

Model, on sign-ups scaled by their maximum:
  y_t = intercept + trend * (t/T) + Fourier(yearly, 2 harmonics) + sum_c beta_c * sat_c(adstock_c(x_c)) + e_t
  adstock_c: normalized geometric carryover over 8 lags with decay alpha_c ~ Beta(2, 2)
  sat_c:     logistic saturation on spend / max spend, steepness lam_c ~ Gamma(2, 1)
  beta_c ~ HalfNormal(1), e_t ~ Normal(0, sigma)

The model is told nothing about the true parameters; priors are generic and identical for
every channel.

Calibration: a geo test measures the weekly sign-up lift from raising one channel's steady
spend from x0 to x0 + dx. The model's implied lift for that change is
beta_c * (sat_c((x0 + dx)/max) - sat_c(x0/max)) (steady state: normalized adstock of constant
spend equals the spend), and the test result enters as an extra Normal likelihood term with the
test's standard error. This is the standard "lift-test calibration" approach.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .sim import NationalData
from .transforms import L_MAX, lag_matrix, saturation


@dataclass
class LiftTest:
    channel: int
    x0: float          # weekly $ before
    dx: float          # weekly $ added
    lift: float        # measured national-equivalent weekly sign-up lift
    se: float          # its standard error


def _fourier(t: np.ndarray, period: float = 52.0, order: int = 2) -> np.ndarray:
    cols = []
    for k in range(1, order + 1):
        cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
    return np.column_stack(cols)


def fit_mmm(data: NationalData, lift_test: Optional[LiftTest] = None, draws: int = 1000, tune: int = 1000,
            chains: int = 4, seed: int = 0, target_accept: float = 0.95):
    T, C = data.spend.shape
    y_scale = data.y.max()
    y = data.y / y_scale
    s_max = data.spend_max
    X_lag = lag_matrix(data.spend / s_max)                # (T, L, C)
    t_s = data.t / T
    F = _fourier(data.t)
    lags = np.arange(L_MAX)[:, None]

    with pm.Model() as model:
        alpha = pm.Beta("alpha", 2, 2, shape=C)
        lam = pm.Gamma("lam", 2, 1, shape=C)
        beta = pm.HalfNormal("beta", 1.0, shape=C)
        intercept = pm.Normal("intercept", 0.5, 0.5)
        trend = pm.Normal("trend", 0, 0.5)
        gamma = pm.Normal("gamma", 0, 0.5, shape=F.shape[1])
        sigma = pm.HalfNormal("sigma", 0.1)

        w = alpha[None, :] ** lags
        w = w / w.sum(axis=0, keepdims=True)                          # (L, C)
        ads = pt.sum(X_lag * w[None, :, :], axis=1)                    # (T, C)
        sat = (1 - pt.exp(-lam * ads)) / (1 + pt.exp(-lam * ads))
        mu = intercept + trend * t_s + pt.dot(F, gamma) + pt.sum(beta * sat, axis=1)
        pm.Normal("y", mu, sigma, observed=y)

        if lift_test is not None:
            c = lift_test.channel
            a0 = lift_test.x0 / s_max[c]
            a1 = (lift_test.x0 + lift_test.dx) / s_max[c]
            sat_c = lambda a: (1 - pt.exp(-lam[c] * a)) / (1 + pt.exp(-lam[c] * a))
            implied = beta[c] * (sat_c(a1) - sat_c(a0))
            pm.Normal("lift_obs", implied, lift_test.se / y_scale, observed=lift_test.lift / y_scale)

        idata = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed,
                          target_accept=target_accept, progressbar=False)
    return idata, y_scale


def posterior_draws(idata, name: str) -> np.ndarray:
    """Stack chains and draws -> (n_draws, ...)."""
    a = np.asarray(idata.posterior[name])
    return a.reshape((-1,) + a.shape[2:])


def roi_posterior(idata, data: NationalData, y_scale: float) -> np.ndarray:
    """ROI per $1,000 for every posterior draw -> (n_draws, C)."""
    alpha, lam, beta = (posterior_draws(idata, k) for k in ("alpha", "lam", "beta"))
    X_lag = lag_matrix(data.spend / data.spend_max)              # (T, L, C)
    lags = np.arange(L_MAX)[None, :, None]
    w = alpha[:, None, :] ** lags
    w = w / w.sum(axis=1, keepdims=True)                          # (D, L, C)
    ads = np.einsum("tlc,dlc->dtc", X_lag, w)                    # (D, T, C)
    contrib = beta[:, None, :] * saturation(ads, lam[:, None, :]) * y_scale
    return contrib.sum(axis=1) / data.spend.sum(axis=0) * 1000


def split_rhat(draws: np.ndarray) -> float:
    """Classic split R-hat for one scalar, draws shaped (chains, n)."""
    c, n = draws.shape
    half = n // 2
    parts = np.concatenate([draws[:, :half], draws[:, half: 2 * half]], axis=0)
    m = parts.shape[1]
    W = parts.var(axis=1, ddof=1).mean()
    B = m * parts.mean(axis=1).var(ddof=1)
    var_hat = (m - 1) / m * W + B / m
    return float(np.sqrt(var_hat / W))


def diagnostics(idata) -> dict:
    rhats = []
    for name in ("alpha", "lam", "beta", "intercept", "trend", "gamma", "sigma"):
        a = np.asarray(idata.posterior[name])
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        rhats += [split_rhat(flat[:, :, i]) for i in range(flat.shape[2])]
    return {"max_rhat": float(max(rhats)),
            "divergences": int(np.asarray(idata.sample_stats["diverging"]).sum())}


def ols_roi(data: NationalData) -> np.ndarray:
    """Naive baseline: linear regression on raw spend (no carryover, no saturation) plus the same
    trend and seasonality terms. ROI = coefficient * 1000."""
    T = len(data.t)
    X = np.column_stack([np.ones(T), data.t / T, _fourier(data.t), data.spend])
    coef = np.linalg.lstsq(X, data.y, rcond=None)[0]
    return coef[-data.spend.shape[1]:] * 1000
