"""Geo-experiment analysis: estimators, replication study, and power.

All estimates are on the national-equivalent scale: weekly sign-ups divided by market share,
so a market of any size reads like "the whole country." The estimand is the weekly lift in the
measurement window (after the adstock ramp, which is excluded).

Estimators
- naive: treated minus control in the measurement window, ignoring the pre-period.
- did: difference-in-differences, a panel regression with market and week fixed effects;
  standard errors clustered by market.
- did_trends: the same, plus a separate linear trend for every market (relaxes parallel trends
  to parallel deviations from each market's own trend).
- synth: synthetic control; non-negative control weights summing to 1, fit on the pre-period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import t as t_dist

from .sim import GeoPanel, make_geo_panel

ESTIMATORS = ["naive", "did", "did_trends", "synth"]


def _normalized(panel: GeoPanel) -> np.ndarray:
    return panel.y / panel.share[:, None]


def _group_series(panel: GeoPanel, mask: np.ndarray) -> np.ndarray:
    """Share-weighted national-equivalent series for a group of markets."""
    return panel.y[mask].sum(axis=0) / panel.share[mask].sum()


def naive(panel: GeoPanel) -> dict:
    m = panel.window("measure")
    diff = _group_series(panel, panel.treated)[m] - _group_series(panel, ~panel.treated)[m]
    return {"estimate": float(diff.mean())}


def _panel_frame(panel: GeoPanel) -> pd.DataFrame:
    pre, mea = panel.window("pre"), panel.window("measure")
    weeks = np.r_[np.arange(panel.W)[pre], np.arange(panel.W)[mea]]
    yn = _normalized(panel)
    G = len(panel.share)
    df = pd.DataFrame({
        "geo": np.repeat(np.arange(G), len(weeks)),
        "week": np.tile(weeks, G),
        "y": yn[:, weeks].ravel(),
        "treated": np.repeat(panel.treated.astype(int), len(weeks)),
    })
    df["post"] = (df["week"] >= panel.pre_weeks).astype(int)
    df["tp"] = df["treated"] * df["post"]
    df["t"] = df["week"] / panel.W
    return df


def did(panel: GeoPanel, geo_trends: bool = False) -> dict:
    """Two-way fixed-effects DiD on the national-equivalent scale, optionally with
    market-specific linear trends.

    Simulated noise scales with market size, so after dividing by share every market is equally
    noisy and equal weights are efficient. (Share-weighting was tried first: a few large markets
    dominated, the clustered errors became unreliable, and the false-positive rate rose to 8.5%.)
    The fixed effects and trends are absorbed by least-squares projection (Frisch-Waugh-Lovell),
    which stays numerically stable even though the trend terms are collinear with the week
    effects. Standard errors are clustered by market (CR1) with a t(G-1) reference distribution.
    """
    df = _panel_frame(panel)
    G = len(panel.share)
    geo = df["geo"].to_numpy()
    week = df["week"].to_numpy()
    nuisance = [(geo == g).astype(float) for g in range(G)]
    nuisance += [(week == wk).astype(float) for wk in np.unique(week)]
    if geo_trends:
        t = df["t"].to_numpy()
        nuisance += [(geo == g) * t for g in range(G)]
    Z = np.column_stack(nuisance)
    y, d = df["y"].to_numpy(), df["tp"].to_numpy(dtype=float)
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    rd = d - Z @ np.linalg.lstsq(Z, d, rcond=None)[0]
    est = float(rd @ ry / (rd @ rd))
    e = ry - est * rd
    scores = np.array([rd[geo == g] @ e[geo == g] for g in range(G)])
    n, k = len(y), np.linalg.matrix_rank(Z) + 1
    var = (G / (G - 1)) * ((n - 1) / (n - k)) * (scores @ scores) / (rd @ rd) ** 2
    se = float(np.sqrt(var))
    crit = t_dist.ppf(0.975, G - 1)
    p = float(2 * t_dist.sf(abs(est / se), G - 1))
    return {"estimate": est, "se": se, "ci_low": est - crit * se, "ci_high": est + crit * se, "p_value": p}


def synth(panel: GeoPanel) -> dict:
    pre, mea = panel.window("pre"), panel.window("measure")
    target = _group_series(panel, panel.treated)
    donors = _normalized(panel)[~panel.treated]                  # (n_controls, W)
    big = 1e6                                                    # penalty that enforces sum(weights) ~= 1
    A = np.vstack([donors[:, pre].T, big * np.ones(donors.shape[0])])
    b = np.r_[target[pre], big]
    w, _ = nnls(A, b)
    synthetic = w @ donors
    return {"estimate": float((target[mea] - synthetic[mea]).mean()),
            "pre_rmse": float(np.sqrt(((target[pre] - synthetic[pre]) ** 2).mean())),
            "weights_sum": float(w.sum()), "n_donors_used": int((w > 1e-6).sum())}


def analyze(panel: GeoPanel) -> dict:
    return {"naive": naive(panel), "did": did(panel), "did_trends": did(panel, geo_trends=True),
            "synth": synth(panel)}


def replicate(n_reps: int, true_lift: float, design: str, trend_confound: float = 0.0,
              base_seed: int = 10_000, **panel_kwargs) -> dict:
    """Run the full design-and-analysis loop n_reps times on fresh simulated markets."""
    est = {k: [] for k in ESTIMATORS}
    covered = {"did": [], "did_trends": []}
    rejected = {"did": [], "did_trends": []}
    for r in range(n_reps):
        panel = make_geo_panel(base_seed + r, true_lift, design=design, trend_confound=trend_confound,
                               **panel_kwargs)
        res = analyze(panel)
        for k in ESTIMATORS:
            est[k].append(res[k]["estimate"])
        for k in covered:
            covered[k].append(res[k]["ci_low"] <= true_lift <= res[k]["ci_high"])
            rejected[k].append(res[k]["p_value"] < 0.05)
    out = {"n_reps": n_reps, "true_lift": true_lift, "design": design, "trend_confound": trend_confound,
           "estimators": {}}
    for k in ESTIMATORS:
        e = np.array(est[k])
        row = {"mean_estimate": float(e.mean()), "bias": float(e.mean() - true_lift),
               "rmse": float(np.sqrt(((e - true_lift) ** 2).mean()))}
        if k in covered:
            row["ci95_coverage"] = float(np.mean(covered[k]))
            row["rejection_rate_5pct"] = float(np.mean(rejected[k]))
        out["estimators"][k] = row
    return out
