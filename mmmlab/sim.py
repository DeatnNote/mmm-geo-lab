"""Simulated marketing data with known ground truth.

National data: 156 weeks of spend in four channels and a weekly KPI (sign-ups) built from a
baseline (level, trend, yearly seasonality), media effects (adstock -> saturation), and noise.
Every channel's true contribution and ROI are computed from the true parameters, so a model's
estimates can be scored exactly.

Two spend scenarios:
- "independent": channels flighted on their own schedules.
- "collinear": social and video share most of their flighting (correlation near 0.9), the
  classic case where an observational MMM cannot tell the two channels apart.

Geo panel: the same response, split across markets, for designing and analyzing a geo test
on one channel. The true national-equivalent lift of the tested spend increase is known.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transforms import L_MAX, adstock, saturation

CHANNELS = ["search", "social", "video", "display"]
TRUE_ALPHA = np.array([0.2, 0.5, 0.7, 0.3])        # adstock decay
TRUE_LAM = np.array([2.0, 1.5, 1.0, 3.0])          # saturation steepness (on spend / max spend)
TRUE_BETA = np.array([3000.0, 2000.0, 2500.0, 800.0])  # max weekly sign-ups from each channel
MEAN_SPEND = np.array([50_000.0, 40_000.0, 60_000.0, 20_000.0])  # weekly $
T_WEEKS = 156


@dataclass
class NationalData:
    spend: np.ndarray            # (T, C) weekly $
    y: np.ndarray                # (T,) weekly sign-ups
    t: np.ndarray                # (T,) week index
    contributions: np.ndarray    # (T, C) true sign-ups from each channel
    baseline: np.ndarray         # (T,) true non-media sign-ups
    scenario: str
    seed: int
    channels: list = field(default_factory=lambda: list(CHANNELS))

    @property
    def spend_max(self) -> np.ndarray:
        return self.spend.max(axis=0)

    def true_roi_per_1k(self) -> np.ndarray:
        """True ROI: total channel sign-ups per $1,000 of channel spend."""
        return self.contributions.sum(axis=0) / self.spend.sum(axis=0) * 1000

    def spend_correlation(self) -> np.ndarray:
        return np.corrcoef(self.spend.T)


def _flighting(rng, T, n_bursts=10, width=(2, 6)) -> np.ndarray:
    """Campaign on/off pattern: bursts of elevated spend on a base level."""
    pattern = np.full(T, 0.6)
    for _ in range(n_bursts):
        start = rng.integers(0, T)
        pattern[start: start + rng.integers(*width)] += rng.uniform(0.6, 1.2)
    return pattern


def make_national(seed: int = 0, scenario: str = "independent", noise_sd: float = 300.0) -> NationalData:
    if scenario not in ("independent", "collinear"):
        raise ValueError("scenario must be 'independent' or 'collinear'")
    rng = np.random.default_rng(seed)
    T, C = T_WEEKS, len(CHANNELS)
    shapes = np.column_stack([_flighting(rng, T) for _ in range(C)])
    if scenario == "collinear":
        shared = _flighting(rng, T, n_bursts=12)
        shapes[:, 1] = 0.85 * shared + 0.15 * shapes[:, 1]   # social
        shapes[:, 2] = 0.85 * shared + 0.15 * shapes[:, 2]   # video
    jitter = rng.lognormal(0.0, 0.10, size=(T, C))
    spend = shapes * jitter
    spend = spend / spend.mean(axis=0) * MEAN_SPEND

    contributions = media_contributions(spend, TRUE_ALPHA, TRUE_LAM, TRUE_BETA, spend.max(axis=0))
    t = np.arange(T)
    baseline = 6000 + 8.0 * t + 700 * np.sin(2 * np.pi * t / 52) + 300 * np.cos(2 * np.pi * t / 52)
    y = baseline + contributions.sum(axis=1) + rng.normal(0, noise_sd, T)
    return NationalData(spend=spend, y=y, t=t, contributions=contributions, baseline=baseline,
                        scenario=scenario, seed=seed)


def media_contributions(spend, alpha, lam, beta, spend_max) -> np.ndarray:
    return beta * saturation(adstock(spend, alpha) / spend_max, lam)


def steady_state_lift(channel: int, x0: float, dx: float, spend_max: np.ndarray) -> float:
    """True weekly national sign-up lift from raising a channel's steady weekly spend x0 -> x0 + dx.
    Normalized adstock means steady-state adstock equals spend."""
    s = spend_max[channel]
    return float(TRUE_BETA[channel] * (saturation((x0 + dx) / s, TRUE_LAM[channel])
                                        - saturation(x0 / s, TRUE_LAM[channel])))


# --------------------------------------------------------------------------------------------
# Geo panel
# --------------------------------------------------------------------------------------------
@dataclass
class GeoPanel:
    y: np.ndarray            # (G, W) weekly sign-ups per geo
    share: np.ndarray        # (G,) share of national volume
    treated: np.ndarray      # (G,) bool
    pre_weeks: int
    ramp_weeks: int
    measure_weeks: int
    true_lift: float         # national-equivalent weekly lift in the measurement window
    design: str

    @property
    def W(self) -> int:
        return self.y.shape[1]

    def window(self, name: str) -> slice:
        if name == "pre":
            return slice(0, self.pre_weeks)
        if name == "measure":
            return slice(self.pre_weeks + self.ramp_weeks, self.W)
        raise ValueError(name)


def assign_treatment(rng, share: np.ndarray, design: str) -> np.ndarray:
    """'randomized': matched pairs by size, one of each pair treated at random.
    'largest': the convenience design, treating the largest quarter of markets."""
    G = len(share)
    treated = np.zeros(G, dtype=bool)
    if design == "randomized":
        order = np.argsort(share)
        for i in range(0, G - 1, 2):
            treated[order[i + rng.integers(0, 2)]] = True
    elif design == "largest":
        treated[np.argsort(share)[-G // 4:]] = True
    else:
        raise ValueError("design must be 'randomized' or 'largest'")
    return treated


def make_geo_panel(seed: int, true_lift: float, design: str = "randomized", G: int = 50,
                   pre_weeks: int = 26, ramp_weeks: int = L_MAX, measure_weeks: int = 4,
                   trend_confound: float = 0.0, noise_cv: float = 0.03, trend_sd: float = 0.03,
                   national_level: float = 10_000.0, ramp_alpha: float = TRUE_ALPHA[2]) -> GeoPanel:
    """Markets share a national seasonal pattern, each with its own growth trend and noise.

    Treated markets get a spend increase sized to their share; after an adstock ramp of
    `ramp_weeks`, each treated market's lift is share_g * true_lift (true_lift is the
    national-equivalent weekly lift). The ramp is simulated and excluded from measurement.
    trend_confound > 0 makes larger markets grow faster, so trends differ by size.
    """
    rng = np.random.default_rng(seed)
    share = rng.lognormal(0, 0.8, G)
    share = share / share.sum()
    treated = assign_treatment(rng, share, design)
    W = pre_weeks + ramp_weeks + measure_weeks
    t = np.arange(W)
    season = 1 + 0.07 * np.sin(2 * np.pi * (t + rng.integers(0, 52)) / 52)
    z_size = (np.log(share) - np.log(share).mean()) / np.log(share).std()
    trend = rng.normal(0, trend_sd, G) + trend_confound * z_size      # growth over the window
    base = national_level * share[:, None] * season[None, :] * (1 + trend[:, None] * t[None, :] / W)
    noise = rng.normal(0, noise_cv, (G, W)) * base
    # adstock ramp: share of steady-state lift reached k weeks after the spend change
    ramp = np.zeros(W)
    k = np.arange(1, W - pre_weeks + 1)
    w = ramp_alpha ** np.arange(L_MAX)  # the tested channel (video) carries over with its own adstock
    w = w / w.sum()
    ramp[pre_weeks:] = np.cumsum(np.concatenate([w, np.zeros(max(0, len(k) - L_MAX))]))[: len(k)]
    lift = np.outer(treated * share, ramp) * true_lift
    return GeoPanel(y=base + noise + lift, share=share, treated=treated, pre_weeks=pre_weeks,
                    ramp_weeks=ramp_weeks, measure_weeks=measure_weeks, true_lift=true_lift,
                    design=design)
