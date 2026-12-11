"""
Budget reallocation from the fitted MMM, scored against the true response curves.

Steady state: with normalized adstock, a constant weekly spend s in channel c produces
    sign-ups_c(s) = beta_c * saturation(s / spend_max_c, lam_c)
per week (carryover only changes WHEN the effect lands). The optimizer keeps the total weekly
budget fixed and moves money between channels to maximize EXPECTED weekly sign-ups, averaging
over posterior draws (not plugging in a single best guess), within guardrails of 0.5x-2x each
channel's current spend. It also reports the posterior probability that the new plan beats the
current one, and the incremental sign-ups it predicts, so the forecast can be checked against
what the true curves deliver.

Baselines: the current plan; a plan built from naive regression ROIs (linear, so it pushes every
channel it ranks highest to the upper guardrail); and the oracle plan built from the TRUE curves.

  python -m mmmlab.budget        (needs the posterior draws saved by fit_and_save; ~25 min)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .sim import CHANNELS, TRUE_BETA, TRUE_LAM, make_national
from .transforms import saturation

OUT = Path("results")
DRAWS = OUT / "draws"
LOW, HIGH = 0.5, 2.0


def response(spend, beta, lam, spend_max):
    """Weekly steady-state sign-ups per channel. spend (C,), beta/lam (D, C) or (C,)."""
    return beta * saturation(spend / spend_max, lam)


def optimize(beta, lam, spend_max, current, low=LOW, high=HIGH):
    """Maximize mean over draws of total response, sum(spend) fixed, bounds low..high x current."""
    beta, lam = np.atleast_2d(beta), np.atleast_2d(lam)
    B = current.sum()

    def neg(s):
        return -response(s, beta, lam, spend_max).sum(1).mean()

    bounds = [(low * c, high * c) for c in current]
    cons = [{"type": "eq", "fun": lambda s: s.sum() - B}]
    best = None
    for x0 in (current, np.full_like(current, B / len(current))):
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        x0 = x0 * B / x0.sum()
        r = minimize(neg, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def linear_plan(roi, current, low=LOW, high=HIGH):
    """Greedy LP for a linear model: everyone starts at the floor, the leftover budget fills channels in ROI order."""
    s = low * current
    left = current.sum() - s.sum()
    for c in np.argsort(-roi):
        add = min(left, high * current[c] - s[c])
        s[c] += add
        left -= add
    return s


def true_total(s, spend_max):
    return float(response(s, TRUE_BETA, TRUE_LAM, spend_max).sum())


def fit_and_save(scenario, seed, calibrated):
    """Refit one MMM (same settings as run.py) and keep the posterior draws needed here."""
    from .geo import did, make_geo_panel
    from .mmm import LiftTest, fit_mmm, posterior_draws
    from .run import VIDEO, _video_test_setup
    nd = make_national(seed=seed, scenario=scenario)
    lt = None
    if calibrated:
        x0, dx, tl = _video_test_setup(nd)
        g = did(make_geo_panel(seed=1000 + seed, true_lift=tl, design="randomized", measure_weeks=8))
        lt = LiftTest(VIDEO, x0, dx, g["estimate"], g["se"])
    idata, y_scale = fit_mmm(nd, lift_test=lt, draws=500, tune=1000, chains=4)
    DRAWS.mkdir(parents=True, exist_ok=True)
    np.savez(DRAWS / f"{scenario}_seed{seed}_{'calibrated' if calibrated else 'uncalibrated'}.npz",
             beta=posterior_draws(idata, "beta") * y_scale, lam=posterior_draws(idata, "lam"),
             alpha=posterior_draws(idata, "alpha"))


def evaluate(path):
    name = Path(path).stem
    scenario, seed_s, arm = name.split("_")
    seed = int(seed_s.replace("seed", ""))
    nd = make_national(seed=seed, scenario=scenario)
    d = np.load(path)
    beta, lam = d["beta"], d["lam"]
    smax = nd.spend_max
    current = nd.spend.mean(0)
    from .mmm import ols_roi
    plans = {"current": current, "mmm_posterior": optimize(beta, lam, smax, current),
             "mmm_plug_in_mean": optimize(beta.mean(0), lam.mean(0), smax, current),
             "naive_regression": linear_plan(ols_roi(nd), current),
             "oracle_true_curves": optimize(TRUE_BETA, TRUE_LAM, smax, current)}
    base_true = true_total(current, smax)
    post_cur = response(current, beta, lam, smax).sum(1)
    out = {"scenario": scenario, "seed": seed, "arm": arm, "channels": CHANNELS, "weekly_budget": float(current.sum()),
           "true_weekly_signups_current": base_true, "plans": {}}
    for k, s in plans.items():
        post = response(s, beta, lam, smax).sum(1)
        out["plans"][k] = {"spend_share": (s / s.sum()).tolist(), "spend": s.tolist(),
                           "true_gain_per_week": true_total(s, smax) - base_true,
                           "predicted_gain_per_week": float((post - post_cur).mean()),
                           "predicted_gain_p05": float(np.percentile(post - post_cur, 5)),
                           "predicted_gain_p95": float(np.percentile(post - post_cur, 95)),
                           "prob_beats_current": float((post > post_cur).mean())}
    return out


def main():
    jobs = [("independent", s, False) for s in range(5)] + [("collinear", s, c) for s in range(5) for c in (False, True)]
    for scen, seed, cal in jobs:
        p = DRAWS / f"{scen}_seed{seed}_{'calibrated' if cal else 'uncalibrated'}.npz"
        if not p.exists():
            fit_and_save(scen, seed, cal)
            print("fitted", p.name, flush=True)
    res = [evaluate(p) for p in sorted(DRAWS.glob("*.npz"))]
    (OUT / "budget.json").write_text(json.dumps(res, indent=2))
    print("budget results written", len(res))


if __name__ == "__main__":
    main() if len(sys.argv) == 1 else print(evaluate(sys.argv[1]))
