"""Run every study and write results/*.json. Resumable: finished model fits are cached.

    python -m mmmlab.run geo        # geo-experiment replication and power studies (~2 min)
    python -m mmmlab.run mmm        # MMM recovery and calibration studies (~25 min, 15 fits)
    python -m mmmlab.report         # RESULTS.md from the JSON
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .geo import did, replicate
from .mmm import LiftTest, diagnostics, fit_mmm, ols_roi, roi_posterior
from .sim import CHANNELS, make_geo_panel, make_national, steady_state_lift

OUT = Path("results")
SEEDS = [0, 1, 2, 3, 4]
GEO_REPS = 400
SPEND_INCREASE = 0.30   # geo test raises video spend by 30% in treated markets
VIDEO = CHANNELS.index("video")


def _save(name: str, obj) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2))


def _video_test_setup(nd):
    x0 = float(nd.spend[:, VIDEO].mean())
    dx = SPEND_INCREASE * x0
    return x0, dx, steady_state_lift(VIDEO, x0, dx, nd.spend_max)


def run_geo() -> None:
    nd = make_national(seed=0)
    _, _, lift = _video_test_setup(nd)
    studies = {
        "randomized_true_lift": replicate(GEO_REPS, lift, "randomized"),
        "randomized_null": replicate(GEO_REPS, 0.0, "randomized"),
        "largest_markets_confounded_trends": replicate(GEO_REPS, lift, "largest", trend_confound=0.04),
    }
    power = {}
    for weeks in (4, 8, 12):
        r = replicate(GEO_REPS, lift, "randomized", measure_weeks=weeks)
        power[str(weeks)] = {k: r["estimators"][k]["rejection_rate_5pct"] for k in ("did", "did_trends")}
    _save("geo_studies.json", {"true_lift": lift, "reps": GEO_REPS, "studies": studies,
                               "power_by_measure_weeks": power})
    print("geo studies written")


def _fit_record(nd, lift_test=None) -> dict:
    t0 = time.time()
    idata, y_scale = fit_mmm(nd, lift_test=lift_test, draws=500, tune=1000, chains=4)
    roi = roi_posterior(idata, nd, y_scale)
    lo, hi = np.percentile(roi, [5, 95], axis=0)
    return {"roi_mean": roi.mean(axis=0).tolist(), "roi_p05": lo.tolist(), "roi_p95": hi.tolist(),
            "diagnostics": diagnostics(idata), "seconds": round(time.time() - t0, 1)}


def run_mmm() -> None:
    cache_dir = OUT / "fits"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in SEEDS:
        jobs.append(("independent", seed, "uncalibrated"))
    for seed in SEEDS:
        jobs.append(("collinear", seed, "uncalibrated"))
        jobs.append(("collinear", seed, "calibrated"))
    for scenario, seed, arm in jobs:
        path = cache_dir / f"{scenario}_seed{seed}_{arm}.json"
        if path.exists():
            continue
        nd = make_national(seed=seed, scenario=scenario)
        rec = {"scenario": scenario, "seed": seed, "arm": arm, "channels": CHANNELS,
               "true_roi": nd.true_roi_per_1k().tolist(), "ols_roi": ols_roi(nd).tolist(),
               "corr_social_video": float(nd.spend_correlation()[1, 2])}
        lift_test = None
        if arm == "calibrated":
            x0, dx, true_lift = _video_test_setup(nd)
            panel = make_geo_panel(seed=1000 + seed, true_lift=true_lift, design="randomized", measure_weeks=8)
            g = did(panel)
            lift_test = LiftTest(VIDEO, x0, dx, g["estimate"], g["se"])
            rec["geo_test"] = {"true_lift": true_lift, "estimate": g["estimate"], "se": g["se"],
                               "p_value": g["p_value"]}
        rec.update(_fit_record(nd, lift_test))
        path.write_text(json.dumps(rec, indent=2))
        print(f"done {path.name} in {rec['seconds']}s {rec['diagnostics']}", flush=True)
    fits = [json.loads(p.read_text()) for p in sorted(cache_dir.glob("*.json"))]
    _save("mmm_fits.json", fits)
    print(f"mmm studies written ({len(fits)} fits)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("geo", "all"):
        run_geo()
    if what in ("mmm", "all"):
        run_mmm()
