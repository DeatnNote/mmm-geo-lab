"""Build RESULTS.md from results/*.json so no number is transcribed by hand.

Usage: python -m mmmlab.report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("results")


def _geo_section(g: dict) -> list:
    out = ["## Geo experiments", "",
           f"Each row is {g['reps']} simulated tests on 50 markets (26 pre-period weeks, an 8-week adstock "
           f"ramp that is excluded, 4 measurement weeks). True national-equivalent lift: "
           f"{g['true_lift']:.1f} sign-ups per week from a 30% video spend increase.", ""]
    names = {"randomized_true_lift": "Randomized matched pairs, real lift",
             "randomized_null": "Randomized matched pairs, no lift (false-positive check)",
             "largest_markets_confounded_trends": "Largest markets treated, growth trends tied to size"}
    for key, label in names.items():
        s = g["studies"][key]
        out += [f"### {label}", "", "| Estimator | Mean estimate | Bias | RMSE | 95% CI coverage | Rejects at 5% |",
                "|---|---|---|---|---|---|"]
        for est, r in s["estimators"].items():
            cov = f"{r['ci95_coverage']:.3f}" if "ci95_coverage" in r else "—"
            rej = f"{r['rejection_rate_5pct']:.3f}" if "rejection_rate_5pct" in r else "—"
            out.append(f"| {est} | {r['mean_estimate']:.1f} | {r['bias']:+.1f} | {r['rmse']:.1f} | {cov} | {rej} |")
        out.append("")
    out += ["### Power by measurement length (randomized design, real lift)", "",
            "| Measurement weeks | Power, DiD | Power, DiD with market trends |", "|---|---|---|"]
    for wk, p in g["power_by_measure_weeks"].items():
        out.append(f"| {wk} | {p['did']:.3f} | {p['did_trends']:.3f} |")
    return out + [""]


def _mmm_section(fits: list) -> list:
    chans = fits[0]["channels"]
    out = ["## Bayesian media mix model", "",
           "ROI is sign-ups per $1,000 of spend. Intervals are the 5th to 95th percentile of the posterior "
           "(90%). Each fit: 4 chains, 1,000 tuning and 500 kept draws per chain.", ""]

    def group(scenario, arm):
        return [f for f in fits if f["scenario"] == scenario and f["arm"] == arm]

    def summarize(fs):
        tr = np.array([f["true_roi"] for f in fs]); mean = np.array([f["roi_mean"] for f in fs])
        lo = np.array([f["roi_p05"] for f in fs]); hi = np.array([f["roi_p95"] for f in fs])
        ols = np.array([f["ols_roi"] for f in fs])
        return {"ape": np.abs(mean - tr) / tr, "ols_ape": np.abs(ols - tr) / tr,
                "covered": (lo <= tr) & (tr <= hi), "width": hi - lo, "rel_width": (hi - lo) / tr}

    ind = group("independent", "uncalibrated")
    if ind:
        s = summarize(ind)
        out += [f"### Independent spend ({len(ind)} datasets)", "",
                "| Channel | Mean abs. % error, Bayesian MMM | Mean abs. % error, OLS on raw spend | 90% interval covers truth |",
                "|---|---|---|---|"]
        for i, c in enumerate(chans):
            out.append(f"| {c} | {100 * s['ape'][:, i].mean():.1f}% | {100 * s['ols_ape'][:, i].mean():.1f}% | "
                       f"{int(s['covered'][:, i].sum())}/{len(ind)} |")
        out += ["", f"Overall: Bayesian MMM {100 * s['ape'].mean():.1f}% mean absolute error vs. "
                    f"{100 * s['ols_ape'].mean():.1f}% for OLS; intervals covered the truth in "
                    f"{int(s['covered'].sum())}/{s['covered'].size} channel-datasets.", ""]

    un, ca = group("collinear", "uncalibrated"), group("collinear", "calibrated")
    if un and ca:
        su, sc = summarize(un), summarize(ca)
        corr = np.mean([f["corr_social_video"] for f in un])
        out += [f"### Collinear social and video spend (mean correlation {corr:.2f}, {len(un)} datasets)", "",
                "Calibrated fits add one geo test on video (randomized, 8 measurement weeks) as a lift-test likelihood.", "",
                "| Channel | Abs. % error, uncalibrated | Abs. % error, calibrated | 90% interval width / true ROI, uncalibrated | ... calibrated | Coverage, uncalibrated | Coverage, calibrated |",
                "|---|---|---|---|---|---|---|"]
        for i, c in enumerate(chans):
            out.append(f"| {c} | {100 * su['ape'][:, i].mean():.1f}% | {100 * sc['ape'][:, i].mean():.1f}% | "
                       f"{su['rel_width'][:, i].mean():.2f} | {sc['rel_width'][:, i].mean():.2f} | "
                       f"{int(su['covered'][:, i].sum())}/{len(un)} | {int(sc['covered'][:, i].sum())}/{len(ca)} |")
        by = {(f["seed"], f["arm"]): f for f in un + ca}
        seeds = sorted({f["seed"] for f in ca})
        err = lambda f, i: abs(f["roi_mean"][i] - f["true_roi"][i])
        wid = lambda f, i: f["roi_p95"][i] - f["roi_p05"][i]
        out += ["", "Paired by dataset (calibrated vs. uncalibrated on the same data):", ""]
        for i, c in enumerate(chans):
            better = sum(err(by[(s, "calibrated")], i) < err(by[(s, "uncalibrated")], i) for s in seeds)
            narrower = sum(wid(by[(s, "calibrated")], i) < wid(by[(s, "uncalibrated")], i) for s in seeds)
            out.append(f"- {c}: error reduced in {better}/{len(seeds)} datasets; interval narrowed in {narrower}/{len(seeds)}")
        out += ["", "Geo tests used for calibration (true vs. measured weekly lift):", ""]
        for f in sorted(ca, key=lambda f: f["seed"]):
            g = f["geo_test"]
            out.append(f"- seed {f['seed']}: true {g['true_lift']:.1f}, measured {g['estimate']:.1f} ± {g['se']:.1f} "
                       f"(error {g['estimate'] - g['true_lift']:+.1f}, p = {g['p_value']:.3f})")
        out.append("")
    diag = [f["diagnostics"] for f in fits]
    out += ["### Sampler diagnostics", "",
            f"Max R-hat across all {len(fits)} fits: {max(d['max_rhat'] for d in diag):.4f}. "
            f"Fits with any divergent transitions: {sum(d['divergences'] > 0 for d in diag)}/{len(fits)} "
            f"(total {sum(d['divergences'] for d in diag)} of {len(fits) * 2000} draws).", ""]
    flagged = [f for f in fits if f["diagnostics"]["max_rhat"] > 1.01]
    if flagged:
        out += ["Fits above the common R-hat threshold of 1.01 (reported, not re-run, to avoid selective re-sampling):", ""]
        for f in flagged:
            out.append(f"- {f['scenario']}, seed {f['seed']}, {f['arm']}: R-hat {f['diagnostics']['max_rhat']:.4f}")
        out.append("")
    return out


def build() -> str:
    out = ["# Results", "", "All numbers are generated from `results/*.json` by `python -m mmmlab.report`. "
           "All data is simulated, with known ground truth.", ""]
    if (R / "geo_studies.json").exists():
        out += _geo_section(json.loads((R / "geo_studies.json").read_text()))
    if (R / "mmm_fits.json").exists():
        out += _mmm_section(json.loads((R / "mmm_fits.json").read_text()))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    Path("RESULTS.md").write_text(build())
    print("wrote RESULTS.md")
