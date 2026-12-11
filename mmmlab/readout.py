"""
Stakeholder readout: an LLM drafts it, code checks it.

1. `fact_sheet()` turns one budget result into a small JSON of the ONLY numbers a readout may use.
2. `prompt()` builds the instruction for an LLM (needs an API key; not run in this repository).
   `template_readout()` produces the same readout deterministically, as a fallback.
3. `check_numbers()` extracts every number in a draft and flags any that is not in the fact sheet
   (within rounding). A readout that fails the check is not sent. Tested on deliberately wrong drafts.
"""
from __future__ import annotations

import json
import re

import numpy as np


def fact_sheet(r):
    m, o, n = r["plans"]["mmm_posterior"], r["plans"]["oracle_true_curves"], r["plans"]["naive_regression"]
    cur = r["plans"]["current"]["spend_share"]
    return {
        "weekly_budget_usd": round(r["weekly_budget"]),
        "channels": r["channels"],
        "current_share_pct": [round(100 * x) for x in cur],
        "recommended_share_pct": [round(100 * x) for x in m["spend_share"]],
        "predicted_extra_signups_per_week": round(m["predicted_gain_per_week"]),
        "predicted_interval_90pct": [round(m["predicted_gain_p05"]), round(m["predicted_gain_p95"])],
        "probability_beats_current_pct": round(100 * m["prob_beats_current"]),
        "naive_regression_plan_share_pct": [round(100 * x) for x in n["spend_share"]],
        "guardrails": "each channel between 0.5x and 2x its current spend; total budget unchanged",
    }


def prompt(facts):
    return ("Write a 5-sentence budget recommendation for a marketing director. Use ONLY the numbers in this JSON; "
            "do not compute new ones, do not round differently, and state the uncertainty interval.\n"
            + json.dumps(facts, indent=2))


def template_readout(f):
    ch = f["channels"]
    moves = sorted(zip(ch, f["current_share_pct"], f["recommended_share_pct"]), key=lambda x: x[2] - x[1])
    down, up = moves[0], moves[-1]
    return (f"Keeping the weekly budget at ${f['weekly_budget_usd']:,}, the model recommends moving spend toward "
            f"{up[0]} ({up[1]}% to {up[2]}% of budget) and away from {down[0]} ({down[1]}% to {down[2]}%). "
            f"It expects about {f['predicted_extra_signups_per_week']} extra sign-ups per week "
            f"(90% interval {f['predicted_interval_90pct'][0]} to {f['predicted_interval_90pct'][1]}), and gives a "
            f"{f['probability_beats_current_pct']}% probability that the new plan beats the current one. "
            f"Changes are limited to between 0.5x and 2x each channel's current spend.")


def _numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for m in re.findall(r"-?\d+(?:\.\d+)?", obj):
            yield float(m)


def check_numbers(text, facts, tol=0.5):
    """Return the numbers in `text` that do not match any number in the fact sheet (|diff| <= tol)."""
    allowed = np.array(sorted(set(_numbers(facts)) | {90.0}))           # 90 = the interval's level
    found = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
    return [x for x in found if np.min(np.abs(allowed - x)) > tol]
