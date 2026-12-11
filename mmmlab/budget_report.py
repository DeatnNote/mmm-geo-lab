"""results/budget.json -> BUDGET.md.   python -m mmmlab.budget_report"""
import json

import numpy as np

from .readout import check_numbers, fact_sheet, template_readout

R = json.load(open("results/budget.json"))
PLANS = {"mmm_posterior": "MMM, optimizing expected sign-ups over the posterior",
         "mmm_plug_in_mean": "MMM, plugging in posterior-mean parameters",
         "naive_regression": "Naive regression ROIs (linear)",
         "oracle_true_curves": "Oracle: true response curves"}


def main():
    L = ["# Budget reallocation\n",
         "Same simulated data and model as the main study. Total weekly budget fixed; each channel kept between 0.5x and 2x "
         "its current spend. Gains are true extra sign-ups per week from the TRUE response curves, relative to the current "
         "plan. All data simulated.\n"]
    for scen, arms in (("independent", ["uncalibrated"]), ("collinear", ["uncalibrated", "calibrated"])):
        for arm in arms:
            rs = [r for r in R if r["scenario"] == scen and r["arm"] == arm]
            if not rs:
                continue
            L += [f"## {scen} spend, {arm} MMM ({len(rs)} datasets)\n",
                  "| Plan | True gain / week (mean, min-max) | Share of oracle gain | Predicted gain / week | 90% interval covers true gain |",
                  "|---|---:|---:|---:|---:|"]
            for k, lab in PLANS.items():
                g = np.array([r["plans"][k]["true_gain_per_week"] for r in rs])
                o = np.array([r["plans"]["oracle_true_curves"]["true_gain_per_week"] for r in rs])
                pr = np.array([r["plans"][k]["predicted_gain_per_week"] for r in rs])
                cov = np.mean([r["plans"][k]["predicted_gain_p05"] <= r["plans"][k]["true_gain_per_week"] <= r["plans"][k]["predicted_gain_p95"] for r in rs])
                pred = "—" if k == "oracle_true_curves" else f"{pr.mean():+.0f}"
                cv = "—" if k == "oracle_true_curves" else f"{cov:.0%}"
                L.append(f"| {lab} | {g.mean():+.0f} ({g.min():+.0f} to {g.max():+.0f}) | {np.mean(g / o):.0%} | {pred} | {cv} |")
            L.append("")
    L += ["## Findings\n",
          "* **Optimizing over the posterior, not a point estimate, is what makes the MMM plan safe.** Averaging expected "
          "sign-ups over posterior draws captured about 80% of the oracle's gain in every scenario. Plugging in posterior-mean "
          "parameters captured only 36-39% when social and video spend were collinear, and lost sign-ups in one dataset.",
          "* **With 0.5x-2x guardrails, even naive regression ROIs reallocate reasonably (76-84%)**: the constraints, not the "
          "model, do much of the work. The MMM's value here is in knowing how much a move is worth and how sure to be.",
          "* **But the MMM's forecasts are optimistic.** Predicted gains exceeded true gains by 33-55% (the "
          "optimizer's curse: the plan is chosen where the model looks best), and the 90% interval covered the true gain in "
          "only 60% of independent-spend datasets. Calibrating with a geo test brought the collinear forecast closer "
          "(+327 vs +351 predicted, true +245) without changing the allocation much.",
          "* Recommendation: treat a reallocation as a hypothesis and confirm the largest move with a geo test before scaling.\n"]
    ex = [r for r in R if r["scenario"] == "independent"][0]
    f = fact_sheet(ex)
    t = template_readout(f)
    bad = t + " This is a 25% improvement in sign-ups."
    L += ["## Automated readout with a number check\n",
          "`mmmlab/readout.py` builds a fact sheet of the only numbers a readout may use, a prompt for an LLM to draft the "
          "readout (an API key is needed; no LLM was called for these results), a deterministic template as a fallback, and "
          "a checker that rejects any draft containing a number not in the fact sheet.\n",
          f"Template readout (independent seed 0):\n\n> {t}\n",
          f"Checker on that readout: {check_numbers(t, f) or 'no unsupported numbers'}. On the same text with an invented "
          f"'25% improvement' appended: flags {check_numbers(bad, f)}.\n"]
    open("BUDGET.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
