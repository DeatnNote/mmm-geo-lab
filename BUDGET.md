# Budget reallocation

Same simulated data and model as the main study. Total weekly budget fixed; each channel kept between 0.5x and 2x its current spend. Gains are true extra sign-ups per week from the TRUE response curves, relative to the current plan. All data simulated.

## independent spend, uncalibrated MMM (5 datasets)

| Plan | True gain / week (mean, min-max) | Share of oracle gain | Predicted gain / week | 90% interval covers true gain |
|---|---:|---:|---:|---:|
| MMM, optimizing expected sign-ups over the posterior | +274 (+118 to +477) | 81% | +424 | 60% |
| MMM, plugging in posterior-mean parameters | +239 (+82 to +399) | 72% | +370 | 80% |
| Naive regression ROIs (linear) | +280 (+150 to +477) | 84% | +377 | 80% |
| Oracle: true response curves | +318 (+221 to +477) | 100% | — | — |

## collinear spend, uncalibrated MMM (5 datasets)

| Plan | True gain / week (mean, min-max) | Share of oracle gain | Predicted gain / week | 90% interval covers true gain |
|---|---:|---:|---:|---:|
| MMM, optimizing expected sign-ups over the posterior | +243 (+175 to +328) | 79% | +351 | 100% |
| MMM, plugging in posterior-mean parameters | +117 (-21 to +296) | 36% | +220 | 100% |
| Naive regression ROIs (linear) | +243 (+35 to +342) | 76% | +273 | 100% |
| Oracle: true response curves | +307 (+247 to +342) | 100% | — | — |

## collinear spend, calibrated MMM (5 datasets)

| Plan | True gain / week (mean, min-max) | Share of oracle gain | Predicted gain / week | 90% interval covers true gain |
|---|---:|---:|---:|---:|
| MMM, optimizing expected sign-ups over the posterior | +245 (+184 to +328) | 80% | +327 | 100% |
| MMM, plugging in posterior-mean parameters | +130 (-40 to +305) | 39% | +196 | 100% |
| Naive regression ROIs (linear) | +243 (+35 to +342) | 76% | +263 | 100% |
| Oracle: true response curves | +307 (+247 to +342) | 100% | — | — |

## Findings

* **Optimizing over the posterior, not a point estimate, is what makes the MMM plan safe.** Averaging expected sign-ups over posterior draws captured about 80% of the oracle's gain in every scenario. Plugging in posterior-mean parameters captured only 36-39% when social and video spend were collinear, and lost sign-ups in one dataset.
* **With 0.5x-2x guardrails, even naive regression ROIs reallocate reasonably (76-84%)**: the constraints, not the model, do much of the work. The MMM's value here is in knowing how much a move is worth and how sure to be.
* **But the MMM's forecasts are optimistic.** Predicted gains exceeded true gains by 33-55% (the optimizer's curse: the plan is chosen where the model looks best), and the 90% interval covered the true gain in only 60% of independent-spend datasets. Calibrating with a geo test brought the collinear forecast closer (+327 vs +351 predicted, true +245) without changing the allocation much.
* Recommendation: treat a reallocation as a hypothesis and confirm the largest move with a geo test before scaling.

## Automated readout with a number check

`mmmlab/readout.py` builds a fact sheet of the only numbers a readout may use, a prompt for an LLM to draft the readout (an API key is needed; no LLM was called for these results), a deterministic template as a fallback, and a checker that rejects any draft containing a number not in the fact sheet.

Template readout (independent seed 0):

> Keeping the weekly budget at $170,000, the model recommends moving spend toward search (29% to 59% of budget) and away from video (35% to 18%). It expects about 436 extra sign-ups per week (90% interval 240 to 609), and gives a 99% probability that the new plan beats the current one. Changes are limited to between 0.5x and 2x each channel's current spend.

Checker on that readout: no unsupported numbers. On the same text with an invented '25% improvement' appended: flags [25.0].

