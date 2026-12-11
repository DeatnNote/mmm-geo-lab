# MMM + Geo Lab: Bayesian marketing mix modeling calibrated with geo experiments

A marketing measurement lab with known ground truth. It answers three questions a marketing
analytics team asks, and scores every answer against the truth:

1. **What is each channel's return?** A Bayesian media mix model (PyMC) with adstock (carryover)
   and saturation (diminishing returns) estimates ROI for four channels.
2. **Did a spend change cause a lift?** Geo experiments: matched-pair randomization across 50
   markets, analyzed with difference-in-differences and synthetic control, validated over 400
   simulated tests per scenario for bias, interval coverage, false-positive rate, and power.
3. **Can an experiment correct the model?** The geo test's measured lift is fed into the MMM as a
   lift-test likelihood, the standard way to calibrate an MMM where observational data can't
   separate channels.

## What is real and what is not

- **All data is simulated.** `mmmlab/sim.py` generates spend, sign-ups, and markets from known
  parameters, so every estimate can be scored exactly. Nothing here has touched real marketing
  data, and real data would add problems this simulator leaves out: competitors, promotions,
  measurement error in spend, and responses that change over time.
- **The model's priors know nothing about the truth.** Every channel gets the same generic
  priors.
- **Two analysis choices were changed during development** after checks exposed problems:
  share-weighted DiD gave unreliable clustered errors and an 8.5% false-positive rate, so DiD now
  weights markets equally (justified because simulated noise scales with market size); and the
  market-trend regression was rank-deficient, so fixed effects are now absorbed by projection.
  Both are documented in `mmmlab/geo.py`.
- **Convergence is imperfect on the hardest case.** Four of the ten collinear-spend fits have
  R-hat between 1.012 and 1.019, above the common 1.01 threshold. They are reported, not re-run.

## Results

Full tables, generated from the raw JSON: [`RESULTS.md`](RESULTS.md).

**Bayesian MMM vs. naive regression** (5 simulated datasets, independent spend): mean absolute ROI
error 21.3% vs. 40.6% for OLS on raw spend. OLS ignores carryover and diminishing returns, and
came in below the true ROI in 19 of 20 channel-datasets; on average it put video at 37% of its
true ROI. The MMM's 90% intervals covered the true
ROI in 19 of 20 channel-datasets.

**Geo experiments** (400 simulated tests per row, true lift 119 sign-ups/week, about 1.2% of volume):

| Design | Estimator | Bias | 95% CI coverage | False-positive rate |
|---|---|---|---|---|
| Randomized matched pairs | DiD | +5.8 | 0.930 | 0.070 |
| Randomized matched pairs | DiD with market trends | −0.1 | 0.940 | 0.060 |
| Largest markets treated, trends tied to size | DiD | +410.6 | 0.000 | — |
| Largest markets treated, trends tied to size | DiD with market trends | −3.8 | 0.915 | — |
| Largest markets treated, trends tied to size | Synthetic control | +241.3 | — | — |

- **Randomization works; convenience designs don't.** Treating the largest markets, whose growth
  differs, made plain DiD and synthetic control badly biased. Only market-specific trends recovered
  the lift, with coverage still below nominal (0.915).
- **False-positive rates were 6–7%, slightly above the nominal 5%.**
- **A 1.2% lift is hard to detect.** Power was about 40% with 4 measurement weeks and 53% with 12.
  A real test of this size would need more markets or a bigger spend change.

**Calibration** (5 datasets where social and video spend are 0.92 correlated): the uncalibrated
model can't separate the two channels, with 90% intervals wider than the true ROI itself. Adding
one geo test on video:

- reduced social's ROI error in **5 of 5** datasets and narrowed video's interval in **5 of 5**;
- cut mean absolute error from 34.7% to 26.9% (social) and 34.7% to 27.9% (video);
- **did not help video's point estimate every time** (better in 3 of 5). When the geo test itself
  was off, by up to +50 sign-ups/week on a true 105, calibration passed that error into the model.

## Budget reallocation and automated readouts ([BUDGET.md](BUDGET.md))

`mmmlab/budget.py` turns the fitted MMM into a budget plan: total weekly budget fixed, each channel
kept between 0.5x and 2x its current spend, expected sign-ups maximized over posterior draws, and
the plan scored against the TRUE response curves.

* Optimizing over the posterior captured **about 80% of the oracle's gain** in every scenario;
  plugging in posterior-mean parameters captured only 36-39% when spend was collinear.
* The MMM's forecasts were **optimistic by 33-55%** (the optimizer's curse), and
  its 90% interval covered the true gain in only 60% of independent-spend datasets, so the
  recommendation is to confirm the biggest move with a geo test.
* With the guardrails, naive regression ROIs reallocated almost as well (76-84%): the constraints
  do much of the work.
* `mmmlab/readout.py`: a fact sheet, an LLM prompt (not run: needs an API key), a template
  fallback, and a checker that rejects any readout containing a number not in the fact sheet
  (tested on a draft with an invented "25% improvement").

## How it works

| Component | File |
|---|---|
| Adstock and saturation transforms | `mmmlab/transforms.py` |
| Simulator with ground truth (national + geo panel) | `mmmlab/sim.py` |
| Bayesian MMM, lift-test calibration, ROI posterior, R-hat | `mmmlab/mmm.py` |
| Geo estimators (naive, DiD, DiD + trends, synthetic control), replication study | `mmmlab/geo.py` |
| Study runner (resumable) and report generator | `mmmlab/run.py`, `mmmlab/report.py` |

**MMM:** sign-ups = intercept + trend + yearly seasonality + Σ β_c · saturation(adstock(spend_c)) + noise.
Adstock is normalized geometric carryover over 8 weeks; saturation is logistic. Sampled with NUTS
(4 chains, 1,000 tuning + 500 kept draws).

**Calibration:** the geo test measures the weekly lift from raising video's steady spend by 30%.
The model's implied lift for that change, β · (sat(x₀ + Δx) − sat(x₀)), is tied to the measured
lift through a Normal likelihood with the test's standard error.

**Geo test:** 50 markets, 26 pre-period weeks, an 8-week adstock ramp excluded from measurement,
then 4 measurement weeks. DiD standard errors are clustered by market.

## How to run

```bash
python -m venv venv && . venv/bin/activate      # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest

pytest -q                        # 17 tests, about 10 seconds
python -m mmmlab.run geo         # geo studies, a few minutes
python -m mmmlab.run mmm         # 15 Bayesian fits, about 25 minutes; resumable
python -m mmmlab.report          # regenerate RESULTS.md
```
