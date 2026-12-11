# Results

All numbers are generated from `results/*.json` by `python -m mmmlab.report`. All data is simulated, with known ground truth.

## Geo experiments

Each row is 400 simulated tests on 50 markets (26 pre-period weeks, an 8-week adstock ramp that is excluded, 4 measurement weeks). True national-equivalent lift: 119.1 sign-ups per week from a 30% video spend increase.

### Randomized matched pairs, real lift

| Estimator | Mean estimate | Bias | RMSE | 95% CI coverage | Rejects at 5% |
|---|---|---|---|---|---|
| naive | 122.3 | +3.2 | 121.0 | — | — |
| did | 124.9 | +5.8 | 71.4 | 0.930 | 0.415 |
| did_trends | 119.0 | -0.1 | 71.8 | 0.940 | 0.395 |
| synth | 126.9 | +7.9 | 98.6 | — | — |

### Randomized matched pairs, no lift (false-positive check)

| Estimator | Mean estimate | Bias | RMSE | 95% CI coverage | Rejects at 5% |
|---|---|---|---|---|---|
| naive | 3.2 | +3.2 | 121.0 | — | — |
| did | 5.8 | +5.8 | 71.4 | 0.930 | 0.070 |
| did_trends | -0.1 | -0.1 | 71.8 | 0.940 | 0.060 |
| synth | 7.9 | +7.9 | 98.6 | — | — |

### Largest markets treated, growth trends tied to size

| Estimator | Mean estimate | Bias | RMSE | 95% CI coverage | Rejects at 5% |
|---|---|---|---|---|---|
| naive | 708.5 | +589.4 | 603.9 | — | — |
| did | 529.7 | +410.6 | 419.1 | 0.000 | 1.000 |
| did_trends | 115.3 | -3.8 | 91.8 | 0.915 | 0.310 |
| synth | 360.4 | +241.3 | 272.1 | — | — |

### Power by measurement length (randomized design, real lift)

| Measurement weeks | Power, DiD | Power, DiD with market trends |
|---|---|---|
| 4 | 0.415 | 0.395 |
| 8 | 0.497 | 0.400 |
| 12 | 0.530 | 0.420 |

## Bayesian media mix model

ROI is sign-ups per $1,000 of spend. Intervals are the 5th to 95th percentile of the posterior (90%). Each fit: 4 chains, 1,000 tuning and 500 kept draws per chain.

### Independent spend (5 datasets)

| Channel | Mean abs. % error, Bayesian MMM | Mean abs. % error, OLS on raw spend | 90% interval covers truth |
|---|---|---|---|
| search | 10.4% | 19.0% | 5/5 |
| social | 21.1% | 39.3% | 5/5 |
| video | 30.5% | 62.7% | 5/5 |
| display | 23.4% | 41.3% | 4/5 |

Overall: Bayesian MMM 21.3% mean absolute error vs. 40.6% for OLS; intervals covered the truth in 19/20 channel-datasets.

### Collinear social and video spend (mean correlation 0.92, 5 datasets)

Calibrated fits add one geo test on video (randomized, 8 measurement weeks) as a lift-test likelihood.

| Channel | Abs. % error, uncalibrated | Abs. % error, calibrated | 90% interval width / true ROI, uncalibrated | ... calibrated | Coverage, uncalibrated | Coverage, calibrated |
|---|---|---|---|---|---|---|
| search | 14.2% | 14.0% | 0.61 | 0.61 | 5/5 | 5/5 |
| social | 34.7% | 26.9% | 1.55 | 1.44 | 5/5 | 5/5 |
| video | 34.7% | 27.9% | 1.72 | 1.47 | 5/5 | 5/5 |
| display | 20.6% | 20.8% | 0.85 | 0.85 | 5/5 | 5/5 |

Paired by dataset (calibrated vs. uncalibrated on the same data):

- search: error reduced in 3/5 datasets; interval narrowed in 2/5
- social: error reduced in 5/5 datasets; interval narrowed in 4/5
- video: error reduced in 3/5 datasets; interval narrowed in 5/5
- display: error reduced in 2/5 datasets; interval narrowed in 1/5

Geo tests used for calibration (true vs. measured weekly lift):

- seed 0: true 120.9, measured 137.4 ± 67.4 (error +16.5, p = 0.047)
- seed 1: true 132.3, measured 153.7 ± 45.7 (error +21.4, p = 0.002)
- seed 2: true 97.6, measured 92.2 ± 56.2 (error -5.4, p = 0.107)
- seed 3: true 144.3, measured 114.8 ± 74.6 (error -29.5, p = 0.130)
- seed 4: true 104.6, measured 154.3 ± 68.1 (error +49.8, p = 0.028)

### Sampler diagnostics

Max R-hat across all 15 fits: 1.0193. Fits with any divergent transitions: 4/15 (total 6 of 30000 draws).

Fits above the common R-hat threshold of 1.01 (reported, not re-run, to avoid selective re-sampling):

- collinear, seed 1, calibrated: R-hat 1.0125
- collinear, seed 1, uncalibrated: R-hat 1.0193
- collinear, seed 2, uncalibrated: R-hat 1.0146
- collinear, seed 4, uncalibrated: R-hat 1.0147

