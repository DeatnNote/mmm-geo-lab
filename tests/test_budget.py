import numpy as np

from mmmlab.budget import linear_plan, optimize, response, true_total
from mmmlab.readout import check_numbers, fact_sheet, template_readout
from mmmlab.sim import TRUE_BETA, TRUE_LAM, make_national


def test_optimizer_keeps_budget_and_guardrails_and_beats_current():
    nd = make_national(seed=0)
    cur, smax = nd.spend.mean(0), nd.spend_max
    s = optimize(TRUE_BETA, TRUE_LAM, smax, cur)
    assert np.isclose(s.sum(), cur.sum()) and (s >= 0.5 * cur - 1e-6).all() and (s <= 2 * cur + 1e-6).all()
    assert true_total(s, smax) >= true_total(cur, smax)


def test_optimum_equalizes_marginal_returns_for_interior_channels():
    nd = make_national(seed=1)
    cur, smax = nd.spend.mean(0), nd.spend_max
    s = optimize(TRUE_BETA, TRUE_LAM, smax, cur, low=0.01, high=100)
    eps = 1.0
    mr = (response(s + eps, TRUE_BETA, TRUE_LAM, smax) - response(s, TRUE_BETA, TRUE_LAM, smax)) / eps
    interior = (s > 0.01 * cur * 1.01) & (s < 100 * cur * 0.99)
    assert interior.sum() >= 2 and mr[interior].max() / mr[interior].min() < 1.02
    assert (mr[~interior] <= mr[interior].min() * 1.01).all()          # channels held at the floor earn less


def test_linear_plan_fills_best_roi_first():
    cur = np.array([10.0, 10.0, 10.0])
    s = linear_plan(np.array([1.0, 3.0, 2.0]), cur)
    assert np.isclose(s.sum(), 30) and s[1] == 20 and s[0] == 5


def test_readout_checker_flags_invented_numbers():
    r = {"weekly_budget": 170000.0, "channels": ["a", "b"],
         "plans": {"current": {"spend_share": [0.5, 0.5]},
                   "mmm_posterior": {"spend_share": [0.7, 0.3], "predicted_gain_per_week": 120.4, "predicted_gain_p05": 50.0,
                                     "predicted_gain_p95": 190.0, "prob_beats_current": 0.97},
                   "oracle_true_curves": {"spend_share": [0.7, 0.3]}, "naive_regression": {"spend_share": [1.0, 0.0]}}}
    f = fact_sheet(r)
    good = template_readout(f)
    assert check_numbers(good, f) == []
    assert check_numbers(good + " That is a 35% lift.", f) == [35.0]
