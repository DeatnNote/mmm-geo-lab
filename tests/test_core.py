"""Unit tests: transforms, simulator ground truth, geo estimators, and the MMM pieces that don't sample."""
import numpy as np
import pytest

from mmmlab.geo import did, synth
from mmmlab.mmm import _fourier, ols_roi, split_rhat
from mmmlab.sim import (CHANNELS, TRUE_ALPHA, TRUE_BETA, TRUE_LAM, assign_treatment, make_geo_panel,
                        make_national, media_contributions, steady_state_lift)
from mmmlab.transforms import L_MAX, adstock, adstock_weights, lag_matrix, saturation


# --- transforms ---------------------------------------------------------------------------------
def test_adstock_weights_sum_to_one_and_decay():
    w = adstock_weights([0.2, 0.7])
    assert np.allclose(w.sum(axis=0), 1.0)
    assert np.all(np.diff(w, axis=0) <= 0)
    assert np.isclose(w[1, 1] / w[0, 1], 0.7)


def test_adstock_steady_state_equals_constant_spend():
    x = np.full((30, 2), 5.0)
    out = adstock(x, [0.3, 0.8])
    assert np.allclose(out[L_MAX:], 5.0)


def test_adstock_impulse_response_matches_weights():
    x = np.zeros((20, 1)); x[3, 0] = 1.0
    out = adstock(x, [0.5])
    assert np.allclose(out[3: 3 + L_MAX, 0], adstock_weights([0.5])[:, 0])
    assert np.allclose(out[:3], 0) and np.allclose(out[3 + L_MAX:], 0)


def test_lag_matrix_shapes_and_padding():
    x = np.arange(10, dtype=float).reshape(5, 2)
    lm = lag_matrix(x, 3)
    assert lm.shape == (5, 3, 2)
    assert np.allclose(lm[0, 1:], 0)
    assert np.allclose(lm[4, 2], x[2])


def test_saturation_bounds_and_monotonic():
    xs = np.linspace(0, 5, 50)
    s = saturation(xs, 1.5)
    assert s[0] == 0 and np.all(s < 1) and np.all(np.diff(s) > 0)


# --- simulator --------------------------------------------------------------------------------
def test_national_is_deterministic_and_truth_is_consistent():
    a, b = make_national(3), make_national(3)
    assert np.allclose(a.y, b.y)
    recomputed = media_contributions(a.spend, TRUE_ALPHA, TRUE_LAM, TRUE_BETA, a.spend_max)
    assert np.allclose(recomputed, a.contributions)
    assert a.true_roi_per_1k().shape == (len(CHANNELS),)


def test_collinear_scenario_is_actually_collinear():
    assert make_national(0, "collinear").spend_correlation()[1, 2] > 0.85
    assert abs(make_national(0, "independent").spend_correlation()[1, 2]) < 0.5


def test_steady_state_lift_positive_and_diminishing():
    nd = make_national(0)
    x0 = nd.spend[:, 2].mean()
    first = steady_state_lift(2, x0, 0.3 * x0, nd.spend_max)
    second = steady_state_lift(2, 1.3 * x0, 0.3 * x0, nd.spend_max)
    assert first > second > 0


def test_randomized_assignment_treats_one_per_pair():
    rng = np.random.default_rng(0)
    share = rng.lognormal(size=50); share /= share.sum()
    treated = assign_treatment(rng, share, "randomized")
    assert treated.sum() == 25
    order = np.argsort(share)
    for i in range(0, 50, 2):
        assert treated[order[i]] != treated[order[i + 1]]


def test_geo_lift_is_exact_in_measurement_window_without_noise():
    p = make_geo_panel(1, true_lift=200.0, noise_cv=0.0)
    p0 = make_geo_panel(1, true_lift=0.0, noise_cv=0.0)
    m = p.window("measure")
    added = (p.y - p0.y)[p.treated][:, m] / p.share[p.treated][:, None]
    assert np.allclose(added, 200.0)
    assert np.allclose((p.y - p0.y)[:, : p.pre_weeks], 0)


# --- geo estimators ---------------------------------------------------------------------------
def test_estimators_recover_lift_without_noise():
    p = make_geo_panel(2, true_lift=150.0, noise_cv=0.0, trend_sd=0.0)
    assert did(p)["estimate"] == pytest.approx(150.0, abs=1e-6)
    assert did(p, geo_trends=True)["estimate"] == pytest.approx(150.0, abs=1e-6)


def test_synth_weights_are_a_convex_combination():
    s = synth(make_geo_panel(3, true_lift=100.0))
    assert s["weights_sum"] == pytest.approx(1.0, abs=1e-4)
    assert s["n_donors_used"] >= 1


def test_did_trends_removes_most_of_the_bias_from_size_correlated_trends():
    """Growth multiplies with seasonality in the simulator, so linear market trends absorb most
    of the confounding but not all of it."""
    p = make_geo_panel(4, true_lift=0.0, design="largest", trend_confound=0.04, noise_cv=0.0, trend_sd=0.0)
    plain, trended = did(p)["estimate"], did(p, geo_trends=True)["estimate"]
    assert abs(plain) > 200
    assert abs(trended) < 0.15 * abs(plain)


def test_did_standard_errors_are_finite():
    for seed in range(5):
        r = did(make_geo_panel(seed, 100.0), geo_trends=True)
        assert np.isfinite(r["se"]) and r["se"] > 0


# --- MMM helpers ------------------------------------------------------------------------------
def test_fourier_shape():
    assert _fourier(np.arange(10)).shape == (10, 4)


def test_split_rhat_near_one_for_well_mixed_chains_and_large_for_stuck_chains():
    rng = np.random.default_rng(0)
    assert split_rhat(rng.normal(size=(4, 500))) < 1.02
    stuck = np.vstack([rng.normal(loc=k * 5, size=500) for k in range(4)])
    assert split_rhat(stuck) > 1.5


def test_ols_baseline_returns_one_roi_per_channel():
    assert ols_roi(make_national(0)).shape == (len(CHANNELS),)
