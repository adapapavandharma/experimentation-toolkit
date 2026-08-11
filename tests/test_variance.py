"""Tests for src/variance.py (CUPED).

Three things have to be true for CUPED to be worth using, and each is tested
independently rather than assumed:

  1. theta is Cov(Y,X)/Var(X) -- checked against a four-row fixture whose
     covariance can be computed by hand, and against a known regression slope.
  2. the adjusted estimator is unbiased -- checked by averaging replications
     and comparing the residual bias to its own Monte Carlo standard error.
  3. the variance falls by rho^2 -- checked against the theoretical value at
     several correlations.

The simulate() tests are a regression guard: an earlier version built the
covariate from a shared latent factor, so the realised correlation did not
match the requested one and the (1 - rho^2) prediction looked wrong when it
was the data generator that was misparameterised.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import variance


# ---------------------------------------------------------------------------
# A hand-computable fixture
# ---------------------------------------------------------------------------
#
#   x = [1, 2, 3, 4]        mean 2.5
#   y = [2, 4, 5, 4]        mean 3.75
#
#   dx = [-1.5, -0.5,  0.5, 1.5]
#   dy = [-1.75, 0.25, 1.25, 0.25]
#   sum(dx*dy) = 2.625 - 0.125 + 0.625 + 0.375 = 3.5
#   Cov(y,x) with ddof=1 = 3.5 / 3        = 7/6
#   Var(x)   with ddof=1 = 5 / 3          = 5/3
#   theta = (7/6) / (5/3) = 7/10          = 0.7   exactly
#
#   y_adj = y - 0.7*(x - 2.5) = [3.05, 4.35, 4.65, 2.95]
#   assignment = [0, 1, 0, 1]
#     raw   : treatment mean (4+4)/2 = 4.0,  control mean (2+5)/2 = 3.5 -> +0.5
#     cuped : treatment (4.35+2.95)/2 = 3.65, control (3.05+4.65)/2 = 3.85 -> -0.2
#
HAND_Y = np.array([2.0, 4.0, 5.0, 4.0])
HAND_X = np.array([1.0, 2.0, 3.0, 4.0])
HAND_A = np.array([0, 1, 0, 1])


def test_theta_equals_covariance_over_variance_exactly():
    """theta = Cov(Y,X)/Var(X) = (7/6)/(5/3) = 0.7 on the fixture above."""
    result = variance.cuped(HAND_Y, HAND_X, HAND_A)
    assert result.theta == pytest.approx(0.7, abs=1e-12)


def test_cuped_adjustment_reproduces_the_hand_computed_estimates():
    """Both point estimates are exact rationals on this fixture."""
    result = variance.cuped(HAND_Y, HAND_X, HAND_A)
    assert result.ate_raw == pytest.approx(0.5, abs=1e-12)
    assert result.ate_cuped == pytest.approx(-0.2, abs=1e-12)


def test_theta_recovers_a_known_regression_slope():
    """Build y = 3x + independent noise; theta must recover the slope 3.

    An independent construction with a known answer, rather than a restatement
    of the implementation. The estimator's standard error is
    sigma_noise / (sigma_x * sqrt(n)) = 2 / (2 * sqrt(50000)) = 0.0045, so the
    0.02 tolerance is ~4.5 SE and does not depend on a lucky RNG stream.
    """
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 2.0, 50_000)
    y = 3.0 * x + rng.normal(0.0, 2.0, 50_000)
    a = rng.integers(0, 2, 50_000)

    assert variance.cuped(y, x, a).theta == pytest.approx(3.0, abs=0.02)


def test_a_constant_covariate_leaves_the_estimate_untouched():
    """Var(X) = 0 means there is nothing to adjust for; theta falls back to 0."""
    with warnings.catch_warnings():
        # np.corrcoef divides by a zero standard deviation here.
        warnings.simplefilter("ignore", RuntimeWarning)
        result = variance.cuped(HAND_Y, np.ones(4), HAND_A)

    assert result.theta == 0.0
    assert result.ate_cuped == pytest.approx(result.ate_raw, abs=1e-12)
    assert result.se_cuped == pytest.approx(result.se_raw, abs=1e-12)


def test_cuped_result_string_reports_both_estimates_and_the_saving():
    """The summary line has to state the variance cut and the traffic it buys."""
    result = variance.cuped(*variance.simulate(n=50_000, true_effect=0.05,
                                               correlation=0.7))
    rendered = str(result)

    assert f"{result.ate_raw:+.4f}" in rendered
    assert f"{result.ate_cuped:+.4f}" in rendered
    assert f"variance -{result.variance_reduction:.1%}" in rendered
    assert f"{result.effective_sample_multiplier:.2f}x the traffic" in rendered
    # rho = 0.7 -> a ~49% cut, worth ~1.95x the traffic.
    assert "variance -48" in rendered or "variance -49" in rendered


def test_variance_reduction_and_traffic_multiplier_are_algebraically_linked():
    """multiplier = 1 / (1 - reduction), an identity the two properties must obey."""
    result = variance.cuped(*variance.simulate(n=20_000, correlation=0.7))
    assert result.effective_sample_multiplier == pytest.approx(
        1.0 / (1.0 - result.variance_reduction), rel=1e-12)


# ---------------------------------------------------------------------------
# simulate() must realise the correlation it was asked for
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rho", [-0.6, -0.3, 0.0, 0.3, 0.5, 0.7, 0.9, 0.95])
def test_simulate_realises_the_requested_correlation(rho):
    """REGRESSION TEST. corr(y, x_pre) must equal the `correlation` argument.

    The generator draws x ~ N(0,1) and baseline = rho*x + sqrt(1-rho^2)*e, so
    the population correlation is exactly rho. At n = 100,000 the sampling
    error is (1 - rho^2)/sqrt(n) <= 0.0032, so the 0.015 tolerance is at least
    4.7 SE and does not lean on a particular RNG stream. The measured
    deviation across this grid never exceeds 0.0027.

    If this drifts, the (1 - rho^2) variance-reduction claim silently becomes
    a comparison against the wrong theoretical value.
    """
    y, x, _ = variance.simulate(n=100_000, correlation=rho)
    assert float(np.corrcoef(y, x)[0, 1]) == pytest.approx(rho, abs=0.015)


@pytest.mark.parametrize("rho", [0.3, 0.7, 0.9])
def test_cuped_result_reports_the_realised_correlation(rho):
    y, x, a = variance.simulate(n=100_000, correlation=rho)
    result = variance.cuped(y, x, a)
    assert result.correlation == pytest.approx(rho, abs=0.015)
    assert result.correlation == pytest.approx(float(np.corrcoef(y, x)[0, 1]),
                                               rel=1e-12)


@pytest.mark.parametrize("rho", [1.0, -1.0, 1.5, -2.0])
def test_simulate_rejects_an_impossible_correlation(rho):
    with pytest.raises(ValueError, match="strictly between"):
        variance.simulate(n=100, correlation=rho)


def test_simulate_is_deterministic_given_a_seed():
    a1, b1, c1 = variance.simulate(n=1000, seed=42)
    a2, b2, c2 = variance.simulate(n=1000, seed=42)
    a3, _, _ = variance.simulate(n=1000, seed=43)

    assert np.array_equal(a1, a2) and np.array_equal(b1, b2) and np.array_equal(c1, c2)
    assert not np.array_equal(a1, a3)


def test_simulate_assignment_is_balanced_and_independent_of_the_covariate():
    """The condition that makes CUPED unbiased.

    X is drawn before assignment, so corr(X, assignment) must be ~0. If the
    covariate leaked into the assignment the adjustment would bias the
    estimate, and the module docstring's one rule would be violated.
    """
    _, x, a = variance.simulate(n=100_000, correlation=0.7)
    # SE of the mean is 0.5/sqrt(n) = 0.0016; SE of the correlation is
    # 1/sqrt(n) = 0.0032. Both tolerances are ~5 SE.
    assert float(a.mean()) == pytest.approx(0.5, abs=0.008)
    assert float(np.corrcoef(x, a)[0, 1]) == pytest.approx(0.0, abs=0.015)


def test_simulate_applies_the_treatment_effect_to_the_treated_only():
    """y - baseline must equal true_effect exactly on the treated, 0 elsewhere.

    Recovered by differencing two runs of the same seed with and without an
    effect, which isolates the effect term from the shared random draws.
    """
    y_null, x_null, a_null = variance.simulate(n=5000, true_effect=0.0, seed=11)
    y_eff, x_eff, a_eff = variance.simulate(n=5000, true_effect=0.25, seed=11)

    assert np.array_equal(x_null, x_eff)
    assert np.array_equal(a_null, a_eff)
    np.testing.assert_allclose(y_eff - y_null, 0.25 * a_eff, atol=1e-12)


# ---------------------------------------------------------------------------
# The rho^2 variance-reduction law
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rho, expected_reduction", [
    (0.3, 0.09),
    (0.5, 0.25),
    (0.7, 0.49),
    (0.9, 0.81),
])
def test_variance_reduction_matches_rho_squared(rho, expected_reduction):
    """Var(Y - theta*X) = Var(Y) * (1 - rho^2), so the reduction is rho^2.

    At n = 100,000 the measured reductions are 0.0911, 0.2509, 0.4902 and
    0.8097 against theory of 0.09, 0.25, 0.49 and 0.81 -- inside 0.0011
    everywhere, so a 0.01 tolerance is tight enough to catch a wrong exponent
    (rho instead of rho^2 would be off by 0.21 at rho = 0.3).
    """
    y, x, a = variance.simulate(n=100_000, correlation=rho)
    result = variance.cuped(y, x, a)
    assert result.variance_reduction == pytest.approx(expected_reduction, abs=0.01)


@pytest.mark.parametrize("rho, expected_multiplier", [
    (0.5, 1.0 / 0.75),      # 1.3333
    (0.7, 1.0 / 0.51),      # 1.9608  -- the README's "1.96x the traffic"
    (0.9, 1.0 / 0.19),      # 5.2632
])
def test_effective_sample_multiplier_is_one_over_one_minus_rho_squared(
        rho, expected_multiplier):
    """A 49% variance cut is worth 1.96x the traffic, and it is free.

    The multiplier is 1/(1-r) so it amplifies sampling error in r; at rho=0.9
    the SE is about 0.07 on a value of 5.26, hence a 6% relative tolerance
    (~4.6 SE) rather than the tighter one the lower correlations would allow.
    """
    y, x, a = variance.simulate(n=100_000, correlation=rho)
    result = variance.cuped(y, x, a)
    assert result.effective_sample_multiplier == pytest.approx(
        expected_multiplier, rel=0.06)


def test_a_useless_covariate_buys_nothing():
    """rho = 0 means no variance reduction, and no harm either."""
    y, x, a = variance.simulate(n=100_000, correlation=0.0)
    result = variance.cuped(y, x, a)
    assert result.variance_reduction == pytest.approx(0.0, abs=0.01)
    assert result.effective_sample_multiplier == pytest.approx(1.0, abs=0.03)


def test_a_negatively_correlated_covariate_helps_just_as_much():
    """Only rho^2 matters; theta simply comes out negative."""
    y, x, a = variance.simulate(n=100_000, correlation=-0.7)
    result = variance.cuped(y, x, a)
    assert result.theta < 0
    assert result.variance_reduction == pytest.approx(0.49, abs=0.01)


def test_variance_reduction_is_monotone_in_the_correlation():
    reductions = [
        variance.cuped(*variance.simulate(n=50_000, correlation=r)).variance_reduction
        for r in (0.1, 0.3, 0.5, 0.7, 0.9)
    ]
    assert reductions == sorted(reductions)


# ---------------------------------------------------------------------------
# Unbiasedness
# ---------------------------------------------------------------------------

def test_cuped_recovers_the_true_effect_in_a_single_large_experiment():
    """One 200k-user experiment: the adjusted estimate sits within 3 SE of truth."""
    y, x, a = variance.simulate(n=200_000, true_effect=0.05, correlation=0.7)
    result = variance.cuped(y, x, a)
    assert abs(result.ate_cuped - 0.05) < 3 * result.se_cuped
    # And the adjustment genuinely tightened the interval.
    assert result.se_cuped < result.se_raw


@pytest.mark.slow
def test_cuped_is_unbiased_across_replications():
    """Average 300 replications and compare the residual bias to its own SE.

    A statistically meaningful statement rather than an arbitrary tolerance:
    if CUPED were biased, the mean would sit many standard errors from the
    truth. Measured at seed 20260805: bias -> +0.00071 against a standard
    error of the mean of 0.00080, i.e. 0.9 SE. Seeded, so deterministic.
    """
    report = variance.bias_check(trials=300, n=10_000, true_effect=0.05)

    se_of_mean = report["sd_cuped"] / np.sqrt(report["trials"])
    assert abs(report["bias_cuped"]) < 3 * se_of_mean

    # The unadjusted difference in means is unbiased by construction, so the
    # two estimators must agree on the point estimate to within noise.
    assert report["mean_ate_cuped"] == pytest.approx(report["mean_ate_raw"],
                                                     abs=4 * se_of_mean)


@pytest.mark.slow
def test_cuped_shrinks_the_spread_of_estimates_across_replications():
    """The variance reduction shows up in the replication-to-replication spread.

    Default correlation is 0.7, so the across-replication variance should fall
    by about 49%. Measured 0.479 at these settings.
    """
    report = variance.bias_check(trials=300, n=10_000, true_effect=0.05)
    assert report["sd_cuped"] < report["sd_raw"]
    assert report["variance_reduction"] == pytest.approx(0.49, abs=0.05)
