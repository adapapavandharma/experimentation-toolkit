"""Tests for src/peeking.py.

The centrepiece here is the mSPRT bound. Its shape is the thing that is easy
to get wrong and hard to notice: a bound that grows like sqrt(n) still
"controls" the false positive rate perfectly, because it never rejects
anything. The tests below therefore pin the growth rate, not just the level.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import Z_ALPHA_TWO_SIDED_05

import peeking


# A log-spaced sample-size grid spanning six decades, used for the shape tests.
N_GRID = np.array([1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000,
                   100_000, 300_000, 1_000_000, 3_000_000, 10_000_000], dtype=float)


# ---------------------------------------------------------------------------
# msprt_bound — level
# ---------------------------------------------------------------------------

def test_msprt_bound_matches_the_closed_form_by_hand():
    """bound(n) = sqrt((1 + 1/r) * (2*ln(1/alpha) + ln(1+r))), r = n*tau^2.

    At n = 2000, tau = 0.05, alpha = 0.05:
      r = 2000 * 0.0025 = 5
      2*ln(20) = 5.9914645
      ln(6)    = 1.7917595
      (1 + 1/5) * (5.9914645 + 1.7917595) = 1.2 * 7.7832240 = 9.3398688
      sqrt(9.3398688) = 3.0561199
    """
    r = 5.0
    expected = math.sqrt((1 + 1 / r) * (2 * math.log(1 / 0.05) + math.log1p(r)))
    assert expected == pytest.approx(3.0561199, abs=1e-7)
    assert float(peeking.msprt_bound(2000)) == pytest.approx(expected, rel=1e-12)


def test_msprt_bound_always_exceeds_the_fixed_sample_threshold():
    """An always-valid bound is strictly more demanding than 1.96, everywhere.

    If it ever dipped below the fixed-sample critical value it would not be
    always-valid -- it would be a fixed test with extra steps and an inflated
    error rate. The minimum over six decades is 3.036, at r ~ 8.
    """
    bounds = peeking.msprt_bound(N_GRID)
    assert np.all(bounds > Z_ALPHA_TWO_SIDED_05)
    assert bounds.min() > 3.0

    dense = peeking.msprt_bound(np.arange(1, 5_000_000, 373))
    assert dense.min() == pytest.approx(3.0357, abs=1e-3)


@pytest.mark.parametrize("tau", [0.01, 0.05, 0.20])
def test_msprt_bound_exceeds_the_fixed_threshold_for_any_prior_width(tau):
    """The property must not depend on a lucky choice of tau."""
    bounds = peeking.msprt_bound(np.arange(1, 2_000_000, 499), tau=tau)
    assert bounds.min() > Z_ALPHA_TWO_SIDED_05
    assert bounds.min() > 3.0


# ---------------------------------------------------------------------------
# msprt_bound — growth rate. This is the regression test for the original bug.
# ---------------------------------------------------------------------------

def test_msprt_bound_does_not_diverge_like_sqrt_n():
    """REGRESSION TEST for the bound that grew like sqrt(n).

    Over a 10x increase in sample size (2,000 -> 20,000) a sqrt(n) bound would
    grow by sqrt(10) = 3.162. The correct mixture bound grows by 1.041,
    because the leading term is logarithmic. Anything approaching sqrt growth
    produces a rule that never rejects: a perfect false positive rate and no
    detections at all.
    """
    ratio = float(peeking.msprt_bound(20_000) / peeking.msprt_bound(2_000))

    assert ratio < 1.5                       # the property whose violation was the bug
    assert ratio == pytest.approx(1.041, abs=0.005)
    assert ratio < math.sqrt(10) / 2         # nowhere near sqrt(n) growth


@pytest.mark.parametrize("n_lo, n_hi", [
    (2_000, 20_000), (10_000, 100_000), (100_000, 1_000_000),
    (1_000_000, 10_000_000),
])
def test_msprt_bound_growth_per_decade_stays_bounded(n_lo, n_hi):
    """Each 10x in n must cost far less than the sqrt(10) = 3.16 a sqrt rule costs.

    Measured growth factors are 1.041, 1.070, 1.093, 1.080 -- flat, and always
    under 1.15.
    """
    ratio = float(peeking.msprt_bound(n_hi) / peeking.msprt_bound(n_lo))
    assert 1.0 < ratio < 1.15


def test_msprt_bound_grows_logarithmically_over_three_decades():
    """From n=10^4 to n=10^7 the bound rises only 29%, from 3.10 to 4.01.

    sqrt(n) growth over the same span would be a factor of 31.6.
    """
    lo = float(peeking.msprt_bound(1e4))
    hi = float(peeking.msprt_bound(1e7))
    assert lo == pytest.approx(3.1015, abs=1e-3)
    assert hi == pytest.approx(4.0148, abs=1e-3)
    assert hi / lo == pytest.approx(1.294, abs=0.01)


def test_msprt_bound_is_u_shaped_in_n():
    """Large early (the prior dominates), dips, then rises logarithmically.

    bound(100) = 5.574  >  bound(5000) = 3.047  <  bound(1e6) = 3.718.
    A monotonically increasing bound would mean the shape is wrong.
    """
    early = float(peeking.msprt_bound(100))
    trough = float(peeking.msprt_bound(5_000))
    late = float(peeking.msprt_bound(1_000_000))

    assert early > trough < late
    assert early == pytest.approx(5.5743, abs=1e-3)
    assert trough == pytest.approx(3.0466, abs=1e-3)
    assert late == pytest.approx(3.7177, abs=1e-3)


def test_msprt_bound_tightens_as_alpha_loosens():
    """A larger error budget buys a lower threshold; 2*ln(1/alpha) shrinks."""
    at_10 = float(peeking.msprt_bound(5_000, alpha=0.10))
    at_05 = float(peeking.msprt_bound(5_000, alpha=0.05))
    at_01 = float(peeking.msprt_bound(5_000, alpha=0.01))

    assert at_10 < at_05 < at_01
    assert at_10 == pytest.approx(2.7901, abs=1e-3)
    assert at_01 == pytest.approx(3.5718, abs=1e-3)


def test_msprt_bound_accepts_arrays_and_scalars_alike():
    arr = peeking.msprt_bound(np.array([2_000, 20_000]))
    assert arr.shape == (2,)
    assert float(arr[0]) == pytest.approx(float(peeking.msprt_bound(2_000)), rel=1e-12)


def test_msprt_bound_is_finite_at_n_equals_zero():
    """The 1e-12 floor on r keeps the bound finite rather than NaN or inf."""
    value = float(peeking.msprt_bound(0))
    assert math.isfinite(value)
    assert value > 1e5      # astronomically demanding, as it should be at n=0


# ---------------------------------------------------------------------------
# obrien_fleming_bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_looks", [2, 3, 5, 10, 20])
def test_obrien_fleming_bounds_are_strictly_decreasing(n_looks):
    """Conservative early, relaxing to nominal at the end: z_final / sqrt(t)."""
    bounds = peeking.obrien_fleming_bounds(n_looks)
    assert len(bounds) == n_looks
    assert np.all(np.diff(bounds) < 0)


@pytest.mark.parametrize("n_looks", [1, 2, 3, 5, 10, 20])
def test_obrien_fleming_final_look_equals_the_fixed_sample_z(n_looks):
    """At t = 1 the boundary is exactly the ordinary two-sided 5% threshold."""
    bounds = peeking.obrien_fleming_bounds(n_looks)
    assert float(bounds[-1]) == pytest.approx(Z_ALPHA_TWO_SIDED_05, rel=1e-12)
    assert float(bounds[-1]) == pytest.approx(1.959964, abs=1e-6)


def test_obrien_fleming_first_look_is_demanding():
    """bounds[0] = z / sqrt(1/k) = z * sqrt(k).

    With 5 looks: 1.959964 * sqrt(5) = 4.382613 -- stop early only for
    something overwhelming.
    """
    bounds = peeking.obrien_fleming_bounds(5)
    assert float(bounds[0]) == pytest.approx(Z_ALPHA_TWO_SIDED_05 * math.sqrt(5),
                                             rel=1e-12)
    assert float(bounds[0]) == pytest.approx(4.382613, abs=1e-6)


def test_obrien_fleming_with_one_look_is_just_the_fixed_test():
    bounds = peeking.obrien_fleming_bounds(1)
    assert bounds.shape == (1,)
    assert float(bounds[0]) == pytest.approx(Z_ALPHA_TWO_SIDED_05, rel=1e-12)


def test_obrien_fleming_is_uniformly_at_least_as_strict_as_the_fixed_threshold():
    """Every bound is >= 1.96, so the boundary can only ever be conservative."""
    for n_looks in (1, 2, 5, 10, 50):
        assert np.all(peeking.obrien_fleming_bounds(n_looks)
                      >= Z_ALPHA_TWO_SIDED_05 - 1e-12)


def test_obrien_fleming_scales_with_alpha():
    at_05 = peeking.obrien_fleming_bounds(5, alpha=0.05)
    at_01 = peeking.obrien_fleming_bounds(5, alpha=0.01)
    assert np.all(at_01 > at_05)
    # Both are the same shape 1/sqrt(t), so the ratio is constant across looks.
    ratios = at_01 / at_05
    assert np.allclose(ratios, ratios[0], rtol=1e-12)


def test_obrien_fleming_is_stricter_than_naive_peeking_at_every_look_but_the_last():
    """The whole point: the naive rule uses 1.96 at every look, this does not."""
    bounds = peeking.obrien_fleming_bounds(10)
    assert np.all(bounds[:-1] > Z_ALPHA_TWO_SIDED_05)
    assert float(bounds[-1]) == pytest.approx(Z_ALPHA_TWO_SIDED_05, rel=1e-12)


# ---------------------------------------------------------------------------
# PeekingResult
# ---------------------------------------------------------------------------

def test_peeking_result_inflation_is_the_ratio_to_nominal():
    """18.5% observed against a nominal 5% is a 3.7x inflation."""
    result = peeking.PeekingResult(n_looks=10, false_positive_rate=0.185,
                                   nominal_alpha=0.05)
    assert result.inflation == pytest.approx(3.7, rel=1e-12)


# ---------------------------------------------------------------------------
# Exact, deterministic relationships between the stopping rules
# ---------------------------------------------------------------------------

def test_power_cost_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="nonsense"):
        peeking.power_cost("nonsense", n_max=500, trials=2)


def test_sequential_rules_dominate_the_fixed_test_by_construction():
    """A logical containment, not a statistical tendency.

    power_cost re-seeds from the same seed for every method, so each method
    sees byte-identical data. The final look of both the naive and the
    O'Brien-Fleming grids is n_max with a bound of 1.96 (OBF) or 1.96 (naive),
    exactly the fixed test -- so both reject on a superset of the trials the
    fixed test rejects. Their power can never be lower. Likewise the naive
    bounds are elementwise <= the OBF bounds on the same look grid, so naive
    dominates OBF.
    """
    kw = dict(true_lift=0.15, n_max=4000, baseline=0.10, n_looks=10, trials=300)
    fixed = peeking.power_cost("fixed", **kw)
    obf = peeking.power_cost("obrien_fleming", **kw)
    naive = peeking.power_cost("naive_peeking", **kw)

    assert obf >= fixed
    assert naive >= obf
    # And the gap is real, not a tie -- peeking does buy detections.
    assert naive > fixed


@pytest.mark.slow
def test_msprt_gives_up_power_relative_to_the_fixed_test():
    """The documented cost of always-valid inference: a much wider threshold."""
    kw = dict(true_lift=0.15, n_max=4000, baseline=0.10, trials=300)
    fixed = peeking.power_cost("fixed", **kw)
    msprt = peeking.power_cost("msprt", **kw)
    assert msprt < fixed


# ---------------------------------------------------------------------------
# Simulated error rates. Small n_max and trial counts keep these fast; they
# are seeded, so the numbers below are deterministic.
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_a_single_look_has_the_nominal_false_positive_rate():
    """One look is just the fixed test, so the rate must sit at alpha.

    600 trials -> SE = sqrt(.05*.95/600) = 0.0089, so 0.025 is ~2.8 SE.
    """
    result = peeking.false_positive_rate(1, n_max=4000, baseline=0.10, trials=600)
    assert result.false_positive_rate == pytest.approx(0.05, abs=0.025)
    assert result.nominal_alpha == 0.05
    assert result.inflation == pytest.approx(1.0, abs=0.5)


@pytest.mark.slow
def test_peeking_inflates_the_false_positive_rate_and_obrien_fleming_fixes_it():
    """The headline claim of the module, measured under a true null.

    At n_max=4000 with 600 trials the measured rates are 0.050 (one look),
    0.205 (ten looks) and 0.067 (ten looks under the boundary). The assertions
    are on the relationships rather than the exact levels, which move with
    n_max.
    """
    one = peeking.false_positive_rate(1, n_max=4000, baseline=0.10, trials=600)
    ten = peeking.false_positive_rate(10, n_max=4000, baseline=0.10, trials=600)
    guarded = peeking.alpha_spending_fpr(10, n_max=4000, baseline=0.10, trials=600)

    # Peeking ten times at least doubles the error rate.
    assert ten.false_positive_rate > 2 * one.false_positive_rate
    assert ten.inflation > 2.0
    # The boundary claws most of that back.
    assert guarded.false_positive_rate < ten.false_positive_rate / 2
    # It does not claw all of it back -- the z/sqrt(t) approximation is not
    # exactly calibrated, which is why the README reports 6.2% rather than 5%.
    assert 0.03 < guarded.false_positive_rate < 0.10


@pytest.mark.slow
def test_more_looks_means_more_false_positives():
    """Monotone in the number of looks, which is the mechanism of the problem."""
    rates = [
        peeking.false_positive_rate(k, n_max=3000, baseline=0.10,
                                    trials=400).false_positive_rate
        for k in (1, 5, 20)
    ]
    assert rates[0] < rates[1] < rates[2]
    assert rates[2] > 0.10


@pytest.mark.slow
def test_msprt_controls_the_error_rate_under_continuous_monitoring():
    """60 checks, and the false positive rate stays at or under nominal."""
    result = peeking.msprt_fpr(n_max=4000, baseline=0.10, checks=60, trials=600)
    assert result.false_positive_rate <= 0.05
    assert result.n_looks == 60
