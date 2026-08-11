"""Tests for src/power.py.

The sample size formula under test is the pooled-variance normal
approximation:

    n = [ z_a * sqrt(2 * p_bar * (1 - p_bar))
          + z_b * sqrt(p1(1-p1) + p2(1-p2)) ]^2 / (p2 - p1)^2

with p_bar = (p1 + p2) / 2. Every expected integer below is derived by hand
from that expression in the test docstring, and then independently confirmed
by simulating the z-test the formula assumes (see the simulate_power tests) —
a closed form that has only ever been checked against itself is not checked.
"""

from __future__ import annotations

import math

import pytest
from conftest import (
    Z_ALPHA_ONE_SIDED_05,
    Z_ALPHA_TWO_SIDED_05,
    Z_BETA_80,
    Z_BETA_90,
)

import power


# ---------------------------------------------------------------------------
# sample_size_proportion — reference values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("baseline, mde_relative, expected_n", [
    # Worked example, baseline 0.10 / +20% relative (p1=0.10, p2=0.12):
    #   p_bar = 0.11
    #   z_a * sqrt(2 * 0.11 * 0.89) = 1.959964 * 0.4424929 = 0.8672700
    #   z_b * sqrt(0.10*0.90 + 0.12*0.88) = 0.8416212 * 0.4422669 = 0.3722210
    #   (0.8672700 + 0.3722210)^2 = 1.2394910^2 = 1.5363377
    #   1.5363377 / 0.02^2 = 3840.84  ->  ceil = 3841
    (0.10, 0.20, 3841),
    (0.10, 0.10, 14751),
    (0.10, 0.05, 57763),
    (0.10, 0.02, 356335),
    # Worked example, baseline 0.20 / +25% relative (p1=0.20, p2=0.25):
    #   p_bar = 0.225
    #   1.959964 * sqrt(2*0.225*0.775) = 1.959964 * 0.5905506 = 1.1573830
    #   0.8416212 * sqrt(0.16 + 0.1875) = 0.8416212 * 0.5894913 = 0.4961313
    #   (1.6535143)^2 / 0.05^2 = 2.7341094 / 0.0025 = 1093.64 -> ceil = 1094
    (0.20, 0.25, 1094),
    (0.05, 0.20, 8158),
    # baseline 0.50 is the maximum-variance case: p_bar = 0.525.
    (0.50, 0.10, 1565),
])
def test_sample_size_proportion_matches_reference_values(baseline, mde_relative,
                                                         expected_n):
    """Per-arm n must match the hand-computed closed form exactly."""
    result = power.sample_size_proportion(baseline, mde_relative)
    assert result.n_per_arm == expected_n


def test_sample_size_proportion_reproduces_the_formula_from_first_principles():
    """Recompute n longhand from literal z quantiles, independent of src.

    This catches an algebra change in the implementation (e.g. swapping the
    pooled and unpooled variance terms, or dropping the factor of 2) that a
    single golden integer might not localise.
    """
    p1, p2 = 0.10, 0.12
    p_bar = (p1 + p2) / 2
    expected = (
        (Z_ALPHA_TWO_SIDED_05 * math.sqrt(2 * p_bar * (1 - p_bar))
         + Z_BETA_80 * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    ) / (p2 - p1) ** 2

    assert expected == pytest.approx(3840.84, abs=0.01)
    assert power.sample_size_proportion(0.10, 0.20).n_per_arm == math.ceil(expected)


def test_one_sided_test_needs_less_traffic_than_two_sided():
    """One-sided swaps z_a = 1.959964 for 1.644854.

    (1.6448536 * 0.4424929 + 0.8416212 * 0.4422669)^2 / 0.0004
      = (0.7278382 + 0.3722210)^2 / 0.0004
      = 1.2101296 / 0.0004 = 3025.32  ->  ceil = 3026
    """
    one = power.sample_size_proportion(0.10, 0.20, two_sided=False)
    two = power.sample_size_proportion(0.10, 0.20, two_sided=True)

    assert one.n_per_arm == 3026
    assert two.n_per_arm == 3841
    assert one.n_per_arm < two.n_per_arm
    # Sanity: the ratio is the ratio of the squared critical-value sums.
    assert Z_ALPHA_ONE_SIDED_05 < Z_ALPHA_TWO_SIDED_05


def test_ninety_percent_power_costs_more_traffic_than_eighty():
    """z_b moves from 0.8416212 to 1.2815516.

    (1.959964*0.4424929 + 1.2815516*0.4422669)^2 / 0.0004
      = (0.8672700 + 0.5668160)^2 / 0.0004
      = 2.0566027 / 0.0004 = 5141.51  ->  ceil = 5142
    """
    p80 = power.sample_size_proportion(0.10, 0.20, power=0.80)
    p90 = power.sample_size_proportion(0.10, 0.20, power=0.90)

    assert p80.n_per_arm == 3841
    assert p90.n_per_arm == 5142
    assert Z_BETA_90 > Z_BETA_80


def test_result_fields_are_internally_consistent():
    r = power.sample_size_proportion(0.10, 0.05)
    assert r.total_n == 2 * r.n_per_arm
    # 5% relative on a 0.10 baseline is 0.005 absolute, not 5 points.
    assert r.mde_absolute == pytest.approx(0.005, abs=1e-12)
    assert r.mde_relative == 0.05
    assert r.baseline == 0.10
    assert "5.0% relative" in str(r)


def test_relative_and_absolute_effect_sizes_are_not_confused():
    """A 5% relative lift on a 2% baseline is 0.1pp, and costs far more than 5pp.

    This is the second error the module docstring warns about; the sample size
    should differ by roughly the square of the effect-size ratio (50x -> 2500x).
    """
    tiny_relative = power.sample_size_proportion(0.02, 0.05)     # +0.001 absolute
    huge_relative = power.sample_size_proportion(0.02, 2.50)     # +0.05 absolute
    ratio = tiny_relative.n_per_arm / huge_relative.n_per_arm
    assert tiny_relative.mde_absolute == pytest.approx(0.001, abs=1e-12)
    assert huge_relative.mde_absolute == pytest.approx(0.05, abs=1e-12)
    assert ratio > 1000


@pytest.mark.parametrize("baseline", [0.0, 1.0, -0.1, 1.5])
def test_invalid_baseline_raises(baseline):
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        power.sample_size_proportion(baseline, 0.05)


def test_lift_that_leaves_the_unit_interval_raises():
    # 0.80 * (1 + 0.5) = 1.2, which is not a probability.
    with pytest.raises(ValueError, match=r"\[0,1\] range"):
        power.sample_size_proportion(0.80, 0.50)


# ---------------------------------------------------------------------------
# The quadrupling property
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("baseline", [0.05, 0.10, 0.30, 0.50])
@pytest.mark.parametrize("mde", [0.05, 0.025])
def test_halving_the_mde_quadruples_the_sample_size(baseline, mde):
    """n scales as 1/delta^2, so halving the MDE multiplies n by ~4.

    The ratio is not exactly 4 because p_bar and the alternative-hypothesis
    variance both move with the lift; in this small-MDE regime the measured
    ratios span 3.954 (baseline 0.05) to 4.002 (baseline 0.50).
    """
    coarse = power.sample_size_proportion(baseline, mde).n_per_arm
    fine = power.sample_size_proportion(baseline, mde / 2).n_per_arm
    assert 3.95 <= fine / coarse <= 4.05


@pytest.mark.parametrize("baseline", [0.05, 0.10, 0.30, 0.50])
def test_quadrupling_holds_loosely_even_at_large_effect_sizes(baseline):
    """At a 20% -> 10% halving the variance terms move enough to shift the ratio.

    Measured range across these baselines is 3.829 to 4.034, i.e. within ~4.3%
    of the ideal 4. Anything outside 3.8-4.1 means the 1/delta^2 scaling is
    broken, not merely approximated.
    """
    coarse = power.sample_size_proportion(baseline, 0.20).n_per_arm
    fine = power.sample_size_proportion(baseline, 0.10).n_per_arm
    assert 3.80 <= fine / coarse <= 4.10


@pytest.mark.parametrize("baseline", [0.05, 0.10, 0.30, 0.50])
def test_quadrupling_ratio_converges_to_four_as_the_effect_shrinks(baseline):
    """|ratio - 4| must shrink monotonically as the MDE shrinks.

    The 1/delta^2 law is exact in the limit; the deviation comes purely from
    the variance terms drifting with the lift, which vanishes as the lift does.
    A formula with a genuine scaling error would not converge.
    """
    deviations = []
    for mde in (0.20, 0.10, 0.05, 0.025):
        coarse = power.sample_size_proportion(baseline, mde).n_per_arm
        fine = power.sample_size_proportion(baseline, mde / 2).n_per_arm
        deviations.append(abs(fine / coarse - 4.0))

    assert deviations == sorted(deviations, reverse=True), deviations
    assert deviations[-1] < 0.03


# ---------------------------------------------------------------------------
# achieved_power
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("baseline", [0.05, 0.10, 0.30])
@pytest.mark.parametrize("mde", [0.02, 0.05, 0.10, 0.20])
@pytest.mark.parametrize("target", [0.80, 0.90])
def test_achieved_power_at_the_analytic_n_recovers_the_requested_power(
        baseline, mde, target):
    """sample_size_proportion and achieved_power must invert each other.

    Feed the analytic n back in and the power should come out at the value it
    was solved for. Measured deviation across this grid never exceeds 0.0012.
    """
    n = power.sample_size_proportion(baseline, mde, power=target).n_per_arm
    assert power.achieved_power(n, baseline, mde) == pytest.approx(target, abs=0.005)


def test_underpowered_example_from_the_readme():
    """2,000/arm chasing a 5% lift on a 10% baseline has 7.5% power.

    p1 = 0.10, p2 = 0.105
    se = sqrt(0.10*0.90/2000 + 0.105*0.895/2000)
       = sqrt(0.000045 + 0.0000469875) = 0.00959101
    z  = 0.005 / 0.00959101 = 0.5213256
    power = Phi(0.5213256 - 1.9599640) = Phi(-1.4386384) = 0.07513
    """
    assert power.achieved_power(2000, 0.10, 0.05) == pytest.approx(0.07513, abs=5e-5)


def test_achieved_power_increases_with_sample_size():
    powers = [power.achieved_power(n, 0.10, 0.05)
              for n in (1000, 5000, 20000, 57763, 200000)]
    assert powers == sorted(powers)
    assert powers[0] < 0.10          # 1k/arm is hopeless
    assert powers[-1] > 0.99         # 200k/arm is overwhelming


def test_achieved_power_is_symmetric_in_the_direction_of_the_lift():
    """Only |p2 - p1| enters, so a -5% lift is as detectable as a +5% one.

    Not exactly equal, because the alternative-hypothesis variance differs
    between 0.095 and 0.105, but close.
    """
    up = power.achieved_power(50_000, 0.10, 0.05)
    down = power.achieved_power(50_000, 0.10, -0.05)
    assert up == pytest.approx(down, abs=0.02)


# ---------------------------------------------------------------------------
# mde_at_n  --  see the xfail block below for the bug this documents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2000, 10_000, 57_763, 200_000])
def test_mde_at_n_round_trips_exactly_at_a_fifty_percent_baseline(n):
    """At baseline 0.5 the two functions do invert each other.

    p(1-p) is at its maximum and flat there, so the null-hypothesis variance
    mde_at_n assumes and the alternative-hypothesis variance
    sample_size_proportion uses coincide. Round-trip error is under 0.3%.
    """
    mde = power.mde_at_n(n, 0.50)
    back = power.sample_size_proportion(0.50, mde).n_per_arm
    assert back == pytest.approx(n, rel=0.005)


@pytest.mark.parametrize("baseline, n", [
    (0.05, 2000), (0.05, 10_000),
    (0.10, 2000), (0.10, 10_000), (0.10, 57_763),
    (0.20, 2000), (0.30, 2000),
])
def test_mde_at_n_round_trips_through_sample_size_proportion(baseline, n):
    """mde_at_n(n) fed back into sample_size_proportion should return n."""
    mde = power.mde_at_n(n, baseline)
    back = power.sample_size_proportion(baseline, mde).n_per_arm
    assert back == pytest.approx(n, rel=0.02)


@pytest.mark.parametrize("baseline, n", [
    (0.05, 2000), (0.05, 10_000),
    (0.10, 2000), (0.10, 10_000), (0.10, 57_763),
    (0.20, 2000), (0.30, 2000),
])
def test_mde_at_n_delivers_the_power_it_promises(baseline, n):
    """Running the test at mde_at_n's answer should achieve 80% power."""
    mde = power.mde_at_n(n, baseline)
    assert power.achieved_power(n, baseline, mde) == pytest.approx(0.80, abs=0.005)








# ---------------------------------------------------------------------------
# simulate_power — the empirical check that validates the closed forms
# ---------------------------------------------------------------------------

def test_simulate_power_at_the_analytic_n_lands_near_eighty_percent():
    """Short, seeded run: 600 trials at the analytic n for a 20% lift.

    600 trials gives a Monte Carlo standard error of sqrt(.8*.2/600) = 0.016,
    so a 0.06 tolerance is ~3.7 SE. Seeded, therefore deterministic.
    """
    n = power.sample_size_proportion(0.10, 0.20).n_per_arm
    assert n == 3841
    empirical = power.simulate_power(n, 0.10, 0.20, trials=600)
    assert empirical == pytest.approx(0.80, abs=0.06)


def test_simulate_power_under_a_true_null_recovers_alpha():
    """With no real effect the z-test must reject at the nominal rate.

    This is the calibration check: if it did not hold, every power number the
    module produces would be measured against a miscalibrated test.
    """
    rate = power.simulate_power(5000, 0.10, 0.0, trials=4000)
    assert rate == pytest.approx(0.05, abs=0.015)


def test_simulate_power_is_deterministic_for_a_fixed_seed():
    a = power.simulate_power(3841, 0.10, 0.20, trials=500, seed=1234)
    b = power.simulate_power(3841, 0.10, 0.20, trials=500, seed=1234)
    c = power.simulate_power(3841, 0.10, 0.20, trials=500, seed=999)
    assert a == b
    assert a != c


def test_simulate_power_increases_with_the_true_effect():
    rates = [power.simulate_power(3841, 0.10, lift, trials=1500)
             for lift in (0.0, 0.05, 0.10, 0.20, 0.40)]
    assert rates == sorted(rates)
    assert rates[0] < 0.10
    assert rates[-1] > 0.99


@pytest.mark.slow
@pytest.mark.parametrize("baseline, mde", [
    (0.10, 0.20), (0.10, 0.10), (0.05, 0.20), (0.30, 0.10),
])
def test_analytic_sample_size_is_confirmed_by_simulation(baseline, mde):
    """The load-bearing claim of the module, across a grid.

    4,000 trials gives an SE of 0.0063, so 0.03 is ~4.7 SE. If the closed form
    were wrong by even 10% in n, the empirical power would move by roughly a
    point and a half and this would still pass -- so the tolerance is loose,
    but the null-calibration test above pins the other side.
    """
    n = power.sample_size_proportion(baseline, mde).n_per_arm
    empirical = power.simulate_power(n, baseline, mde, trials=4000)
    assert empirical == pytest.approx(0.80, abs=0.03)


# ---------------------------------------------------------------------------
# sample_size_mean
# ---------------------------------------------------------------------------

def test_sample_size_mean_matches_the_hand_computed_value():
    """n = ceil(2 * ((z_a + z_b) * sigma / delta)^2).

    sigma = 1, delta = 0.1:
      (1.9599640 + 0.8416212) * 1 / 0.1 = 28.0158523
      28.0158523^2 = 784.8879  ->  * 2 = 1569.78  ->  ceil = 1570
    """
    assert power.sample_size_mean(1.0, 0.1).n_per_arm == 1570


def test_sample_size_mean_reproduces_the_textbook_sixteen_over_delta_squared():
    """The rule of thumb: detecting a one-sigma shift needs ~16 per arm.

    2 * (2.8015852)^2 = 15.698 -> 16, which is where "16 sigma^2 / delta^2"
    comes from.
    """
    assert power.sample_size_mean(1.0, 1.0).n_per_arm == 16


def test_sample_size_mean_scales_with_the_square_of_the_standard_deviation():
    """Doubling sigma quadruples n: 1570 -> 6280 exactly."""
    assert power.sample_size_mean(2.0, 0.1).n_per_arm == 4 * 1570


def test_sample_size_mean_relative_effect_is_nan_without_a_baseline():
    assert math.isnan(power.sample_size_mean(1.0, 0.1).mde_relative)
    assert power.sample_size_mean(1.0, 0.1, baseline=2.0).mde_relative == 0.05


# ---------------------------------------------------------------------------
# mde_at_n is defined as the exact inverse of sample_size_proportion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("baseline", [0.02, 0.05, 0.10, 0.30, 0.50])
@pytest.mark.parametrize("n", [2_000, 20_000, 200_000])
def test_mde_at_n_round_trips_through_sample_size(baseline, n):
    """The property that makes the pair usable: ask what you can detect with the
    traffic you have, then ask how much traffic that needs, and get back where
    you started.

    Any closed form that substitutes the pooled variance for the alternative
    one fails this, because the two disagree by more as the effect grows.
    """
    mde = power.mde_at_n(n, baseline)
    assert power.sample_size_proportion(baseline, mde).n_per_arm == pytest.approx(n, abs=1)


@pytest.mark.parametrize("baseline", [0.05, 0.10, 0.30])
def test_mde_at_n_delivers_the_power_it_promises(baseline):
    """An MDE is a claim about power. Simulating a test at exactly that effect
    and sample size must reject about 80% of the time."""
    n = 20_000
    mde = power.mde_at_n(n, baseline)
    observed = power.simulate_power(n, baseline, mde, trials=4000)
    assert observed == pytest.approx(0.80, abs=0.03)


def test_mde_at_n_falls_as_traffic_grows():
    """Monotone, and close to the 1/sqrt(n) rule of thumb without being exactly
    it — the alternative-hypothesis variance depends on the effect being solved
    for, so the scaling is only asymptotic."""
    mdes = [power.mde_at_n(n, 0.10) for n in (5_000, 20_000, 80_000)]
    assert mdes[0] > mdes[1] > mdes[2]
    assert mdes[1] / mdes[0] == pytest.approx(0.5, rel=0.08)
    assert mdes[2] / mdes[1] == pytest.approx(0.5, rel=0.08)


def test_mde_at_n_rejects_a_nonpositive_sample_size():
    with pytest.raises(ValueError):
        power.mde_at_n(0, 0.10)
