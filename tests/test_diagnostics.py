"""Tests for src/diagnostics.py.

check_srm is validated against scipy.stats.chisquare, which is an independent
implementation of the same test rather than a restatement of this one. The
Simpson's paradox checks run on exact, hand-built conversion tables (see
conftest.py) so every expected rate is a rational number written down in
advance, not measured from a random draw.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import conversion_frame
from scipy import stats

import diagnostics


# ---------------------------------------------------------------------------
# check_srm against scipy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("counts", [
    {"control": 500_123, "treatment": 499_877},
    {"control": 5_040_000, "treatment": 4_960_000},
    {"control": 10_080, "treatment": 9_920},
    {"control": 50, "treatment": 50},
    {"a": 100, "b": 100, "c": 100},
    {"a": 120, "b": 90, "c": 90},
    {"a": 1000, "b": 1010, "c": 990, "d": 1000},
])
def test_check_srm_matches_scipy_chisquare(counts):
    """Same statistic, same p-value, same degrees of freedom as scipy.

    With no expected_ratio the split is assumed uniform, which is exactly
    scipy.stats.chisquare's default.
    """
    result = diagnostics.check_srm(counts)
    reference = stats.chisquare(f_obs=list(counts.values()))

    assert result.chi2 == pytest.approx(float(reference.statistic), rel=1e-12)
    assert result.p_value == pytest.approx(float(reference.pvalue), rel=1e-12)


def test_check_srm_with_an_uneven_intended_split_matches_scipy():
    """A 90/10 holdout: 850/150 observed against 900/100 expected.

    chi2 = 50^2/900 + 50^2/100 = 2.7778 + 25 = 27.7778 on 1 df.
    """
    result = diagnostics.check_srm({"control": 850, "treatment": 150},
                                   expected_ratio={"control": 0.9, "treatment": 0.1})
    reference = stats.chisquare(f_obs=[850, 150], f_exp=[900, 100])

    assert result.chi2 == pytest.approx(27.77777777777778, rel=1e-12)
    assert result.chi2 == pytest.approx(float(reference.statistic), rel=1e-12)
    assert result.p_value == pytest.approx(float(reference.pvalue), rel=1e-12)
    assert result.expected == {"control": 900.0, "treatment": 100.0}


def test_expected_ratio_weights_do_not_have_to_be_normalised():
    """{9, 1} and {0.9, 0.1} describe the same split."""
    a = diagnostics.check_srm({"control": 850, "treatment": 150},
                              expected_ratio={"control": 9, "treatment": 1})
    b = diagnostics.check_srm({"control": 850, "treatment": 150},
                              expected_ratio={"control": 0.9, "treatment": 0.1})
    assert a.chi2 == pytest.approx(b.chi2, rel=1e-12)


def test_check_srm_hand_computed_chi_square():
    """The README's headline SRM: 5,040,000 vs 4,960,000 on a 50/50 split.

    expected = 5,000,000 each; deviation 40,000 in each cell.
    chi2 = 2 * (40,000^2 / 5,000,000) = 2 * 320 = 640 exactly.
    """
    result = diagnostics.check_srm({"control": 5_040_000, "treatment": 4_960_000})
    assert result.chi2 == pytest.approx(640.0, rel=1e-12)
    assert result.p_value < 1e-140
    assert result.mismatch is True


def test_srm_sensitivity_scales_linearly_with_traffic():
    """The same 0.4% skew is catastrophic at 10M and invisible at 20k.

    chi2 is linear in n for a fixed proportional imbalance, so scaling the
    counts by 500 must scale chi2 by exactly 500: 1.28 * 500 = 640.
    """
    small = diagnostics.check_srm({"control": 10_080, "treatment": 9_920})
    large = diagnostics.check_srm({"control": 5_040_000, "treatment": 4_960_000})

    assert small.chi2 == pytest.approx(1.28, rel=1e-12)
    assert large.chi2 == pytest.approx(500 * small.chi2, rel=1e-12)
    assert small.mismatch is False
    assert large.mismatch is True


def test_a_perfectly_balanced_split_has_zero_chi_square():
    result = diagnostics.check_srm({"control": 24_000, "treatment": 24_000})
    assert result.chi2 == 0.0
    assert result.p_value == pytest.approx(1.0, rel=1e-12)
    assert result.mismatch is False


def test_the_strict_default_threshold_is_what_makes_the_alert_usable():
    """A 0.001 threshold, not 0.05.

    The 3-arm case {120, 90, 90} has p = 0.0498: it would fire at the
    conventional 0.05 and stays quiet at the module's default, which is the
    documented design decision.
    """
    counts = {"a": 120, "b": 90, "c": 90}
    default = diagnostics.check_srm(counts)
    conventional = diagnostics.check_srm(counts, threshold=0.05)

    assert default.threshold == 0.001
    assert default.p_value == pytest.approx(0.0497870684, abs=1e-9)
    assert default.mismatch is False
    assert conventional.mismatch is True


def test_srm_string_renders_the_verdict():
    healthy = str(diagnostics.check_srm({"control": 500_123, "treatment": 499_877}))
    broken = str(diagnostics.check_srm({"control": 5_040_000, "treatment": 4_960_000}))
    assert "ratio consistent" in healthy
    assert "SAMPLE RATIO MISMATCH" in broken


# ---------------------------------------------------------------------------
# check_simpson
# ---------------------------------------------------------------------------

def test_check_simpson_detects_the_constructed_reversal(simpson_reversal):
    """Treatment wins in both segments and loses by 68.9% overall.

    A: 300/1000 = 0.30 -> 35/100  = 0.35, lift +1/6  = 0.1666667
    B:   5/100  = 0.05 -> 60/1000 = 0.06, lift +1/5  = 0.2
    Pooled: 305/1100 = 0.2772727 -> 95/1100 = 0.0863636
            lift = 95/305 - 1 = -42/61 = -0.6885246
    """
    result = diagnostics.check_simpson(simpson_reversal, segment="segment",
                                       assignment="assignment", outcome="converted")

    assert result.reversed_ is True
    assert result.overall_control == pytest.approx(305 / 1100, rel=1e-12)
    assert result.overall_treatment == pytest.approx(95 / 1100, rel=1e-12)
    assert result.overall_lift == pytest.approx(-42 / 61, rel=1e-12)
    assert result.overall_lift < 0

    seg = result.by_segment
    assert list(seg.index) == ["A", "B"]
    assert seg.loc["A", "control_rate"] == pytest.approx(0.30, rel=1e-12)
    assert seg.loc["A", "treatment_rate"] == pytest.approx(0.35, rel=1e-12)
    assert seg.loc["A", "lift"] == pytest.approx(1 / 6, rel=1e-12)
    assert seg.loc["B", "lift"] == pytest.approx(0.20, rel=1e-12)
    # Every segment moves the opposite way to the pooled number.
    assert (seg["lift"] > 0).all()


def test_check_simpson_reports_the_allocation_that_causes_the_reversal(
        simpson_reversal):
    """The mechanism is mix, so the per-segment n's are part of the evidence."""
    seg = diagnostics.check_simpson(simpson_reversal, segment="segment",
                                    assignment="assignment",
                                    outcome="converted").by_segment
    assert seg.loc["A", "control_n"] == 1000
    assert seg.loc["A", "treatment_n"] == 100
    assert seg.loc["B", "control_n"] == 100
    assert seg.loc["B", "treatment_n"] == 1000
    # Totals are balanced even though every segment is not.
    assert seg["control_n"].sum() == seg["treatment_n"].sum() == 1100


def test_no_reversal_flagged_when_the_allocation_is_balanced(simpson_consistent):
    """Identical segment rates, balanced mix: the pooled result now agrees.

    control 350/2000 = 0.175, treatment 410/2000 = 0.205, lift +6/35.
    """
    result = diagnostics.check_simpson(simpson_consistent, segment="segment",
                                       assignment="assignment", outcome="converted")
    assert result.reversed_ is False
    assert result.overall_lift == pytest.approx(6 / 35, rel=1e-12)
    assert (result.by_segment["lift"] > 0).all()


def test_no_reversal_flagged_when_the_segments_disagree_with_each_other(
        simpson_segments_disagree):
    """A reversal requires unanimity among segments; this case has none.

    A lift +1/6, B lift -1/5, pooled 590/600 - 1 = -1/60. The pooled direction
    matches B and opposes A, so nothing is contradicted unanimously.
    """
    result = diagnostics.check_simpson(simpson_segments_disagree, segment="segment",
                                       assignment="assignment", outcome="converted")
    assert result.reversed_ is False
    assert result.overall_lift == pytest.approx(-1 / 60, rel=1e-12)
    assert result.by_segment.loc["A", "lift"] > 0
    assert result.by_segment.loc["B", "lift"] < 0


def test_reversal_is_detected_in_the_other_direction_too():
    """The mirror image: treatment loses in every segment and wins overall.

    Treatment is now over-allocated to the HIGH-converting segment.

    A (high): control  30/100  = 0.30 -> treatment 250/1000 = 0.25, lift -1/6
    B (low) : control  50/1000 = 0.05 -> treatment   4/100  = 0.04, lift -1/5
    Pooled  : control  80/1100 = 0.0727273
              treatment 254/1100 = 0.2309091
              lift = 254/80 - 1 = +2.175

    Guards against a `reversed_` rule that only fires on negative pooled lifts.
    """
    frame = conversion_frame([
        ("A", 0, 100, 30),
        ("A", 1, 1000, 250),
        ("B", 0, 1000, 50),
        ("B", 1, 100, 4),
    ])
    result = diagnostics.check_simpson(frame, segment="segment",
                                       assignment="assignment", outcome="converted")

    assert result.reversed_ is True
    assert result.overall_lift == pytest.approx(2.175, rel=1e-12)
    assert result.by_segment.loc["A", "lift"] == pytest.approx(-1 / 6, rel=1e-12)
    assert result.by_segment.loc["B", "lift"] == pytest.approx(-0.20, rel=1e-12)
    assert (result.by_segment["lift"] < 0).all()


def test_a_zero_overall_lift_is_never_reported_as_a_reversal():
    """sign(0) is 0, so there is no direction for the segments to contradict."""
    frame = conversion_frame([
        ("A", 0, 1000, 300), ("A", 1, 1000, 350),
        ("B", 0, 1000, 300), ("B", 1, 1000, 250),
    ])
    result = diagnostics.check_simpson(frame, segment="segment",
                                       assignment="assignment", outcome="converted")
    assert result.overall_lift == pytest.approx(0.0, abs=1e-12)
    assert result.reversed_ is False


def test_simpson_string_states_whether_the_segment_view_reverses(simpson_reversal,
                                                                 simpson_consistent):
    assert "reverses" in str(diagnostics.check_simpson(
        simpson_reversal, segment="segment", assignment="assignment",
        outcome="converted"))
    assert "holds" in str(diagnostics.check_simpson(
        simpson_consistent, segment="segment", assignment="assignment",
        outcome="converted"))


# ---------------------------------------------------------------------------
# The shipped simulate_simpson fixture, and the finding it supports
# ---------------------------------------------------------------------------

def test_simulate_simpson_produces_the_documented_reversal():
    """The seeded generator must still reproduce the README's numbers.

    Allocation is fixed by construction (18k/6k desktop, 6k/18k mobile); only
    the conversions are random, and the seed is fixed at 20260803.
    """
    frame = diagnostics.simulate_simpson()
    result = diagnostics.check_simpson(frame, segment="segment",
                                       assignment="assignment", outcome="converted")

    assert result.reversed_ is True
    assert result.overall_lift == pytest.approx(-0.4133, abs=0.005)
    assert (result.by_segment["lift"] > 0).all()

    seg = result.by_segment
    assert seg.loc["desktop", "control_n"] == 18_000
    assert seg.loc["desktop", "treatment_n"] == 6_000
    assert seg.loc["mobile", "control_n"] == 6_000
    assert seg.loc["mobile", "treatment_n"] == 18_000

    # Treatment beats control within each segment, by construction.
    assert (seg["treatment_rate"] > seg["control_rate"]).all()

    # Each arm sits within 4.5 binomial standard errors of its specified rate.
    # The tolerance is derived from the arm size rather than pinned to the
    # realised digits, so the test does not depend on NumPy preserving its
    # Generator stream across versions. Worth noting: at the default seed the
    # desktop treatment arm draws 0.2402 against a specified 0.220, a +3.8
    # sigma excursion -- which is why the allowance is 4.5 SE and not 3. The
    # generator is unbiased; see the across-seeds test below.
    for (segment, assignment_value), (n, target) in {
        ("desktop", "control"): (18_000, 0.200),
        ("desktop", "treatment"): (6_000, 0.220),
        ("mobile", "control"): (6_000, 0.040),
        ("mobile", "treatment"): (18_000, 0.048),
    }.items():
        tolerance = 4.5 * np.sqrt(target * (1 - target) / n)
        observed = seg.loc[segment, f"{assignment_value}_rate"]
        assert observed == pytest.approx(target, abs=tolerance), (segment,
                                                                  assignment_value)


def test_simulate_simpson_rates_are_unbiased_across_seeds():
    """Averaging over seeds recovers the specified conversion rates.

    Confirms the +3.8 sigma desktop treatment arm at the default seed is a
    draw and not a mis-parameterised generator. The tolerance is derived
    rather than guessed: for an arm of size n at rate p, the mean over S seeds
    has standard error sqrt(p*(1-p)/n/S), and the assertion allows 4 of them.
    """
    n_seeds = 40
    # (segment, assignment) -> (arm size, specified rate)
    arms = {
        ("desktop", 0): (18_000, 0.200),
        ("desktop", 1): (6_000, 0.220),
        ("mobile", 0): (6_000, 0.040),
        ("mobile", 1): (18_000, 0.048),
    }
    observed = {key: [] for key in arms}

    for seed in range(n_seeds):
        frame = diagnostics.simulate_simpson(seed=seed)
        grouped = frame.groupby(["segment", "assignment"])["converted"].mean()
        for key in arms:
            observed[key].append(grouped.loc[key])

    for key, (n, target) in arms.items():
        tolerance = 4 * np.sqrt(target * (1 - target) / n / n_seeds)
        assert float(np.mean(observed[key])) == pytest.approx(
            target, abs=tolerance), key


def test_simulate_simpson_is_deterministic():
    a = diagnostics.simulate_simpson()
    b = diagnostics.simulate_simpson()
    c = diagnostics.simulate_simpson(seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert not a["converted"].equals(c["converted"])


def test_a_global_srm_check_passes_while_every_segment_fails():
    """The repository's central finding, asserted rather than narrated.

    The imbalance cancels exactly in the totals (24,000 vs 24,000), so a
    global SRM check waves the experiment through; each segment is 18,000 vs
    6,000, which is a chi2 of 6,000 on 1 df. Run SRM per segment.
    """
    frame = diagnostics.simulate_simpson()

    overall = diagnostics.check_srm(
        frame["assignment"].value_counts().rename({0: "control", 1: "treatment"})
        .to_dict())
    assert overall.chi2 == 0.0
    assert overall.p_value == pytest.approx(1.0, rel=1e-12)
    assert overall.mismatch is False

    for name, part in frame.groupby("segment"):
        counts = (part["assignment"].value_counts()
                  .rename({0: "control", 1: "treatment"}).to_dict())
        per_segment = diagnostics.check_srm(counts)
        # (18000-12000)^2/12000 * 2 = 3000 * 2 = 6000
        assert per_segment.chi2 == pytest.approx(6000.0, rel=1e-12), name
        assert per_segment.mismatch is True, name


def test_the_srm_that_causes_the_reversal_is_invisible_in_the_totals(
        simpson_reversal):
    """Same finding on the exact hand-built fixture, with no randomness at all."""
    overall = diagnostics.check_srm(
        simpson_reversal["assignment"].value_counts()
        .rename({0: "control", 1: "treatment"}).to_dict())
    assert overall.chi2 == 0.0            # 1100 vs 1100

    segment_a = simpson_reversal[simpson_reversal["segment"] == "A"]
    per_segment = diagnostics.check_srm(
        segment_a["assignment"].value_counts()
        .rename({0: "control", 1: "treatment"}).to_dict())
    # 1000 vs 100, expected 550 each: 2 * 450^2/550 = 736.3636
    assert per_segment.chi2 == pytest.approx(2 * 450 ** 2 / 550, rel=1e-12)
    assert per_segment.mismatch is True


def test_check_simpson_handles_more_than_two_segments():
    frame = conversion_frame([
        ("A", 0, 1000, 300), ("A", 1, 1000, 330),
        ("B", 0, 1000, 200), ("B", 1, 1000, 220),
        ("C", 0, 1000, 100), ("C", 1, 1000, 110),
    ])
    result = diagnostics.check_simpson(frame, segment="segment",
                                       assignment="assignment", outcome="converted")
    assert len(result.by_segment) == 3
    assert np.allclose(result.by_segment["lift"].to_numpy(), 0.10, rtol=1e-12)
    assert result.overall_lift == pytest.approx(0.10, rel=1e-12)
    assert result.reversed_ is False
