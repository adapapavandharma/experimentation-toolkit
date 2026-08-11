"""
Sample size and power for A/B tests.

The calculation everybody looks up and half of everybody gets wrong, usually in
one of three ways:

  Using the wrong variance. For a proportion the variance depends on the rate
  itself, so a test on a 2% conversion rate needs vastly more traffic than one
  on 40% for the same *relative* lift. Plugging a fixed variance in gives an
  answer that is confidently too small.

  Confusing absolute and relative effect size. "We want to detect a 5% lift" on
  a 2% baseline means 0.1 percentage points, not 5. The two differ by a factor
  of twenty in effect size and four hundred in sample size.

  Powering for the effect you hope for rather than the smallest effect that
  would change the decision. If a 1% lift would not be worth shipping, do not
  power the test to detect it.

Everything here is verified against simulation in tests/, because a closed-form
sample size that has never been checked against an empirical rejection rate is
a formula, not a result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class PowerResult:
    n_per_arm: int
    total_n: int
    baseline: float
    mde_absolute: float
    mde_relative: float
    alpha: float
    power: float

    def __str__(self) -> str:
        return (f"{self.n_per_arm:,} per arm ({self.total_n:,} total) to detect "
                f"{self.mde_absolute:.4g} absolute "
                f"({self.mde_relative:.1%} relative) on a {self.baseline:.4g} baseline "
                f"at alpha={self.alpha}, power={self.power:.0%}")


def sample_size_proportion(baseline: float, mde_relative: float, *,
                           alpha: float = 0.05, power: float = 0.80,
                           two_sided: bool = True) -> PowerResult:
    """Per-arm sample size for a two-proportion test.

    Uses the pooled-variance normal approximation, which is what every
    calculator in the industry uses and what the z-test you will actually run
    assumes. `mde_relative` is a *relative* lift: 0.05 means "detect a 5%
    improvement on the baseline rate", not five percentage points.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be a proportion strictly between 0 and 1")
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    if not 0 < p2 < 1:
        raise ValueError(f"a {mde_relative:.0%} lift on {baseline} leaves the [0,1] range")

    n = int(math.ceil(_n_exact(baseline, mde_relative, alpha, power, two_sided)))
    return PowerResult(n, 2 * n, baseline, p2 - p1, mde_relative, alpha, power)


def _n_exact(baseline: float, mde_relative: float, alpha: float, power: float,
             two_sided: bool = True) -> float:
    """Per-arm sample size before rounding up.

    Kept separate so `mde_at_n` can invert exactly the same expression.
    Two variances appear, and they are not the same one:

      * under the null the arms share a rate, so the standard error uses the
        pooled p_bar â€” that is what the critical value z_a is measured against
      * under the alternative the arms differ, so the standard error uses the
        two rates separately â€” that is what the test has to detect with power z_b

    Substituting the pooled variance into both terms is the usual shortcut. It
    is close for small effects and drifts as the effect grows, and it stops the
    formula being invertible against itself.
    """
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    z_a = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    return ((z_a * math.sqrt(2 * p_bar * (1 - p_bar))
             + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2


def sample_size_mean(std: float, mde_absolute: float, *, baseline: float = 0.0,
                     alpha: float = 0.05, power: float = 0.80) -> PowerResult:
    """Per-arm sample size for a two-sample difference in means."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    n = int(math.ceil(2 * ((z_a + z_b) * std / mde_absolute) ** 2))
    rel = mde_absolute / baseline if baseline else float("nan")
    return PowerResult(n, 2 * n, baseline, mde_absolute, rel, alpha, power)


def achieved_power(n_per_arm: int, baseline: float, mde_relative: float,
                   alpha: float = 0.05) -> float:
    """Power actually achieved at a given sample size.

    The question to ask *before* declaring a null result. A test that was only
    ever powered to 30% has not shown the feature does nothing; it has shown
    the test could not have detected it either way.
    """
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    se = math.sqrt(p1 * (1 - p1) / n_per_arm + p2 * (1 - p2) / n_per_arm)
    z_a = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(abs(p2 - p1) / se - z_a))


def mde_at_n(n_per_arm: int, baseline: float, *, alpha: float = 0.05,
             power: float = 0.80) -> float:
    """Smallest relative lift detectable with the traffic you actually have.

    This is the exact inverse of `sample_size_proportion`: feeding its result
    back in returns the sample size you started with. That round trip is the
    property worth having, and it is the one a closed-form approximation
    quietly breaks â€” substituting the pooled variance for the alternative one
    gives an MDE whose own sample size is materially different from `n`.

    Solved numerically because `_n_exact` cannot be inverted in closed form:
    the alternative-hypothesis variance depends on the effect being solved for.
    """
    if n_per_arm <= 0:
        raise ValueError("n_per_arm must be positive")

    f = lambda mde: _n_exact(baseline, mde, alpha, power) - n_per_arm  # noqa: E731

    # Bracket the root. n falls monotonically as the effect grows, so walk the
    # upper edge out until the required sample size drops below what we have.
    lo, hi = 1e-9, 1e-3
    limit = (1.0 - baseline) / baseline          # p2 must stay below 1
    while hi < limit and f(hi) > 0:
        hi *= 2
    hi = min(hi, limit * (1 - 1e-9))
    if f(hi) > 0:
        return float("nan")                      # even the largest effect needs more n

    return float(optimize.brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))


def simulate_power(n_per_arm: int, baseline: float, true_relative_lift: float, *,
                   alpha: float = 0.05, trials: int = 4000,
                   seed: int = 20260803) -> float:
    """Empirical power: how often a z-test actually rejects.

    This is the check that makes the closed forms above trustworthy. If the
    analytic sample size is right, feeding it back through here returns
    approximately the power that was requested.
    """
    rng = np.random.default_rng(seed)
    p1 = baseline
    p2 = baseline * (1 + true_relative_lift)
    a = rng.binomial(n_per_arm, p1, trials)
    b = rng.binomial(n_per_arm, p2, trials)

    pa, pb = a / n_per_arm, b / n_per_arm
    pooled = (a + b) / (2 * n_per_arm)
    se = np.sqrt(pooled * (1 - pooled) * 2 / n_per_arm)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pb - pa) / se, 0.0)
    return float((np.abs(z) > stats.norm.ppf(1 - alpha / 2)).mean())

