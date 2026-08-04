"""
The peeking problem, quantified — and two correct ways to stop early.

Every experimentation platform has a dashboard, and every dashboard invites the
same behaviour: watch the p-value, ship when it crosses 0.05. That procedure
does not have a 5% false positive rate. It has whatever rate you get from
taking many correlated looks at a random walk and stopping at the first
excursion, which is far higher and gets worse the more often you look.

This module measures the inflation by simulation under a true null — where any
rejection is by construction a false positive — and then shows two procedures
that keep the promised error rate:

  ALPHA SPENDING (O'Brien-Fleming style). Decide the looks in advance and
  spend the error budget across them, demanding near-certainty early and
  relaxing to the nominal threshold at the end.

  ALWAYS-VALID INFERENCE (mixture sequential probability ratio test). A
  confidence sequence that is valid at every sample size simultaneously, so you
  may look continuously and stop whenever you like. You pay for it in power.

Neither is free. The honest framing is that continuous monitoring costs
something, and the choice is whether to pay it in a wider threshold or in an
inflated false positive rate you did not know you had.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class PeekingResult:
    n_looks: int
    false_positive_rate: float
    nominal_alpha: float

    @property
    def inflation(self) -> float:
        return self.false_positive_rate / self.nominal_alpha


def _z_series(rng: np.random.Generator, n_max: int, baseline: float,
              lift: float, looks: np.ndarray) -> np.ndarray:
    """Z statistic for a two-proportion test evaluated at each look."""
    p_a, p_b = baseline, baseline * (1 + lift)
    a = rng.binomial(1, p_a, n_max)
    b = rng.binomial(1, p_b, n_max)
    ca, cb = np.cumsum(a)[looks - 1], np.cumsum(b)[looks - 1]

    pa, pb = ca / looks, cb / looks
    pooled = (ca + cb) / (2 * looks)
    se = np.sqrt(pooled * (1 - pooled) * 2 / looks)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, (pb - pa) / se, 0.0)


def false_positive_rate(n_looks: int, *, n_max: int = 20_000,
                        baseline: float = 0.10, alpha: float = 0.05,
                        trials: int = 3000, seed: int = 20260803) -> PeekingResult:
    """Simulated false positive rate when stopping at the first significant look.

    The true lift is zero, so every rejection is a false positive and the rate
    is directly measurable rather than argued about.
    """
    rng = np.random.default_rng(seed)
    looks = np.linspace(n_max / n_looks, n_max, n_looks).astype(int)
    crit = stats.norm.ppf(1 - alpha / 2)

    rejections = 0
    for _ in range(trials):
        z = _z_series(rng, n_max, baseline, 0.0, looks)
        if np.any(np.abs(z) > crit):
            rejections += 1
    return PeekingResult(n_looks, rejections / trials, alpha)


def obrien_fleming_bounds(n_looks: int, alpha: float = 0.05) -> np.ndarray:
    """O'Brien-Fleming style critical z values for equally spaced looks.

    The boundary is conservative early and approaches the fixed-sample
    threshold at the final analysis, which matches how people actually want to
    behave: only stop early for something overwhelming.
    """
    t = np.arange(1, n_looks + 1) / n_looks
    z_final = stats.norm.ppf(1 - alpha / 2)
    return z_final / np.sqrt(t)


def alpha_spending_fpr(n_looks: int, *, n_max: int = 20_000,
                       baseline: float = 0.10, alpha: float = 0.05,
                       trials: int = 3000, seed: int = 20260803) -> PeekingResult:
    """False positive rate when the same looks respect an O'Brien-Fleming boundary."""
    rng = np.random.default_rng(seed)
    looks = np.linspace(n_max / n_looks, n_max, n_looks).astype(int)
    bounds = obrien_fleming_bounds(n_looks, alpha)

    rejections = 0
    for _ in range(trials):
        z = _z_series(rng, n_max, baseline, 0.0, looks)
        if np.any(np.abs(z) > bounds):
            rejections += 1
    return PeekingResult(n_looks, rejections / trials, alpha)


def msprt_bound(n: np.ndarray, tau: float = 0.05, alpha: float = 0.05) -> np.ndarray:
    """Always-valid z threshold from a mixture sequential probability ratio test.

    Mixing the alternative over a normal prior with standard deviation `tau`
    gives the likelihood ratio

        L_n = (1 + r)^(-1/2) * exp( z^2 / 2 * r / (1 + r) ),    r = n * tau^2

    and rejecting when L_n > 1/alpha rearranges to the threshold below. The
    bound is valid at every n simultaneously, so the data may be monitored
    continuously without inflating the error rate.

    Note the shape: it does NOT grow without limit. It is large when r is small
    (early, when the prior dominates and the evidence is thin), dips, then
    rises only logarithmically. A bound that grew like sqrt(n) would be
    arithmetically conservative and practically useless — it would never
    reject anything, which scores a perfect false positive rate and finds
    nothing.
    """
    n = np.asarray(n, dtype=float)
    r = np.maximum(n * tau ** 2, 1e-12)
    return np.sqrt((1.0 + 1.0 / r) * (2.0 * np.log(1.0 / alpha) + np.log1p(r)))


def msprt_fpr(*, n_max: int = 20_000, baseline: float = 0.10, alpha: float = 0.05,
              tau: float = 0.05, checks: int = 200, trials: int = 3000,
              seed: int = 20260803) -> PeekingResult:
    """False positive rate under continuous monitoring with an always-valid bound."""
    rng = np.random.default_rng(seed)
    looks = np.linspace(n_max / checks, n_max, checks).astype(int)
    bounds = msprt_bound(looks, tau=tau, alpha=alpha)

    rejections = 0
    for _ in range(trials):
        z = _z_series(rng, n_max, baseline, 0.0, looks)
        if np.any(np.abs(z) > bounds):
            rejections += 1
    return PeekingResult(checks, rejections / trials, alpha)


def power_cost(method: str, *, true_lift: float = 0.10, n_max: int = 20_000,
               baseline: float = 0.10, alpha: float = 0.05, n_looks: int = 10,
               tau: float = 0.05, trials: int = 2000,
               seed: int = 20260804) -> float:
    """Power of each stopping rule against a real effect.

    Controlling the false positive rate is only half the question. A procedure
    that never rejects has a perfect error rate and no value, so the sequential
    methods have to be judged on what they cost in detection.
    """
    rng = np.random.default_rng(seed)
    crit_fixed = stats.norm.ppf(1 - alpha / 2)

    if method == "fixed":
        looks = np.array([n_max])
        bounds = np.array([crit_fixed])
    elif method == "obrien_fleming":
        looks = np.linspace(n_max / n_looks, n_max, n_looks).astype(int)
        bounds = obrien_fleming_bounds(n_looks, alpha)
    elif method == "msprt":
        looks = np.linspace(n_max / 200, n_max, 200).astype(int)
        bounds = msprt_bound(looks, tau=tau, alpha=alpha)
    elif method == "naive_peeking":
        looks = np.linspace(n_max / n_looks, n_max, n_looks).astype(int)
        bounds = np.full(n_looks, crit_fixed)
    else:
        raise ValueError(method)

    hits = 0
    for _ in range(trials):
        z = _z_series(rng, n_max, baseline, true_lift, looks)
        if np.any(np.abs(z) > bounds):
            hits += 1
    return hits / trials
