"""
CUPED — using pre-experiment data to shrink the variance of an experiment.

The idea is simple and the payoff is large. Most of the variation in an
outcome like revenue-per-user is not caused by the experiment; it is the
pre-existing difference between heavy users and light ones. That variation is
noise as far as the treatment effect is concerned, and it is *predictable* from
each user's own behaviour before the experiment started.

CUPED subtracts the predictable part:

    Y_adjusted = Y - theta * (X - E[X])

where X is a pre-period covariate and theta = Cov(Y, X) / Var(X). The estimator
stays unbiased because X was fixed before randomisation and so is independent
of assignment. The variance is multiplied by (1 - rho^2) — that is, *reduced by*
rho^2 — where rho is the correlation between the covariate and the outcome.

A correlation of 0.7 removes 49% of the variance, which is worth 1.96x the
traffic — except it is free, because the data already exists. This relationship
is verified against simulation across a range of rho in run.py, since a
variance-reduction claim that has not been checked against its own theory is
the easiest kind to get backwards.

The catch worth stating: the covariate must be measured strictly *before*
randomisation. Using anything recorded after assignment lets the treatment
leak into the adjustment and biases the estimate, and the failure is silent
because the numbers still look fine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CupedResult:
    ate_raw: float
    ate_cuped: float
    se_raw: float
    se_cuped: float
    theta: float
    correlation: float

    @property
    def variance_reduction(self) -> float:
        return 1 - (self.se_cuped / self.se_raw) ** 2

    @property
    def effective_sample_multiplier(self) -> float:
        """Equivalent increase in sample size. Variance falls as 1/n, so
        halving the variance is worth twice the traffic."""
        return (self.se_raw / self.se_cuped) ** 2

    def __str__(self) -> str:
        return (f"ATE {self.ate_raw:+.4f} (SE {self.se_raw:.4f}) -> "
                f"{self.ate_cuped:+.4f} (SE {self.se_cuped:.4f});  "
                f"variance -{self.variance_reduction:.1%}, "
                f"equivalent to {self.effective_sample_multiplier:.2f}x the traffic")


def cuped(y: np.ndarray, x_pre: np.ndarray, assignment: np.ndarray) -> CupedResult:
    """Estimate the treatment effect with and without CUPED adjustment.

    y           outcome measured during the experiment
    x_pre       covariate measured before randomisation
    assignment  0 = control, 1 = treatment
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x_pre, dtype=float)
    a = np.asarray(assignment).astype(bool)

    var_x = x.var(ddof=1)
    theta = np.cov(y, x, ddof=1)[0, 1] / var_x if var_x > 0 else 0.0
    y_adj = y - theta * (x - x.mean())

    def diff_and_se(values: np.ndarray) -> tuple[float, float]:
        t, c = values[a], values[~a]
        ate = t.mean() - c.mean()
        se = np.sqrt(t.var(ddof=1) / t.size + c.var(ddof=1) / c.size)
        return float(ate), float(se)

    ate_raw, se_raw = diff_and_se(y)
    ate_adj, se_adj = diff_and_se(y_adj)
    rho = float(np.corrcoef(y, x)[0, 1])
    return CupedResult(ate_raw, ate_adj, se_raw, se_adj, float(theta), rho)


def simulate(n: int = 40_000, true_effect: float = 0.05, correlation: float = 0.7,
             seed: int = 20260803) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an experiment where pre- and post-period behaviour correlate.

    `correlation` is the correlation between the pre-period covariate and the
    outcome — the quantity CUPED's variance reduction actually depends on, so
    it is the one worth being able to set directly. Building it out of a shared
    latent factor instead makes the requested number and the realised number
    differ, which then makes the theoretical prediction (1 - rho^2) look wrong
    when it is the simulation that is misparameterised.

    The user-level heterogeneity is deliberately large relative to the
    treatment effect, which is the situation CUPED exists for and the situation
    every real consumer experiment is in.
    """
    rng = np.random.default_rng(seed)
    rho = float(correlation)
    if not -1 < rho < 1:
        raise ValueError("correlation must lie strictly between -1 and 1")

    # Draw (x_pre, baseline_y) as a standard bivariate normal with exactly the
    # requested correlation, then add the treatment effect on top.
    x_pre = rng.normal(0.0, 1.0, n)
    baseline = rho * x_pre + np.sqrt(1 - rho**2) * rng.normal(0.0, 1.0, n)

    assignment = rng.integers(0, 2, n)
    y = baseline + true_effect * assignment
    return y, x_pre, assignment


def bias_check(trials: int = 400, n: int = 20_000, true_effect: float = 0.05,
               seed: int = 20260805) -> dict:
    """Confirm CUPED is unbiased, not merely tighter.

    A variance reduction that quietly shifts the point estimate is not a
    variance reduction, it is a bug. Averaging many replications recovers the
    true effect if the estimator is sound.
    """
    rng = np.random.default_rng(seed)
    raw, adj = [], []
    for _ in range(trials):
        y, x, a = simulate(n=n, true_effect=true_effect, seed=int(rng.integers(1e9)))
        r = cuped(y, x, a)
        raw.append(r.ate_raw)
        adj.append(r.ate_cuped)
    raw, adj = np.array(raw), np.array(adj)
    return {
        "true_effect": true_effect,
        "mean_ate_raw": float(raw.mean()),
        "mean_ate_cuped": float(adj.mean()),
        "bias_raw": float(raw.mean() - true_effect),
        "bias_cuped": float(adj.mean() - true_effect),
        "sd_raw": float(raw.std(ddof=1)),
        "sd_cuped": float(adj.std(ddof=1)),
        "variance_reduction": float(1 - adj.var(ddof=1) / raw.var(ddof=1)),
        "trials": trials,
    }
