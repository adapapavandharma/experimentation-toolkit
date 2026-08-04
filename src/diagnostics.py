"""
The two checks to run before believing any experiment result.

SAMPLE RATIO MISMATCH is the highest-value diagnostic in experimentation and
the most neglected. If you assigned 50/50 and observe 50.4/49.6 on ten million
users, that is not rounding — it is a nine-sigma event, and it means something
in the assignment, logging, or filtering pipeline is treating the arms
differently. When that is true, the treatment effect is not interpretable, and
no amount of downstream sophistication rescues it. The correct response to an
SRM is to stop and fix the pipeline, not to adjust for it.

SIMPSON'S PARADOX is the reason a segment breakdown can reverse the headline.
It is not a paradox and it is not rare: it happens whenever segment mix differs
between arms and the segments have different baseline rates. Under proper
randomisation the mix should match, which is why a reversal is usually a
symptom of the first problem rather than an independent one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SRMResult:
    observed: dict[str, int]
    expected: dict[str, float]
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.threshold

    def __str__(self) -> str:
        parts = ", ".join(
            f"{k}: {v:,} (expected {self.expected[k]:,.0f})"
            for k, v in self.observed.items())
        verdict = ("SAMPLE RATIO MISMATCH — do not interpret this experiment"
                   if self.mismatch else "ratio consistent with the intended split")
        return f"{parts}\n  chi2={self.chi2:.2f}, p={self.p_value:.2e} -> {verdict}"


def check_srm(counts: dict[str, int], expected_ratio: dict[str, float] | None = None,
              threshold: float = 0.001) -> SRMResult:
    """Chi-square test that observed arm sizes match the intended split.

    The threshold is 0.001 rather than 0.05 deliberately. This test runs on
    every experiment, so at 0.05 one in twenty healthy experiments would be
    flagged and the alert would be ignored within a month. A real SRM is
    usually catastrophic in p-value terms, so a strict threshold loses almost
    no sensitivity and buys a signal people still trust.
    """
    arms = list(counts)
    observed = np.array([counts[a] for a in arms], dtype=float)
    if expected_ratio is None:
        weights = np.ones(len(arms)) / len(arms)
    else:
        w = np.array([expected_ratio[a] for a in arms], dtype=float)
        weights = w / w.sum()
    expected = observed.sum() * weights

    chi2 = float(((observed - expected) ** 2 / expected).sum())
    p = float(stats.chi2.sf(chi2, df=len(arms) - 1))
    return SRMResult(counts, dict(zip(arms, expected)), chi2, p, threshold)


@dataclass
class SimpsonResult:
    overall_control: float
    overall_treatment: float
    overall_lift: float
    by_segment: pd.DataFrame
    reversed_: bool

    def __str__(self) -> str:
        d = "reverses" if self.reversed_ else "holds"
        return (f"overall {self.overall_control:.3%} -> {self.overall_treatment:.3%} "
                f"({self.overall_lift:+.2%} relative); the segment view {d}")


def check_simpson(df: pd.DataFrame, *, segment: str, assignment: str,
                  outcome: str) -> SimpsonResult:
    """Detect a headline result that every segment contradicts.

    Returns the per-segment table alongside the pooled numbers, and flags the
    case where the pooled direction disagrees with every single segment.
    """
    g = (df.groupby([segment, assignment])[outcome]
           .agg(["sum", "size"]).reset_index())
    pivot = g.pivot(index=segment, columns=assignment, values=["sum", "size"])
    seg = pd.DataFrame({
        "control_rate": pivot["sum"][0] / pivot["size"][0],
        "treatment_rate": pivot["sum"][1] / pivot["size"][1],
        "control_n": pivot["size"][0],
        "treatment_n": pivot["size"][1],
    })
    seg["lift"] = seg["treatment_rate"] / seg["control_rate"] - 1

    c = df.loc[df[assignment] == 0, outcome]
    t = df.loc[df[assignment] == 1, outcome]
    overall_lift = t.mean() / c.mean() - 1

    segment_signs = np.sign(seg["lift"].to_numpy())
    reversed_ = bool(len(segment_signs) > 0
                     and np.all(segment_signs == -np.sign(overall_lift))
                     and np.sign(overall_lift) != 0)
    return SimpsonResult(float(c.mean()), float(t.mean()), float(overall_lift),
                         seg, reversed_)


def simulate_simpson(seed: int = 20260803) -> pd.DataFrame:
    """Construct an experiment where treatment wins in every segment and loses overall.

    The mechanism is imbalance, not magic: treatment is over-represented in the
    low-converting segment. This is exactly what a broken assignment pipeline
    produces, which is why the SRM check comes first.
    """
    rng = np.random.default_rng(seed)
    rows = []
    # segment, control n, treatment n, control rate, treatment rate
    spec = [
        ("desktop", 18_000, 6_000, 0.200, 0.220),   # treatment better
        ("mobile", 6_000, 18_000, 0.040, 0.048),    # treatment better, far lower base
    ]
    for segment, n_c, n_t, p_c, p_t in spec:
        rows.append(pd.DataFrame({
            "segment": segment, "assignment": 0,
            "converted": rng.binomial(1, p_c, n_c)}))
        rows.append(pd.DataFrame({
            "segment": segment, "assignment": 1,
            "converted": rng.binomial(1, p_t, n_t)}))
    return pd.concat(rows, ignore_index=True)
