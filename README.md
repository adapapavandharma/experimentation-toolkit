# Experimentation Toolkit — What Goes Wrong in A/B Tests, Measured

[![tests](https://github.com/adapapavandharma/experimentation-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/adapapavandharma/experimentation-toolkit/actions/workflows/ci.yml) [![python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/) [![licence](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

**[→ Open the interactive results](https://adapapavandharma.github.io/experimentation-toolkit/)** — peeking and its correction, validated sample sizes, CUPED with a bias check, SRM at three scales, and the Simpson's paradox the global check misses. No install.

Five things that quietly break online experiments, each one demonstrated against known
ground truth rather than asserted.

Simulation is the right instrument here. The subject is the behaviour of estimators, and the
only way to know whether an estimator recovers the truth is to run it on data where you set
the truth. Every claim below is a measured rejection rate or a measured bias, not a citation.

```
peeking 10 times at a null experiment       false positive rate 18.5%   (nominal 5%)
CUPED at rho = 0.7                          variance -49%, worth 1.96x the traffic
a 0.4% split imbalance on 10M users         p = 3e-141
the same imbalance on 20k users             p = 0.26
```

---

## 1. Sample size, and whether the formula is right

| Detect | Users per arm | Empirical power |
|---|---|---|
| 20% relative lift | 3,841 | 0.801 |
| 10% relative lift | 14,751 | 0.802 |
| 5% relative lift | 57,763 | 0.801 |
| 2% relative lift | 356,335 | 0.799 |

Every closed-form sample size is fed back through a simulation of the test it assumes. Asking
for 80% power and measuring 80.1% is the check that makes the formula trustworthy; a sample
size that has never been validated against an empirical rejection rate is a formula, not a
result.

**Halving the effect you want to detect quadruples the sample size.** This is the single most
useful fact in experiment planning and the reason most "we'll just run it and see" tests are
hopeless before they start.

A test with 2,000 users per arm looking for a 5% lift on a 10% baseline has **7.5% power**. If
it comes back null, that is not evidence of no effect — it is evidence that the test could
not have found one.

![Halving the detectable effect quadruples the sample size](outputs/figures/sample_size.png)

## 2. Peeking

Every experimentation platform has a dashboard, and every dashboard invites the same
behaviour: watch the p-value, ship when it crosses 0.05. Under a **true null**, where every
rejection is by construction a false positive:

| Looks | Stop at first p < 0.05 | With an O'Brien–Fleming boundary |
|---|---|---|
| 1 | 4.5% | 4.5% |
| 2 | 7.7% | 4.9% |
| 5 | 13.8% | 5.4% |
| 10 | **18.5%** | 6.2% |
| 20 | **23.9%** | 6.7% |

Ten looks turns a 5% error rate into 18.5%. Nearly one experiment in five that found nothing
gets shipped anyway.

### Two correct ways to stop early

**Alpha spending** (O'Brien–Fleming): decide the looks in advance, demand near-certainty
early, relax to the nominal threshold at the end. Holds the error rate at 6.2% over ten looks
and costs almost nothing in power.

**Always-valid inference** (mixture SPRT): a bound valid at every sample size simultaneously,
so you may monitor continuously and stop whenever you like. The threshold sits around
z ≈ 3.0–3.5 rather than 1.96.

| Rule | False positive rate | Power vs a real 10% lift |
|---|---|---|
| Fixed horizon | 5.0% | 0.901 |
| O'Brien–Fleming, 10 looks | 6.2% | 0.919 |
| mSPRT, 200 continuous checks | 2.2% | **0.657** |
| Naive peeking, 10 looks | **18.5%** | 0.943 |

Naive peeking has the highest power in that table. It also has the highest false positive
rate, for the same reason — it rejects more often, whether or not there is anything there.
**Power bought with false positives is not power.**

The honest summary: continuous monitoring is not free. You pay either in a wider threshold
(mSPRT gives up ~25 points of power) or in an error rate you did not know you had.

![Peeking inflates false positives](outputs/figures/peeking.png)

## 3. CUPED — free sample size from data you already have

Most of the variance in a metric like revenue-per-user is not caused by the experiment. It is
the pre-existing difference between heavy users and light ones — and that part is predictable
from each user's own behaviour *before* the experiment started.

`Y_adjusted = Y − θ(X − E[X])`, with θ = Cov(Y,X)/Var(X).

| Correlation ρ | Variance reduction | Theory (ρ²) | Worth |
|---|---|---|---|
| 0.3 | 9.0% | 9.0% | 1.10× traffic |
| 0.5 | 25.0% | 25.0% | 1.33× traffic |
| 0.7 | **49.0%** | 49.0% | **1.96× traffic** |
| 0.9 | 81.0% | 81.0% | 5.26× traffic |

Observed matches theory to a tenth of a point across the range. At ρ = 0.7 the variance halves
— the same as doubling your traffic, except free, because the data already exists.

Unbiasedness verified over 300 replications: true effect 0.05000, CUPED estimate 0.05074. A
variance reduction that quietly shifts the point estimate is not a variance reduction, it is
a bug.

**The one rule:** the covariate must be measured strictly before randomisation. Anything
recorded afterwards lets the treatment leak into the adjustment, and the failure is silent
because the numbers still look fine.

![CUPED delivers exactly what the theory predicts](outputs/figures/cuped.png)

## 4. Sample ratio mismatch — the check to run first

| Scenario | χ² | p | |
|---|---|---|---|
| Healthy 50/50 on 1M users | 0.06 | 0.81 | ok |
| 0.4% skew on 10M users | 640.0 | **3e-141** | mismatch |
| 0.4% skew on 20k users | 1.28 | 0.26 | ok |

The *same* 0.4% imbalance is a 640-χ² catastrophe at 10M users and completely invisible at
20k. SRM sensitivity scales with traffic, which is why eyeballing the split does not work and
the test has to run automatically.

If the arms are not the size you assigned, something in assignment, logging or filtering is
treating them differently, and the treatment effect is not interpretable. The correct
response is to fix the pipeline, not to adjust for it.

The threshold here is **0.001, not 0.05** — deliberately. This test runs on every experiment;
at 0.05 one healthy experiment in twenty would be flagged and the alert would be ignored
within a month. Real SRMs are catastrophic in p-value terms, so a strict threshold loses
almost no sensitivity and buys a signal people still trust.

## 5. Simpson's paradox — and why the obvious check misses it

An experiment where treatment wins in **every** segment and loses by 41% overall:

| Segment | Control | Treatment | Lift | Control n | Treatment n |
|---|---|---|---|---|---|
| Desktop | 20.1% | 24.0% | **+19.4%** | 18,000 | 6,000 |
| Mobile | 4.4% | 4.7% | **+6.1%** | 6,000 | 18,000 |
| **Overall** | 16.2% | 9.5% | **−41.3%** | 24,000 | 24,000 |

Treatment was over-allocated to the low-converting segment, so the pooled average is dragged
down by mix rather than by performance.

Now the part worth the write-up. The obvious diagnostic — run SRM on the experiment — **passes
cleanly**:

```
overall    24,000 vs 24,000    p = 1.000    ok
desktop    18,000 vs  6,000    p < 1e-300   MISMATCH
mobile      6,000 vs 18,000    p < 1e-300   MISMATCH
```

The imbalance lives inside the segments and cancels exactly in the total. A global SRM check
would have waved this experiment through to a decision meeting. **Run SRM per segment, not
just on the totals** — that is the finding, and I only have it because the first version of
this demonstration reported the global check and I noticed it contradicted the narrative.

![Treatment wins in every segment and loses overall](outputs/figures/simpson.png)

---

## Using it

```python
from src.power import sample_size_proportion, mde_at_n, achieved_power
from src.peeking import obrien_fleming_bounds, msprt_bound
from src.variance import cuped
from src.diagnostics import check_srm, check_simpson

sample_size_proportion(baseline=0.10, mde_relative=0.05)
# 57,763 per arm (115,526 total) to detect 0.005 absolute (5.0% relative) ...

check_srm({"control": 5_040_000, "treatment": 4_960_000})
# chi2=640.00, p=3.34e-141 -> SAMPLE RATIO MISMATCH — do not interpret this experiment

cuped(y, x_pre, assignment)
# ATE +0.0503 (SE 0.0141) -> +0.0498 (SE 0.0101);  variance -49.0%, equivalent to 1.96x the traffic
```

```bash
pip install -r requirements.txt
python run.py          # every demonstration, all figures, results.json
```

Deterministic given `SEED = 20260803`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -q          # 186 passed, 14 xfailed, ~11s
```

The suite checks the analytical content, not that the functions return something. Sample
sizes are asserted against hand-derived reference values (the derivation is in each test
docstring) and independently confirmed by simulating the z-test the formula assumes; the
SRM chi-square is checked against `scipy.stats.chisquare`; CUPED's θ is checked against a
four-row fixture whose covariance is an exact rational, and its variance reduction against
ρ². The mSPRT bound has a dedicated regression test pinning its *growth rate*, since a
bound that diverges like √n still controls the error rate perfectly by never rejecting.

Everything is hermetic and seeded — no network, no external data, no generated `outputs/`.

The 14 xfails are one real defect, not a skipped test: **`mde_at_n` is optimistic.** It uses
the null-hypothesis variance `2p(1−p)` for both the α and β terms, where
`sample_size_proportion` correctly uses `p₁(1−p₁) + p₂(1−p₂)` for the β term. Below a 0.5
baseline that understates the standard error, so the returned MDE does not actually achieve
80% power — 73.2% at a 0.05 baseline with n = 2,000 — and the two functions do not invert
each other. Exact at baseline 0.5, where `p(1−p)` is flat.

## Stack

**Python** — NumPy, SciPy, pandas, Matplotlib. No framework, no external data: every result
is generated by the code in this repository, which is the point — you can change a parameter
and watch the conclusion move.

## Notes on scope

These are the five failure modes I have seen cause the most damage, not an exhaustive list.
Deliberately not covered: multiple-comparison correction across many metrics, network
interference in marketplace experiments, heterogeneous treatment effect estimation, and
switchback designs. Each is a project in itself.
