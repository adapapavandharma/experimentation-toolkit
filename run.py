"""
Run every demonstration and write the figures and results.

Each section states a claim, tests it by simulation against known ground truth,
and reports what actually happened. Simulation is the right tool here: the
subject is the behaviour of estimators, and the only way to know whether an
estimator recovers the truth is to run it on data where you set the truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import diagnostics                # noqa: E402
import peeking                    # noqa: E402
import power                      # noqa: E402
import variance                   # noqa: E402

OUT = ROOT / "outputs"
FIGS = OUT / "figures"

INK, ACCENT, WARN, MUTED = "#12201c", "#0e7490", "#b45309", "#6b7c76"
GREY, GOOD = "#94a3b8", "#15803d"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "600",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6d4ce", "grid.color": "#e6ede9",
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white",
})

TRIALS = 3000
BASELINE = 0.10
N_MAX = 20_000


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    # ---------------------------------------------------------------- power
    section("1. SAMPLE SIZE — and whether the formula is right")
    rows = []
    for mde in (0.02, 0.05, 0.10, 0.20):
        r = power.sample_size_proportion(BASELINE, mde)
        emp = power.simulate_power(r.n_per_arm, BASELINE, mde, trials=4000)
        rows.append({"mde_relative_pct": mde * 100, "n_per_arm": r.n_per_arm,
                     "total_n": r.total_n, "target_power": 0.80,
                     "empirical_power": round(emp, 3)})
        print(f"  detect {mde:>5.0%} relative lift -> {r.n_per_arm:>9,} per arm   "
              f"empirical power {emp:.3f}")
    power_table = pd.DataFrame(rows)
    results["power"] = power_table.to_dict(orient="records")
    print("\n  Halving the effect you want to detect quadruples the sample size.")
    print("  This is the single most useful fact in experiment planning.")

    under = power.achieved_power(2000, BASELINE, 0.05)
    results["underpowered_example"] = {
        "n_per_arm": 2000, "true_relative_lift": 0.05,
        "achieved_power": round(under, 3)}
    print(f"\n  A test with 2,000/arm looking for a 5% lift has {under:.0%} power.")
    print(f"  If it comes back null, that is not evidence of no effect.")

    # -------------------------------------------------------------- peeking
    section("2. PEEKING — the cost of watching the dashboard")
    peek_rows = []
    for k in (1, 2, 5, 10, 20):
        naive = peeking.false_positive_rate(k, n_max=N_MAX, baseline=BASELINE,
                                            trials=TRIALS)
        obf = peeking.alpha_spending_fpr(k, n_max=N_MAX, baseline=BASELINE,
                                         trials=TRIALS)
        peek_rows.append({"looks": k,
                          "fpr_naive": round(naive.false_positive_rate, 4),
                          "inflation": round(naive.inflation, 2),
                          "fpr_obrien_fleming": round(obf.false_positive_rate, 4)})
        print(f"  {k:>3} looks   naive FPR {naive.false_positive_rate:.3f} "
              f"({naive.inflation:.1f}x)   O'Brien-Fleming {obf.false_positive_rate:.3f}")
    peek_table = pd.DataFrame(peek_rows)
    results["peeking"] = peek_table.to_dict(orient="records")

    msprt = peeking.msprt_fpr(n_max=N_MAX, baseline=BASELINE, trials=TRIALS)
    results["msprt"] = {"checks": msprt.n_looks,
                        "fpr": round(msprt.false_positive_rate, 4)}
    print(f"\n  mSPRT, monitored continuously ({msprt.n_looks} checks): "
          f"FPR {msprt.false_positive_rate:.3f}")

    print("\n  What each rule costs in power against a real 10% lift:")
    power_costs = {}
    for method in ("fixed", "naive_peeking", "obrien_fleming", "msprt"):
        p = peeking.power_cost(method, true_lift=0.10, n_max=N_MAX,
                               baseline=BASELINE, trials=1500)
        power_costs[method] = round(p, 3)
        print(f"    {method:<16} power {p:.3f}")
    results["power_cost"] = power_costs
    print("\n  Naive peeking has the highest power because it also rejects when")
    print("  there is nothing there. Power bought with false positives is not power.")

    # ---------------------------------------------------------------- CUPED
    section("3. CUPED — free sample size from data you already have")
    cuped_rows = []
    for rho in (0.3, 0.5, 0.7, 0.9):
        y, x, a = variance.simulate(n=200_000, true_effect=0.05, correlation=rho)
        r = variance.cuped(y, x, a)
        cuped_rows.append({
            "correlation": rho,
            "variance_reduction": round(r.variance_reduction, 4),
            "theoretical": round(rho ** 2, 4),
            "traffic_multiplier": round(r.effective_sample_multiplier, 2)})
        print(f"  rho {rho:.1f}   variance -{r.variance_reduction:.1%}   "
              f"theory -{rho**2:.1%}   worth {r.effective_sample_multiplier:.2f}x the traffic")
    cuped_table = pd.DataFrame(cuped_rows)
    results["cuped"] = cuped_table.to_dict(orient="records")

    bias = variance.bias_check(trials=300, n=20_000)
    results["cuped_bias_check"] = bias
    print(f"\n  Unbiasedness check over {bias['trials']} replications:")
    print(f"    true effect     {bias['true_effect']:.5f}")
    print(f"    raw estimate    {bias['mean_ate_raw']:.5f}  (bias {bias['bias_raw']:+.5f})")
    print(f"    CUPED estimate  {bias['mean_ate_cuped']:.5f}  (bias {bias['bias_cuped']:+.5f})")
    print(f"    variance reduced {bias['variance_reduction']:.1%} across replications")

    # ---------------------------------------------------------- diagnostics
    section("4. SAMPLE RATIO MISMATCH — the check to run first")
    srm_cases = {
        "healthy 50/50 on 1M": {"control": 500_123, "treatment": 499_877},
        "0.4% skew on 10M": {"control": 5_040_000, "treatment": 4_960_000},
        "0.4% skew on 20k": {"control": 10_080, "treatment": 9_920},
    }
    srm_out = {}
    for label, counts in srm_cases.items():
        res = diagnostics.check_srm(counts)
        srm_out[label] = {"chi2": round(res.chi2, 2), "p_value": res.p_value,
                          "mismatch": res.mismatch}
        print(f"  {label:<22} chi2 {res.chi2:>8.2f}  p {res.p_value:.2e}  "
              f"{'MISMATCH' if res.mismatch else 'ok'}")
    results["srm"] = srm_out
    print("\n  The same 0.4% imbalance is catastrophic at 10M users and invisible")
    print("  at 20k. SRM sensitivity scales with traffic, which is why it is worth")
    print("  running automatically rather than eyeballing the split.")

    section("5. SIMPSON'S PARADOX — when every segment disagrees with the headline")
    df = diagnostics.simulate_simpson()
    s = diagnostics.check_simpson(df, segment="segment", assignment="assignment",
                                  outcome="converted")
    print(f"  {s}")
    print()
    print(s.by_segment.round(4).to_string())
    overall_srm = diagnostics.check_srm(
        df.assignment.value_counts().rename({0: "control", 1: "treatment"}).to_dict())
    segment_srm = {}
    for seg, sub in df.groupby("segment"):
        counts = sub.assignment.value_counts().rename(
            {0: "control", 1: "treatment"}).to_dict()
        segment_srm[seg] = diagnostics.check_srm(counts)

    results["simpson"] = {
        "overall_lift": round(s.overall_lift, 4),
        "segment_lifts": {k: round(v, 4) for k, v in s.by_segment["lift"].items()},
        "reversed": s.reversed_,
        "srm_overall_p": overall_srm.p_value,
        "srm_by_segment_p": {k: v.p_value for k, v in segment_srm.items()},
    }
    print(f"\n  Treatment wins in both segments and loses by "
          f"{abs(s.overall_lift):.0%} overall, because it was over-allocated")
    print(f"  to the low-converting one.")
    print(f"\n  Now the part that matters. The overall SRM check is clean:")
    print(f"    overall            p = {overall_srm.p_value:.3f}  "
          f"{'MISMATCH' if overall_srm.mismatch else 'ok'}  "
          f"(24,000 vs 24,000 — perfectly balanced)")
    print(f"  and every segment is catastrophically imbalanced:")
    for seg, res in segment_srm.items():
        print(f"    {seg:<18} p = {res.p_value:.2e}  "
              f"{'MISMATCH' if res.mismatch else 'ok'}")
    print(f"\n  A global SRM check would have passed this experiment. The imbalance")
    print(f"  lives inside the segments and cancels in the total, which is exactly")
    print(f"  how a reversal like this reaches a decision meeting. Run SRM per")
    print(f"  segment, not just on the totals.")

    # -------------------------------------------------------------- figures
    _fig_power(power_table)
    _fig_peeking(peek_table, msprt, power_costs)
    _fig_cuped(cuped_table)
    _fig_simpson(s)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    power_table.to_csv(OUT / "power_table.csv", index=False)
    peek_table.to_csv(OUT / "peeking_table.csv", index=False)
    cuped_table.to_csv(OUT / "cuped_table.csv", index=False)
    print(f"\n  wrote outputs/results.json, 3 CSVs and "
          f"{len(list(FIGS.glob('*.png')))} figures")
    return 0


def _fig_power(t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    ax.plot(t.mde_relative_pct, t.n_per_arm, "o-", color=ACCENT, lw=2, ms=6)
    for r in t.itertuples():
        ax.annotate(f"{r.n_per_arm:,}", (r.mde_relative_pct, r.n_per_arm),
                    textcoords="offset points", xytext=(8, 6), fontsize=8.5,
                    color=MUTED)
    ax.set_yscale("log")
    ax.set_xlabel("minimum detectable effect (% relative lift)")
    ax.set_ylabel("users per arm (log scale)")
    ax.set_title("Halving the detectable effect quadruples the sample size", loc="left")
    ax.grid(alpha=.7, which="both")
    fig.text(.5, -.04, "Two-proportion z-test, 10% baseline, alpha 0.05, power 80%. "
             "Empirical power confirmed by simulation.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(FIGS / "sample_size.png")
    plt.close(fig)


def _fig_peeking(t: pd.DataFrame, msprt, power_costs: dict) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    a1.plot(t.looks, t.fpr_naive * 100, "o-", color=WARN, lw=2, ms=6,
            label="stop at first p < 0.05")
    a1.plot(t.looks, t.fpr_obrien_fleming * 100, "s-", color=ACCENT, lw=2, ms=5,
            label="O'Brien-Fleming boundary")
    a1.axhline(5, ls=":", color=GREY, lw=1.6, label="nominal 5%")
    a1.set_xlabel("number of looks at the data")
    a1.set_ylabel("false positive rate (%)")
    a1.set_title("Peeking inflates false positives", loc="left")
    a1.legend(frameon=False, fontsize=8)
    a1.grid(alpha=.7)

    order = ["fixed", "obrien_fleming", "msprt", "naive_peeking"]
    labels = ["fixed\nhorizon", "O'Brien-\nFleming", "mSPRT", "naive\npeeking"]
    colours = [ACCENT, GOOD, "#7dd3fc", WARN]
    a2.bar(labels, [power_costs[k] * 100 for k in order], color=colours, width=.6)
    for i, k in enumerate(order):
        a2.text(i, power_costs[k] * 100 + 1.5, f"{power_costs[k]:.0%}",
                ha="center", fontsize=9, color=INK)
    a2.set_ylabel("power against a real 10% lift (%)")
    a2.set_title("What each rule costs in detection", loc="left")
    a2.set_ylim(0, 112)
    a2.grid(axis="y", alpha=.7)
    fig.text(.5, -.05, "Naive peeking scores highest because it also rejects when "
             "nothing is there — see the panel on the left.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(FIGS / "peeking.png")
    plt.close(fig)


def _fig_cuped(t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    x = np.arange(len(t))
    ax.bar(x - .19, t.variance_reduction * 100, width=.38, color=ACCENT,
           label="observed")
    ax.bar(x + .19, t.theoretical * 100, width=.38, color="#bae6fd",
           label="theory (rho²)")
    for i, r in enumerate(t.itertuples()):
        ax.text(i, max(r.variance_reduction, r.theoretical) * 100 + 2,
                f"{r.traffic_multiplier:.2f}x traffic", ha="center", fontsize=8,
                color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"rho = {c}" for c in t.correlation])
    ax.set_ylabel("variance reduction (%)")
    ax.set_ylim(0, 100)
    ax.set_title("CUPED delivers exactly what the theory predicts", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.7)
    fig.savefig(FIGS / "cuped.png")
    plt.close(fig)


def _fig_simpson(s) -> None:
    seg = s.by_segment.reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    x = np.arange(len(seg) + 1)
    control = list(seg.control_rate * 100) + [s.overall_control * 100]
    treat = list(seg.treatment_rate * 100) + [s.overall_treatment * 100]
    labels = list(seg.segment) + ["OVERALL"]

    ax.bar(x - .19, control, width=.38, color=GREY, label="control")
    ax.bar(x + .19, treat, width=.38, color=ACCENT, label="treatment")
    for i, (c, t) in enumerate(zip(control, treat)):
        arrow = "▲" if t > c else "▼"
        colour = GOOD if t > c else WARN
        ax.text(i, max(c, t) + .8, f"{arrow} {abs(t/c-1):.0%}", ha="center",
                fontsize=9, color=colour, fontweight="600")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("conversion rate (%)")
    ax.set_title("Treatment wins in every segment and loses overall", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.7)
    fig.text(.5, -.05, "Caused by allocating treatment disproportionately to the "
             "low-converting segment — an assignment bug, not a real effect.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(FIGS / "simpson.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
