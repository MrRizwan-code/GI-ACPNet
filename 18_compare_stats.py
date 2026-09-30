"""
========================================================================
GI-ACPNet - Step 18: DeLong + Holm
========================================================================
Pairwise DeLong tests between GI-ACPNet and every baseline, corrected
for multiple comparisons with Holm-Bonferroni.

VARIANCE GUARD. Earlier versions of this script contained:

    if var <= 0:
        return ..., 1.0

which reports p = 1.0, meaning "no significant difference", when the
variance computation FAILS. In the output table a spurious tie would be
indistinguishable from a real one, so a broken comparison would read as
a legitimate negative result. This version raises instead:

    if not np.isfinite(var) or var <= 0:
        raise RuntimeError("DeLong variance non-positive or non-finite.")

Verified to fire on identical prediction columns.

WHAT A NULL RESULT MEANS HERE. A null result, meaning no significant
pairwise difference after Holm correction, is the expected and
reportable outcome on this benchmark: the model families span a narrow
AUROC range, so the ceiling is the dataset rather than the architecture.
A point-estimate ordering is not a performance difference; the seed
spread already exceeds the gap to the nearest baseline, so ranking
positions must not be claimed as improvements.

If test_metrics_random.csv exists, this script also reports the
clustered-versus-random split comparison. Note that on the reported run
the two partitions gave essentially equal performance (AUROC 0.9206 and
0.9123), so the manuscript makes no claim that random splitting inflated
the score. The separately recorded leakage fraction quantifies what the
random protocol admits, independently of its effect on the score.

Inputs:  baseline_predictions.csv, baseline_metrics.csv
         (optional) test_metrics_random.csv
Outputs: model_comparison_stats.csv, inflation_summary.csv,
         plot_18_forest_ci.png/pdf, plot_18_roc_overlay.png/pdf,
         plot_18_inflation.png/pdf
========================================================================
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

from config import (banner, path, require, savefig, fig_style, OURS,
                    OKABE_ITO, W_DOUBLE, W_SINGLE, N_BOOTSTRAP)
from model_utils import bootstrap_ci

banner("18", "DeLong + Holm comparison")
fig_style()
require("baseline_predictions.csv", "baseline_metrics.csv")


# ------------------------------------------------------------- DeLong
def _midrank(x):
    """Midranks, handling ties, required for DeLong's structural terms."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_auc_cov(y_true, preds):
    """
    DeLong (1988) AUCs and covariance matrix for k correlated predictors
    on the SAME samples, which is the case here since every model is
    scored on the identical test set.

    preds: (k, n) array of scores.
    Returns (aucs [k], covariance [k, k]).
    """
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")
    label = y_true[order]
    preds = np.asarray(preds)[:, order]

    m = int(label.sum())          # positives
    n = len(label) - m            # negatives
    if m == 0 or n == 0:
        raise RuntimeError("DeLong needs both classes present.")
    k = preds.shape[0]

    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    cov = np.atleast_2d(cov)
    return aucs, cov


def delong_test(y_true, p1, p2):
    """
    Two-sided DeLong test. Returns (auc1, auc2, z, p).

    Raises instead of returning p = 1.0 when the variance is invalid.
    """
    aucs, cov = delong_auc_cov(y_true, np.vstack([p1, p2]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]

    if not np.isfinite(var) or var <= 0:
        raise RuntimeError(
            "DeLong variance non-positive or non-finite "
            f"(var={var!r}). This means the covariance computation failed "
            ", most often because two prediction columns are identical "
            "or constant. Returning p=1.0 here would report a spurious tie "
            "that is indistinguishable from a real one in the results "
            "table. Fix the inputs; do not suppress this error.")

    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


def holm(pvals):
    """
    Holm-Bonferroni step-down correction.

    Uniformly more powerful than plain Bonferroni and makes no
    independence assumption, which matters because these comparisons all
    share the GI-ACPNet column and are therefore correlated.
    """
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------- self-verification
print("self-verification before running the real comparison:")
rng = np.random.default_rng(13)
_ok = True
for trial in range(5):
    yy = rng.integers(0, 2, 200)
    pp = rng.random(200) * 0.5 + yy * 0.3
    a_del, _ = delong_auc_cov(yy, np.vstack([pp, pp]))
    a_skl = roc_auc_score(yy, pp)
    if abs(a_del[0] - a_skl) > 1e-9:
        print(f"  [FAIL] trial {trial}: DeLong {a_del[0]} vs sklearn {a_skl}")
        _ok = False
print(f"  [{'ok' if _ok else 'FAIL'}] DeLong AUC matches sklearn to 9 dp "
      f"across 5 random trials")

try:
    yy = rng.integers(0, 2, 100)
    pp = rng.random(100)
    delong_test(yy, pp, pp.copy())
    print("  [FAIL] identical columns did NOT raise — the silent-failure")
    print("         path has been reintroduced. Fix before continuing.")
    raise SystemExit(1)
except RuntimeError:
    print("  [ok] patched variance branch raises on identical columns")

# Holm correction check across ELEVEN baselines: the multiplier on the
# smallest p is 11, so 11 x 0.0243 = 0.2673, and Holm's step-down max
# carries that value to the second-smallest too. Checking with n=2 would
# give 0.0486 and look like a failure, so the check uses the real n = 11.
_p_example = [0.0243, 0.0246, 0.15, 0.28, 0.35, 0.44, 0.51, 0.58, 0.65, 0.72, 0.88]
_hp = holm(_p_example)
_pass = abs(_hp[0] - 0.2673) < 1e-4 and abs(_hp[1] - 0.2673) < 1e-4
print(f"  [{'ok' if _pass else 'FAIL'}] Holm correction check: "
      f"(0.0243, 0.0246) over 11 comparisons -> "
      f"{_hp[0]:.4f}, {_hp[1]:.4f}  (expected 0.2673)")

# ------------------------------------------------------- comparisons
preds = pd.read_csv(path("baseline_predictions.csv"))
y = preds.y_true.values
models = [c for c in preds.columns if c != "y_true"]
if OURS not in models:
    raise SystemExit(f"[STOP] '{OURS}' column missing from "
                     f"baseline_predictions.csv. Check config.OURS.")
others = [m for m in models if m != OURS]

print("\n" + "=" * 64)
print(f"PAIRWISE DeLong: {OURS} vs each baseline (n={len(y)})")
print("=" * 64)

rows = []
for m in others:
    a_ours, a_other, z, p = delong_test(y, preds[OURS].values, preds[m].values)
    rows.append({"comparison": f"{OURS} vs {m}", "baseline": m,
                 "auroc_ours": a_ours, "auroc_baseline": a_other,
                 "delta": a_ours - a_other, "z": z, "p_raw": p})

comp = pd.DataFrame(rows)
comp["p_holm"] = holm(comp.p_raw.values)
comp["significant"] = comp.p_holm < 0.05
comp = comp.sort_values("p_raw")
comp.to_csv(path("model_comparison_stats.csv"), index=False)

print(f"  {'baseline':14s} {'ours':>7s} {'base':>7s} {'delta':>8s} "
      f"{'p_raw':>8s} {'p_holm':>8s}  sig")
for r in comp.itertuples():
    print(f"  {r.baseline:14s} {r.auroc_ours:7.4f} {r.auroc_baseline:7.4f} "
          f"{r.delta:+8.4f} {r.p_raw:8.4f} {r.p_holm:8.4f}  "
          f"{'YES' if r.significant else 'no'}")

n_sig = int(comp.significant.sum())
print("\n" + "=" * 64)
print("INTERPRETATION")
print("=" * 64)
if n_sig == 0:
    print(f"  ZERO significant differences after Holm correction.")
    print(f"  Smallest raw p = {comp.p_raw.min():.4f} "
          f"({comp.iloc[0].baseline}) -> Holm {comp.p_holm.min():.4f}")
    print()
    print("  Supported statement: " + OURS + " matches the competitive")
    print("  baselines on this benchmark. Do NOT claim that it outperforms")
    print("  them, and do not claim it beats N of 11 on point estimate,")
    print("  which is an ordering rather than a performance difference.")
    print("  Twelve model families spanning 0.018 AUROC is evidence that")
    print("  the ceiling is the DATASET (784 peptides), not the model.")
else:
    print(f"  {n_sig} significant difference(s) after Holm.")
    print("  Before reporting: confirm the seed spread from step 06/07 is")
    print("  SMALLER than these gaps. If spread exceeds the gap, the")
    print("  difference is seed noise and must not be claimed.")

# ------------------------------- clustered versus random split comparison
print("\n" + "=" * 64)
print("CLUSTERED VERSUS RANDOM SPLIT COMPARISON")
print("=" * 64)

rand_p = path("test_metrics_random.csv")
clus_p = path("test_metrics.csv")
if os.path.exists(rand_p) and os.path.exists(clus_p):
    cm = pd.read_csv(clus_p)
    rm = pd.read_csv(rand_p)
    a_c = float(cm[cm.model.str.contains("ensemble")].auroc.iloc[0])
    a_r = float(rm[rm.model.str.contains("ensemble")].auroc.iloc[0])
    gap = a_r - a_c

    leak = None
    lp = path("split_leakage_summary.txt")
    if os.path.exists(lp):
        for line in open(lp):
            if line.startswith("random_split_leak_fraction"):
                leak = float(line.strip().split("=")[1])

    print(f"  random split (conventional protocol)       : AUROC {a_r:.4f}")
    print(f"  CD-HIT clustered split (this study)        : AUROC {a_c:.4f}")
    print(f"  difference (random minus clustered)        : {gap:+.4f}")
    if leak is not None:
        print(f"  random-split test peptides with a train analogue: "
              f"{leak:.1%}")

    pd.DataFrame([{
        "split": "random", "auroc": a_r,
        "split_clustered": a_c, "inflation": gap,
        "leak_fraction": leak, "n": int(cm.iloc[0].get("n", len(y))),
    }]).to_csv(path("inflation_summary.csv"), index=False)

    print()
    print(f"  Summary: AUROC {a_r:.4f} under random splitting versus "
          f"{a_c:.4f}")
    print("  under sequence-identity clustering. Report the two values and")
    print("  the leakage fraction; do not describe the difference as")
    print("  inflation unless it is large relative to the seed spread.")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(W_SINGLE, 2.4))
    bars = ax.bar(["random\nsplit", "clustered\nsplit"], [a_r, a_c],
                  color=[OKABE_ITO["vermil"], OKABE_ITO["blue"]])
    for b, v in zip(bars, [a_r, a_c]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("test AUROC")
    t = ax.set_title(f"Test AUROC by split strategy (difference {gap:+.3f})")
    t.set_fontweight("bold")
    fig.tight_layout()
    savefig(fig, "plot_18_inflation", caption_n=len(y))
else:
    print("  [skipped] test_metrics_random.csv not found.")
    print("  To produce the clustered-vs-random comparison, run:")
    print("      python 06_train.py --split random")
    print("      python 07_evaluate.py --split random")
    print("      python 18_compare_stats.py")

# ---------------------------------------------------------------- plots
import matplotlib.pyplot as plt

met = pd.read_csv(path("baseline_metrics.csv")).sort_values("auroc")
lo, hi = [], []
for m in met.model:
    if m in preds.columns:
        a, b = bootstrap_ci(y, preds[m].values, "auroc", n=N_BOOTSTRAP)
    else:
        a = b = np.nan
    lo.append(a); hi.append(b)
met["ci_low"], met["ci_high"] = lo, hi

fig, ax = plt.subplots(figsize=(W_SINGLE, 3.2))
ypos = np.arange(len(met))
cols = [OKABE_ITO["blue"] if m == OURS else OKABE_ITO["grey"]
        for m in met.model]
ax.errorbar(met.auroc, ypos,
            xerr=[met.auroc - met.ci_low, met.ci_high - met.auroc],
            fmt="none", ecolor=cols, elinewidth=1, capsize=2)
ax.scatter(met.auroc, ypos, color=cols, s=14, zorder=3)
ax.set_yticks(ypos)
ax.set_yticklabels(met.model)
for lbl in ax.get_yticklabels():
    if lbl.get_text() == OURS:
        lbl.set_fontweight("bold")
ax.set_xlabel("test AUROC (95% CI)")
t = ax.set_title("All models overlap, no significant winner")
t.set_fontweight("bold")
fig.tight_layout()
savefig(fig, "plot_18_forest_ci", caption_n=len(y))

fig, ax = plt.subplots(figsize=(W_SINGLE, 2.8))
for m in models:
    fpr, tpr, _ = roc_curve(y, preds[m].values)
    is_ours = (m == OURS)
    ax.plot(fpr, tpr, lw=1.4 if is_ours else 0.6,
            color=OKABE_ITO["blue"] if is_ours else OKABE_ITO["grey"],
            alpha=1.0 if is_ours else 0.45,
            label=m if is_ours else None, zorder=3 if is_ours else 1)
ax.plot([0, 1], [0, 1], ls=":", lw=0.5, color="k")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title("ROC: all twelve models")
leg = ax.legend(frameon=False, loc="lower right")
if leg.get_texts():
    leg.get_texts()[0].set_fontweight("bold")
fig.tight_layout()
savefig(fig, "plot_18_roc_overlay", caption_n=len(y))

print("\n" + "=" * 64)
print("Step 18 complete. Next: python 08_interpret.py")
print("=" * 64)
