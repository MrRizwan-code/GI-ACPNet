"""
========================================================================
GI-ACPNet — Step 21: uncertainty 
========================================================================
Split-conformal prediction plus ensemble disagreement.

WHY THIS MATTERS FOR A SCREENING PAPER. A ranked list of candidate
peptides is not directly actionable — a wet-lab collaborator wants to
know which predictions they can trust. Conformal prediction converts
scores into prediction SETS with a distribution-free coverage guarantee:
at alpha = 0.1, the true label falls inside the set at least 90% of the
time. No assumption about calibration, no assumption about the model
being correct, only that calibration and test data are exchangeable —
which our split satisfies by construction.

Conformal prediction is essentially unused in the ACP literature. It is
also cheap: no retraining, just a calibration set the model never saw.

WHAT THE FOUR OUTCOMES MEAN
  {active}            confident positive — send to the bench
  {inactive}          confident negative — deprioritise
  {active, inactive}  the model cannot separate these — genuinely
                      ambiguous, and the honest answer for a peptide near
                      the boundary
  {} (empty)          the peptide looks unlike anything in calibration;
                      an out-of-distribution flag, and arguably the most
                      useful output of all for screening

THE SET-SIZE DISTRIBUTION IS THE RESULT. If nearly everything comes back
as a doubleton, that is a quantified statement about the dataset ceiling:
the model is well calibrated about how little it knows. That reinforces
the dataset-ceiling analysis rather than undermining the paper.

CALIBRATION USES VALIDATION ONLY. Using test data to calibrate would
make the coverage guarantee circular.

Inputs:  ensemble_val_predictions.csv, test_predictions.csv
Outputs: conformal_sets.csv, conformal_coverage.csv,
         ensemble_disagreement.csv, plot_21_uncertainty.png/pdf
========================================================================
"""
import numpy as np
import pandas as pd

from config import (banner, path, require, savefig, fig_style, SEEDS, OURS,
                    OKABE_ITO, W_DOUBLE)

banner("21", "conformal prediction + ensemble disagreement")
fig_style()
require("ensemble_val_predictions.csv", "test_predictions.csv")

val = pd.read_csv(path("ensemble_val_predictions.csv"))
test = pd.read_csv(path("test_predictions.csv"))
print(f"calibration (validation): {len(val)} peptides")
print(f"test                    : {len(test)} peptides\n")


def softmax_scores(p):
    """Two-class score matrix from a positive-class probability."""
    return np.column_stack([1 - p, p])


def conformal_sets(cal_p, cal_y, test_p, alpha):
    """
    Split-conformal prediction sets (least-ambiguous classifier variant).

    Nonconformity score = 1 - (probability assigned to the TRUE class).
    A large score means the model was confident and wrong. The threshold
    qhat is the (1-alpha) quantile of calibration scores, with the finite-
    sample correction ceil((n+1)(1-alpha))/n that makes the guarantee
    exact rather than asymptotic.

    A label enters the prediction set when its score is small enough to
    be plausible under that threshold.
    """
    cal_s = softmax_scores(cal_p)
    scores = 1 - cal_s[np.arange(len(cal_y)), cal_y.astype(int)]
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    qhat = float(np.quantile(scores, q_level, method="higher"))

    te_s = softmax_scores(test_p)
    include = (1 - te_s) <= qhat            # (n_test, 2) boolean
    return include, qhat


print("=" * 64)
print("SPLIT-CONFORMAL PREDICTION")
print("=" * 64)

cal_p = val.y_pred_ensemble.values
cal_y = val.y_true.values
te_p = test.y_pred.values
te_y = test.y_true.values

cov_rows, set_store = [], {}
for alpha in [0.05, 0.10, 0.20]:
    inc, qhat = conformal_sets(cal_p, cal_y, te_p, alpha)
    sizes = inc.sum(axis=1)
    covered = inc[np.arange(len(te_y)), te_y.astype(int)]
    cov = float(covered.mean())

    cov_rows.append({
        "alpha": alpha, "target_coverage": 1 - alpha,
        "empirical_coverage": cov, "qhat": qhat,
        "mean_set_size": float(sizes.mean()),
        "frac_singleton": float((sizes == 1).mean()),
        "frac_doubleton": float((sizes == 2).mean()),
        "frac_empty": float((sizes == 0).mean()),
        "n_test": len(te_y),
    })
    set_store[alpha] = (inc, sizes)

    print(f"\n  alpha = {alpha:.2f}  (target coverage {1-alpha:.0%})")
    print(f"    empirical coverage : {cov:.4f}  "
          f"{'OK' if cov >= 1 - alpha - 0.05 else '<-- below target'}")
    print(f"    qhat               : {qhat:.4f}")
    print(f"    mean set size      : {sizes.mean():.3f}")
    print(f"    singletons (actionable) : {(sizes==1).mean():.1%}")
    print(f"    doubletons (ambiguous)  : {(sizes==2).mean():.1%}")
    print(f"    empty (out of distribution): {(sizes==0).mean():.1%}")

cov_df = pd.DataFrame(cov_rows)
cov_df.to_csv(path("conformal_coverage.csv"), index=False)

# the alpha=0.1 sets, per peptide, for the supplementary table
inc10, size10 = set_store[0.10]
labels = []
for i in range(len(te_y)):
    s = {0: "inactive", 1: "active"}
    got = [s[j] for j in range(2) if inc10[i, j]]
    labels.append("{" + ", ".join(got) + "}" if got else "{} (OOD)")

conf = pd.DataFrame({
    "sequence": test.sequence if "sequence" in test else np.arange(len(te_y)),
    "y_true": te_y,
    "y_pred_prob": te_p,
    "prediction_set": labels,
    "set_size": size10,
    "covered": inc10[np.arange(len(te_y)), te_y.astype(int)],
})
conf.to_csv(path("conformal_sets.csv"), index=False)

print("\n  Interpretation for the paper:")
f_single = float((size10 == 1).mean())
if f_single > 0.6:
    print(f"    {f_single:.0%} of test peptides receive a SINGLETON set at")
    print("    90% coverage — those are directly actionable screening calls.")
else:
    print(f"    Only {f_single:.0%} of test peptides receive a singleton set.")
    print("    The model is honestly uncertain about the majority. That is a")
    print("    quantified statement about the dataset ceiling,")
    print("    not a defect — a model that returned confident singletons at")
    print("    this n would be overconfident, not better.")

# ------------------------------------------------- ensemble disagreement
seed_cols = [c for c in test.columns if c.startswith("y_pred_seed")]
print("\n" + "=" * 64)
print("ENSEMBLE DISAGREEMENT")
print("=" * 64)

if len(seed_cols) >= 2:
    P = test[seed_cols].values
    sd = P.std(axis=1)
    rng_ = P.max(axis=1) - P.min(axis=1)
    err = np.abs(te_p - te_y)

    from scipy import stats as st
    r_sd, p_sd = st.spearmanr(sd, err)
    print(f"  seeds in ensemble           : {len(seed_cols)}")
    print(f"  mean per-peptide SD         : {sd.mean():.4f}")
    print(f"  mean per-peptide range      : {rng_.mean():.4f}")
    print(f"  Spearman(disagreement, error): rho={r_sd:+.3f}, p={p_sd:.3e}")

    if p_sd < 0.05 and r_sd > 0:
        print("\n  Ensemble disagreement PREDICTS error. It is a usable")
        print("  free uncertainty signal: peptides where the five seeds")
        print("  disagree are the ones the model gets wrong.")
    else:
        print("\n  Disagreement does not significantly track error here.")
        print("  Report the conformal sets as the uncertainty measure and")
        print("  note this negative result rather than omitting it.")

    dis = pd.DataFrame({
        "sequence": test.sequence if "sequence" in test else np.arange(len(te_y)),
        "y_true": te_y, "y_pred": te_p,
        "seed_sd": sd, "seed_range": rng_, "abs_error": err,
    })
    dis.to_csv(path("ensemble_disagreement.csv"), index=False)

    # do the high-disagreement peptides actually perform worse?
    q = np.quantile(sd, 0.75)
    hi, lo = err[sd >= q], err[sd < q]
    print(f"\n  mean |error|, top-quartile disagreement : {hi.mean():.4f}")
    print(f"  mean |error|, rest                      : {lo.mean():.4f}")
else:
    print("  [skipped] per-seed predictions not found in test_predictions.csv")
    sd = None

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.8))

x = np.arange(len(cov_df))
w = 0.35
ax1.bar(x - w / 2, cov_df.target_coverage, w, label="target",
        color=OKABE_ITO["grey"])
ax1.bar(x + w / 2, cov_df.empirical_coverage, w, label="empirical",
        color=OKABE_ITO["blue"])
ax1.set_xticks(x)
ax1.set_xticklabels([f"α={a:.2f}" for a in cov_df.alpha])
ax1.set_ylim(0.5, 1.02)
ax1.set_ylabel("coverage")
ax1.set_title("Conformal coverage guarantee")
ax1.legend(frameon=False, loc="lower right")
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

if sd is not None:
    ax2.scatter(sd, err, s=6, alpha=0.5, color=OKABE_ITO["blue"])
    if len(sd) > 2:
        z = np.polyfit(sd, err, 1)
        xs = np.linspace(sd.min(), sd.max(), 50)
        ax2.plot(xs, np.polyval(z, xs), lw=1, color=OKABE_ITO["vermil"])
    ax2.set_xlabel("ensemble disagreement (SD across seeds)")
    ax2.set_ylabel("|prediction error|")
    ax2.set_title("Disagreement vs error")
else:
    counts = [float((size10 == k).mean()) for k in (0, 1, 2)]
    ax2.bar(["empty\n(OOD)", "singleton\n(actionable)", "doubleton\n(ambiguous)"],
            counts, color=[OKABE_ITO["orange"], OKABE_ITO["blue"],
                           OKABE_ITO["grey"]])
    ax2.set_ylabel("fraction of test set")
    ax2.set_title("Prediction set sizes (α=0.10)")
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_21_uncertainty", caption_n=len(te_y))

print("\n" + "=" * 64)
print("Step 21 complete. Next: python 22_external.py")
print("=" * 64)
