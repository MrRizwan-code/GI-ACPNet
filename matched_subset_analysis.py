"""
Matched-subset analysis for source-database confounding (GI-ACPNet R2, Results 3.1.3, Table S3).

Positives and negatives in the benchmark come from different repositories and differ in
length. This script builds a length-matched subset of the test partition and re-evaluates
every method on it:

  1. Each active test peptide is paired with an inactive one whose length differs by at most
     2 residues. Among allowed pairs, the optimal one-to-one assignment (Hungarian algorithm)
     minimises the L1 distance between amino-acid compositions.
  2. AUROC is computed on the full test partition and on the matched subset for GI-ACPNet,
     all eleven baselines and a length-only rule (shorter = more likely active).
  3. Each baseline is compared with GI-ACPNet on the matched subset by DeLong's test, with
     Holm-Bonferroni correction across the eleven contrasts.
  4. A null for subset size alone: AUROC of GI-ACPNet on 2,000 random class-balanced subsets
     of the same size as the matched subset.

Inputs (from the reported run):  test_predictions.csv, baseline_predictions.csv
Usage:  python matched_subset_analysis.py <results_dir> [output_dir]
Outputs: matched_subset_methods.csv, matched_subset_pairs.csv, matched_subset_null.csv
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

AA = "ACDEFGHIKLMNPQRSTVWY"
CALIPER = 2          # maximum length difference within a pair (residues)
N_NULL = 2000        # random subsets for the size-only null
SEED = 13


def composition(s):
    return np.array([s.count(a) / len(s) for a in AA])


def delong(y, a, b):
    """Paired DeLong test for two correlated AUROCs. Returns (auc_a, auc_b, z, two-sided P)."""
    y = np.asarray(y); pos = y == 1; neg = ~pos
    def comps(s):
        X, Y = s[pos], s[neg]
        psi = (X[:, None] > Y[None]) + 0.5 * (X[:, None] == Y[None])
        return psi.mean(), psi.mean(1), psi.mean(0)
    A1, V10a, V01a = comps(np.asarray(a, float))
    A2, V10b, V01b = comps(np.asarray(b, float))
    m, n = pos.sum(), neg.sum()
    S = np.cov(np.vstack([V10a, V10b])) / m + np.cov(np.vstack([V01a, V01b])) / n
    z = (A1 - A2) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return A1, A2, z, 2 * stats.norm.sf(abs(z))


def holm(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p); out = np.empty(n); running = 0
    for i, j in enumerate(order):
        running = max(running, min(1, (n - i) * p[j])); out[j] = running
    return out


def main(res_dir, out_dir):
    bp = pd.read_csv(os.path.join(res_dir, "baseline_predictions.csv"))
    tp = pd.read_csv(os.path.join(res_dir, "test_predictions.csv"))
    assert np.allclose(bp["GI-ACPNet"], tp.y_pred) and np.allclose(bp.y_true, tp.y_true), \
        "row order of the two prediction files differs"
    bp["sequence"] = tp.sequence
    bp["length"] = bp.sequence.str.len()
    y = bp.y_true.astype(int)
    methods = [c for c in bp.columns if c not in ("y_true", "sequence", "length")]

    # 1. optimal length-calipered pairing
    P = bp[y == 1].reset_index(drop=True); N = bp[y == 0].reset_index(drop=True)
    D = np.abs(np.stack(P.sequence.map(composition))[:, None] -
               np.stack(N.sequence.map(composition))[None]).sum(2)
    allowed = np.abs(P.length.values[:, None] - N.length.values[None]) <= CALIPER
    cost = np.where(allowed, D, 1e6)
    r, c = linear_sum_assignment(cost)
    keep = cost[r, c] < 1e6; r, c = r[keep], c[keep]
    M = pd.concat([P.iloc[r], N.iloc[c]]); ym = M.y_true.astype(int)
    pairs = pd.DataFrame({"active": P.sequence.iloc[r].values, "inactive": N.sequence.iloc[c].values,
                          "len_active": P.length.iloc[r].values, "len_inactive": N.length.iloc[c].values,
                          "composition_L1": D[r, c]})

    # 2-3. AUROC full vs matched, DeLong vs GI-ACPNet
    rows = []
    for m in methods:
        full = roc_auc_score(y, bp[m]); matched = roc_auc_score(ym, M[m])
        p = np.nan if m == "GI-ACPNet" else delong(ym, M["GI-ACPNet"], M[m])[3]
        rows.append((m, full, matched, matched - full, p))
    rows.append(("Length-only rule", roc_auc_score(y, -bp.length), roc_auc_score(ym, -M.length),
                 roc_auc_score(ym, -M.length) - roc_auc_score(y, -bp.length), np.nan))
    R = pd.DataFrame(rows, columns=["method", "auroc_full", "auroc_matched", "change", "delong_p_vs_giacpnet"])
    idx = R.delong_p_vs_giacpnet.notna()
    R.loc[idx, "holm_p"] = holm(R.loc[idx, "delong_p_vs_giacpnet"].values)

    # 4. size-only null
    rng = np.random.default_rng(SEED); k = len(r)
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    null = [roc_auc_score(np.r_[np.ones(k), np.zeros(k)],
                          np.r_[bp["GI-ACPNet"].values[rng.choice(pi, k, replace=False)],
                                bp["GI-ACPNet"].values[rng.choice(ni, k, replace=False)]])
            for _ in range(N_NULL)]
    null = np.array(null)

    os.makedirs(out_dir, exist_ok=True)
    R.to_csv(os.path.join(out_dir, "matched_subset_methods.csv"), index=False)
    pairs.to_csv(os.path.join(out_dir, "matched_subset_pairs.csv"), index=False)
    pd.DataFrame({"auroc": null}).to_csv(os.path.join(out_dir, "matched_subset_null.csv"), index=False)

    comp_full = np.abs(np.stack(P.sequence.map(composition)).mean(0) - np.stack(N.sequence.map(composition)).mean(0)).sum()
    comp_m = np.abs(np.stack(P.iloc[r].sequence.map(composition)).mean(0) -
                    np.stack(N.iloc[c].sequence.map(composition)).mean(0)).sum()
    print(f"matched pairs: {k}")
    print(R.round(4).to_string(index=False))
    print(f"composition distance between classes (L1 of mean composition): full {comp_full:.3f}, matched {comp_m:.3f}")
    print(f"size-only null ({N_NULL} subsets of {k}+{k}): mean {null.mean():.3f}, "
          f"2.5-97.5% {np.percentile(null, 2.5):.3f} to {np.percentile(null, 97.5):.3f}, "
          f"draws below matched value: {(null < R.auroc_matched[R.method == 'GI-ACPNet'].item()).sum()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
