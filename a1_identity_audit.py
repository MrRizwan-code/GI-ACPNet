"""
========================================================================
GI-ACPNet - Step A1: direct cross-partition sequence-identity audit
========================================================================
WHY THIS EXISTS. Cluster-disjointness is a property of the clustering, not
a guarantee about individual sequence pairs. Results 3.1.2 of the
manuscript showed that CD-HIT cluster-disjoint partitioning did not
deliver the intended pairwise identity boundary. This script measures the
boundary directly, and is intended to be used two ways:

  1. as the reported audit (Results 3.1.2, Table 2, Figure S1), and
  2. as a HARD GATE on any newly constructed partition: a split that does
     not pass this audit must not be used.

WHAT IT MEASURES. Three quantities, because they answer different
questions and the manuscript currently mixes two of them:

  (a) identity_shorter  = identical residues / length of shorter sequence
      restricted to pairs whose length ratio is >= --min-length-ratio.
      This is the manuscript's violation-counting convention.

  (b) identity_shorter, UNFILTERED. The manuscript's reported mean and
      median nearest-training identity correspond to this variant, not to
      (a). Reported separately so the two are never conflated again.

  (c) test_coverage = identical residues / length of the TEST peptide,
      unfiltered. This is the leakage-relevant quantity: it asks how much
      of the test peptide the model has already seen, and it does not let
      a short test peptide contained in a long training peptide escape
      through a length-ratio filter.

  (d) verbatim substring containment. No alignment and no scoring
      parameters are involved, so this result cannot be disputed on
      methodological grounds.

ALIGNMENT. Smith-Waterman local alignment, linear gap penalty. Default
scoring is match +1 / mismatch -1 / gap -1, which reproduces the
manuscript's published counts exactly (32/18/4 at the 0.8 partition);
the manuscript does not state its scoring parameters, so they are made
explicit here.

DUAL COMPUTATION. --dual recomputes every alignment with a second,
independently written implementation and fails loudly on any
disagreement. Use it whenever the result will be reported or relied on.

Usage:
    python a1_identity_audit.py --split split_clustered.csv --dual
    python a1_identity_audit.py --split new_split.csv --gate 0.80 --dual

Exit status is 1 if --gate is given and any violation remains, so this
can be wired directly into a pipeline.
========================================================================
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_align import make_scorer, sw_identity_A, sw_identity_B


def audit(split_csv, min_length_ratio=0.8, scheme=("simple", None, 1, -1),
          gap=1, dual=False, train_label="train", test_label="test"):
    df = pd.read_csv(split_csv)
    for col in ("sequence", "split"):
        if col not in df.columns:
            sys.exit(f"[STOP] {split_csv} has no '{col}' column.")
    tr = df[df.split == train_label].sequence.tolist()
    te = df[df.split == test_label].sequence.tolist()
    if not tr or not te:
        sys.exit(f"[STOP] empty train or test partition in {split_csv}")
    S = make_scorer(scheme)

    n = len(te)
    near_filt = np.zeros(n)
    near_unfilt = np.zeros(n)
    coverage = np.zeros(n)
    partner_filt = [None] * n
    partner_cov = [None] * n
    n_pairs = 0
    n_disagree = 0

    for i, a in enumerate(te):
        bf = bu = bc = 0.0
        pf = pc = None
        la = len(a)
        for b in tr:
            ident, _, score = sw_identity_A(a, b, S, gap)
            if dual:
                identB, _, scoreB = sw_identity_B(a, b, S, gap)
                if identB != ident or scoreB != score:
                    n_disagree += 1
            n_pairs += 1
            lb = len(b)
            v_short = ident / min(la, lb)
            v_cov = ident / la
            if v_short > bu:
                bu = v_short
            if v_cov > bc:
                bc = v_cov
                pc = b
            if min(la, lb) / max(la, lb) >= min_length_ratio:
                if v_short > bf:
                    bf = v_short
                    pf = b
        near_filt[i] = bf
        near_unfilt[i] = bu
        coverage[i] = bc
        partner_filt[i] = pf
        partner_cov[i] = pc

    # (d) verbatim substring containment - no alignment involved
    verbatim = []
    for a in te:
        for b in tr:
            if a in b:
                verbatim.append((a, b, len(a), len(b)))
                break

    per_peptide = pd.DataFrame(dict(
        test_seq=te,
        nearest_identity_filtered=near_filt,
        nearest_identity_unfiltered=near_unfilt,
        test_coverage=coverage,
        nearest_partner_filtered=partner_filt,
        nearest_partner_by_coverage=partner_cov,
    ))
    return dict(per_peptide=per_peptide, verbatim=verbatim, n_pairs=n_pairs,
                n_disagree=n_disagree, n_train=len(tr), n_test=len(te),
                dual=dual)


def report(res, gate=None, min_length_ratio=0.8):
    pp = res["per_peptide"]
    f = pp.nearest_identity_filtered.to_numpy()
    u = pp.nearest_identity_unfiltered.to_numpy()
    c = pp.test_coverage.to_numpy()
    print("=" * 78)
    print("CROSS-PARTITION SEQUENCE-IDENTITY AUDIT")
    print("=" * 78)
    print(f"  train n = {res['n_train']}   test n = {res['n_test']}   "
          f"pairs aligned = {res['n_pairs']:,}")
    if res["dual"]:
        status = "PASS" if res["n_disagree"] == 0 else f"FAIL ({res['n_disagree']})"
        print(f"  dual-implementation cross-check            : {status}")
        if res["n_disagree"]:
            sys.exit("[STOP] the two implementations disagree; do not trust these numbers.")
    print()

    def line(tag, x):
        print(f"  {tag:<46s} >=80%: {int((x >= 0.8).sum()):3d}   "
              f">=90%: {int((x >= 0.9).sum()):3d}   =100%: {int((x >= 0.99999).sum()):3d}   "
              f"max {x.max():.3f}  mean {x.mean():.3f}  median {np.median(x):.3f}")

    line(f"(a) identity/shorter, ratio>={min_length_ratio}", f)
    line("(b) identity/shorter, unfiltered", u)
    line("(c) test-peptide coverage, unfiltered", c)
    print()
    v = res["verbatim"]
    print(f"  (d) test peptides that are a VERBATIM SUBSTRING of a training peptide: {len(v)}")
    for a, b, la, lb in v:
        r = la / lb
        tag = "counted under (a)" if r >= min_length_ratio else \
              f"NOT counted under (a) - length ratio {r:.2f} < {min_length_ratio}"
        print(f"        {a:<18s} in {b:<22s}  {la}/{lb}  {tag}")
    print("=" * 78)

    if gate is not None:
        bad_a = int((f >= gate).sum())
        bad_c = int((c >= gate).sum())
        n_v = len(v)
        print(f"\nGATE at {gate:.2f}:")
        print(f"  violations under (a) filtered convention : {bad_a}")
        print(f"  violations under (c) leakage coverage    : {bad_c}")
        print(f"  verbatim substring containments          : {n_v}")
        if bad_a == 0 and bad_c == 0 and n_v == 0:
            print("\n  GATE PASSED - partition is sequence-disjoint under all three definitions.")
            return 0
        print("\n  GATE FAILED - this partition must not be used.")
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True,
                    help="CSV with 'sequence' and 'split' columns")
    ap.add_argument("--min-length-ratio", type=float, default=0.8)
    ap.add_argument("--match", type=int, default=1)
    ap.add_argument("--mismatch", type=int, default=-1)
    ap.add_argument("--gap", type=int, default=1, help="linear gap penalty (positive)")
    ap.add_argument("--blosum62", action="store_true")
    ap.add_argument("--dual", action="store_true",
                    help="recompute every alignment with a second implementation")
    ap.add_argument("--gate", type=float, default=None,
                    help="fail (exit 1) if any violation at or above this identity remains")
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args()
    scheme = ("blosum62",) if a.blosum62 else ("simple", None, a.match, a.mismatch)
    res = audit(a.split, a.min_length_ratio, scheme, a.gap, a.dual)
    code = report(res, a.gate, a.min_length_ratio)
    if a.out_prefix:
        res["per_peptide"].to_csv(f"{a.out_prefix}_per_test_peptide.csv", index=False)
        pd.DataFrame(res["verbatim"],
                     columns=["test_seq", "train_seq", "len_test", "len_train"]
                     ).to_csv(f"{a.out_prefix}_verbatim_substrings.csv", index=False)
        print(f"\nwrote {a.out_prefix}_per_test_peptide.csv and "
              f"{a.out_prefix}_verbatim_substrings.csv")
    sys.exit(code)


if __name__ == "__main__":
    main()
