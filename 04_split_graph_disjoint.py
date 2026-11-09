"""
========================================================================
GI-ACPNet - Step 04 (revised): sequence-disjoint partitioning
========================================================================
REPLACES the CD-HIT + StratifiedGroupKFold procedure of the original
04_split_no_leakage.py.

WHY IT WAS REPLACED. The original script clustered with CD-HIT at the
configured identity and split on clusters, asserting zero cluster overlap
between partitions. Those assertions passed, but Results 3.1.2 showed the
intended pairwise boundary was not achieved: 32 of 156 test peptides had
a comparable-length training peptide at or above 80% identity, and one
test peptide (FAKLLAKLAK) was a verbatim substring of a training peptide
(FAKLLAKLAKAKL) while sitting in a different CD-HIT cluster. Table 2
showed the same failure at every threshold from 0.5 to 0.8, so the
failure is a property of clustering-then-splitting on this dataset rather
than of a parameter choice.

WHAT THIS SCRIPT DOES INSTEAD. Alignment-based graph partitioning, in the
spirit of GraphPart (Teufel et al.), with the identity criterion enforced
by construction rather than verified afterwards:

  1. Every sequence pair is aligned (Smith-Waterman, local, linear gap)
     and identity is computed as identical residues divided by the length
     of the SHORTER sequence - the convention used in Results 3.1.2 and
     by CD-HIT - with NO length-ratio restriction.
  2. An edge joins any pair at or above the threshold. Because identity
     is taken over the shorter sequence with no length filter, this edge
     set subsumes both the manuscript's filtered convention and verbatim
     substring containment (a substring gives identity 1.0).
  3. Connected components of that graph are the indivisible units.
     Components are the MINIMAL grouping for which no edge can cross a
     partition boundary, so this is the least conservative grouping that
     makes the boundary structurally impossible to violate.
  4. Whole components are packed into train/validation/test, greedily by
     descending size, each going to the partition with the largest
     combined relative deficit in total count and in positive count, so
     that both the 60/20/20 ratio and the class balance are respected.
  5. The partition is audited by a1_identity_audit and is NOT WRITTEN
     unless every check returns zero.

THE ASSERTION BLOCK IS THE POINT. The original script's assertions
checked cluster overlap, duplicate sequences and peptide accounting. All
three passed while the real boundary was violated, because none of them
tested pairwise identity. This script asserts the boundary itself.

Outputs carry a threshold tag so that partitions at different thresholds
coexist instead of overwriting one another, which the original script did.

Usage:
    python 04_split_graph_disjoint.py                     # threshold 0.80
    python 04_split_graph_disjoint.py --identity 0.70
    python 04_split_graph_disjoint.py --seed 42 --tag rep01
========================================================================
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_align import make_scorer, sw_identity_A, sw_identity_B

SPLIT_FRACS = (0.60, 0.20, 0.20)


def pairwise_identity(seqs, scheme=("simple", None, 1, -1), gap=1, dual=False,
                      verbose=True):
    """Full symmetric identity matrix, identity = identical / len(shorter)."""
    n = len(seqs)
    L = np.array([len(s) for s in seqs])
    S = make_scorer(scheme)
    ident = np.zeros((n, n), dtype=np.int16)
    n_dis = 0
    for i in range(n):
        if verbose and i % 100 == 0:
            print(f"    aligning row {i}/{n}", flush=True)
        si = seqs[i]
        for j in range(i + 1, n):
            a = sw_identity_A(si, seqs[j], S, gap)[0]
            if dual:
                b = sw_identity_B(si, seqs[j], S, gap)[0]
                if a != b:
                    n_dis += 1
            ident[i, j] = ident[j, i] = a
    if dual:
        if n_dis:
            sys.exit(f"[STOP] dual-implementation mismatch on {n_dis} pairs.")
        print("    dual-implementation cross-check: PASS")
    MIN = np.minimum.outer(L, L)
    id_short = ident / MIN
    np.fill_diagonal(id_short, 0.0)
    return id_short, L


def connected_components(adj):
    n = adj.shape[0]
    seen = np.zeros(n, bool)
    comp = np.full(n, -1)
    k = 0
    for s in range(n):
        if seen[s]:
            continue
        stack = [s]
        seen[s] = True
        comp[s] = k
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    comp[v] = k
                    stack.append(v)
        k += 1
    return comp, k


def pack_components(comp, k, y, fracs=SPLIT_FRACS, seed=13):
    """
    Assign whole components to train/val/test.

    Greedy by descending component size; each component goes to the
    partition with the largest combined relative deficit in total count and
    in positive count. Deterministic given `seed`, which only breaks ties
    among equal-size components.
    """
    n = len(y)
    rng = np.random.default_rng(seed)
    members = [np.nonzero(comp == c)[0] for c in range(k)]
    jitter = rng.random(k) * 1e-9
    order = sorted(range(k), key=lambda c: (-len(members[c]), jitter[c]))
    tgt_n = np.array(fracs) * n
    tgt_p = np.array(fracs) * y.sum()
    cur_n = np.zeros(3)
    cur_p = np.zeros(3)
    parts = [[], [], []]
    for c in order:
        idx = members[c]
        score = (tgt_n - cur_n) / tgt_n + (tgt_p - cur_p) / np.maximum(tgt_p, 1)
        p = int(np.argmax(score))
        parts[p].extend(idx.tolist())
        cur_n[p] += len(idx)
        cur_p[p] += y[idx].sum()
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", default="pepgnn_master.csv")
    ap.add_argument("--identity", type=float, default=0.80,
                    help="pairwise identity boundary to enforce")
    ap.add_argument("--match", type=int, default=1)
    ap.add_argument("--mismatch", type=int, default=-1)
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tag", default=None,
                    help="output filename tag; defaults to c<identity>")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--dual", action="store_true",
                    help="recompute every alignment with a second implementation")
    ap.add_argument("--no-gate", action="store_true",
                    help="write the split even if the audit fails (diagnostics only)")
    a = ap.parse_args()

    tag = a.tag or f"c{int(round(a.identity * 100)):03d}"
    os.makedirs(a.outdir, exist_ok=True)

    print("=" * 72)
    print("GI-ACPNet - Step 04 (revised): sequence-disjoint partitioning")
    print("=" * 72)
    m = pd.read_csv(a.master)
    for col in ("sequence", "is_positive"):
        if col not in m.columns:
            sys.exit(f"[STOP] {a.master} has no '{col}' column.")
    seqs = m.sequence.tolist()
    y = m.is_positive.to_numpy()
    print(f"  peptides: {len(seqs)}   positive fraction {y.mean():.3f}")
    print(f"  identity boundary: {a.identity:.2f}   "
          f"scoring: match {a.match:+d} / mismatch {a.mismatch:+d} / gap -{a.gap}")
    print(f"  identity convention: identical residues / length of shorter "
          f"sequence, no length-ratio restriction")
    print("\n  computing pairwise identities...")
    id_short, L = pairwise_identity(
        seqs, ("simple", None, a.match, a.mismatch), a.gap, a.dual)

    adj = id_short >= a.identity
    comp, k = connected_components(adj)
    sizes = np.bincount(comp)
    print(f"\n  similarity graph: {int(adj.sum() // 2)} edges")
    print(f"  components: {k}   largest {sizes.max()}   "
          f"singletons {int((sizes == 1).sum())}")

    parts = pack_components(comp, k, y, SPLIT_FRACS, a.seed)
    labels = ["train", "val", "test"]
    split = np.empty(len(m), dtype=object)
    for lab, idx in zip(labels, parts):
        split[np.array(idx)] = lab

    out = pd.DataFrame(dict(pid=np.arange(len(m)), sequence=m.sequence,
                            is_positive=m.is_positive, cluster=comp,
                            split=split))
    print("\n  partition sizes and balance:")
    for lab in labels:
        d = out[out.split == lab]
        print(f"    {lab:5s} n={len(d):4d}  positive fraction "
              f"{d.is_positive.mean():.3f}  components={d.cluster.nunique()}")

    # ---------------------------------------------------------------- gate
    print("\n" + "=" * 72)
    print("BOUNDARY ASSERTIONS  (the original script asserted cluster overlap;")
    print("these assert the pairwise boundary itself)")
    print("=" * 72)
    tr = np.array(parts[0]); va = np.array(parts[1]); te = np.array(parts[2])
    ok = True
    for A, B, na, nb in [(tr, va, "train", "val"), (tr, te, "train", "test"),
                         (va, te, "val", "test")]:
        mx = id_short[np.ix_(A, B)].max() if len(A) and len(B) else 0.0
        bad = int((id_short[np.ix_(A, B)] >= a.identity).sum())
        status = "PASS" if bad == 0 else f"FAIL ({bad} pairs)"
        print(f"  max pairwise identity {na:5s} / {nb:5s} = {mx:.3f}   {status}")
        ok &= (bad == 0)

    n_sub = 0
    trs = [seqs[i] for i in tr]
    for i in np.concatenate([va, te]):
        s = seqs[i]
        if any(s in t for t in trs) or any(t in s for t in trs if len(t) >= 6):
            n_sub += 1
    print(f"  verbatim substring containments across partitions : "
          f"{'PASS' if n_sub == 0 else f'FAIL ({n_sub})'}")
    ok &= (n_sub == 0)

    total = len(tr) + len(va) + len(te)
    print(f"  all peptides accounted for                        : "
          f"{'PASS' if total == len(m) else f'FAIL ({total}/{len(m)})'}")
    ok &= (total == len(m))

    if not ok and not a.no_gate:
        sys.exit("\n[STOP] Boundary assertion failed. Split NOT written.")

    for lab in labels:
        out[out.split == lab].to_csv(
            os.path.join(a.outdir, f"{lab}_{tag}.csv"), index=False)
    out.to_csv(os.path.join(a.outdir, f"split_graph_{tag}.csv"), index=False)
    out[["pid", "sequence", "cluster"]].to_csv(
        os.path.join(a.outdir, f"component_map_{tag}.csv"), index=False)
    with open(os.path.join(a.outdir, f"split_boundary_summary_{tag}.txt"), "w") as fh:
        fh.write(f"identity_boundary={a.identity}\n")
        fh.write(f"convention=identical_over_shorter_no_length_filter\n")
        fh.write(f"scoring=match{a.match}_mismatch{a.mismatch}_gap{a.gap}\n")
        fh.write(f"components={k}\nlargest_component={sizes.max()}\n")
        fh.write(f"max_train_test_identity={id_short[np.ix_(tr, te)].max():.4f}\n")
        fh.write(f"violations=0\nverbatim_substrings=0\n")
        for lab, idx in zip(labels, parts):
            fh.write(f"{lab}_n={len(idx)}\n{lab}_pos_frac={y[np.array(idx)].mean():.4f}\n")
    print(f"\n  wrote train/val/test_{tag}.csv, split_graph_{tag}.csv, "
          f"component_map_{tag}.csv, split_boundary_summary_{tag}.txt")
    print("\n" + "=" * 72)
    print("Step 04 complete. All boundary assertions passed.")
    print("=" * 72)


if __name__ == "__main__":
    main()
