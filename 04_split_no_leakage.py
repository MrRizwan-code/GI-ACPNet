"""
========================================================================
GI-ACPNet - Step 04: homology-controlled splits (CD-HIT + StratifiedGroupKFold)
========================================================================
Builds the homology-controlled partition used for all reported results,
and a conventional random partition for comparison.

THE PROBLEM. ACP datasets contain many near-identical analogues, for
example the same peptide with a single substitution. Under a RANDOM
split, analogue A can land in train while analogue A' lands in test, so
part of the measured test performance may reflect recall of a training
neighbour rather than generalisation.

THE APPROACH. Cluster at the configured sequence identity with CD-HIT,
then split on CLUSTERS rather than on sequences, so every member of a
cluster is assigned to the same partition. StratifiedGroupKFold keeps
the positive fraction balanced across partitions while respecting
cluster boundaries.

THE ASSERTIONS. The script asserts zero cluster overlap between
train, val and test and refuses to write the split if any assertion
fails.

ALSO BUILDS A RANDOM SPLIT. The identical data is partitioned a second
time at random, in the same proportions and without regard to sequence
identity, and saved separately as split_random.csv. This supports the
clustered-versus-random comparison reported in the manuscript, where the
two partitions gave essentially equal performance (AUROC 0.9206 and
0.9123). The script also records how many random-split test peptides
share a cluster with training, which quantifies the leakage the random
protocol admits irrespective of its effect on the score.

Note that cluster-disjointness does not by itself constrain individual
sequence pairs. The manuscript reports a direct pairwise identity audit
of the resulting partitions.

Inputs:  pepgnn_master.csv
Outputs: cluster_map.csv, split_clustered.csv, split_random.csv,
         train.csv, val.csv, test.csv,
         plot_04_split_and_leakage.png/pdf
========================================================================
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from config import (banner, path, require, savefig, fig_style, CDHIT_IDENTITY,
                    SPLIT_FRACS, SEEDS, OKABE_ITO, W_DOUBLE)

banner("04", "leakage-free splits")
fig_style()
require("pepgnn_master.csv")

SEED = SEEDS[0]
master = pd.read_csv(path("pepgnn_master.csv")).reset_index(drop=True)
master["pid"] = master.index
print(f"peptides: {len(master)}  "
      f"(positive fraction {master.is_positive.mean():.3f})\n")

# ------------------------------------------------------------- CD-HIT
if not shutil.which("cd-hit"):
    print("[STOP] cd-hit is not on PATH.")
    print("  Install it:  apt-get install -y cd-hit")
    print("           or: conda install -c bioconda cd-hit")
    print("  Clustering is required for the homology-controlled split.")
    print("  Do not substitute a random split here.")
    sys.exit(1)

fasta_in = path("all_peptides.fasta")
with open(fasta_in, "w") as fh:
    for pid, seq in zip(master.pid, master.sequence):
        fh.write(f">{pid}\n{seq}\n")

# word size must shrink with identity threshold or CD-HIT refuses to run
n_word = 5 if CDHIT_IDENTITY >= 0.7 else 4 if CDHIT_IDENTITY >= 0.6 else 3
out_prefix = path("cdhit_out")
cmd = (f"cd-hit -i {fasta_in} -o {out_prefix} -c {CDHIT_IDENTITY} "
       f"-n {n_word} -M 4000 -T 4 -d 0 -l 4")
print(f"running CD-HIT at {CDHIT_IDENTITY:.0%} identity...")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:])
    print(r.stderr[-2000:])
    sys.exit("[STOP] cd-hit failed.")

# ---------------------------------------------------- parse .clstr file
clusters = {}
cid = -1
with open(out_prefix + ".clstr") as fh:
    for line in fh:
        line = line.strip()
        if line.startswith(">Cluster"):
            cid = int(line.split()[1])
        elif line:
            name = line.split(">")[1].split("...")[0].strip()
            clusters[int(name)] = cid

master["cluster"] = master.pid.map(clusters)
missing = master.cluster.isna().sum()
if missing:
    # CD-HIT drops sequences below -l; give them singleton clusters so
    # nothing is silently lost
    start = int(master.cluster.max() or 0) + 1
    fill = {pid: start + i for i, pid in
            enumerate(master.loc[master.cluster.isna(), "pid"])}
    master["cluster"] = master.cluster.fillna(master.pid.map(fill))
    print(f"  [note] {missing} short sequence(s) assigned singleton clusters")
master["cluster"] = master.cluster.astype(int)

n_clusters = master.cluster.nunique()
print(f"  clusters: {n_clusters} (from {len(master)} peptides, "
      f"reduction {1 - n_clusters / len(master):.1%})")
master[["pid", "sequence", "cluster"]].to_csv(path("cluster_map.csv"),
                                              index=False)

sizes = master.cluster.value_counts()
print(f"  largest cluster: {sizes.max()} peptides")
print(f"  singletons     : {int((sizes == 1).sum())} "
      f"({(sizes == 1).mean():.1%} of clusters)")


# ------------------------------------------------- clustered split
def grouped_split(df, fracs, seed):
    """
    Split on clusters, stratified on label.

    Done as two nested StratifiedGroupKFold passes: first peel off test,
    then split the remainder into train and val. Using k = round(1/frac)
    makes the fold size match the requested fraction.
    """
    tr_f, va_f, te_f = fracs
    k_test = max(2, int(round(1 / te_f)))
    sgkf = StratifiedGroupKFold(n_splits=k_test, shuffle=True,
                                random_state=seed)
    rest_i, test_i = next(sgkf.split(df, df.is_positive, groups=df.cluster))
    rest = df.iloc[rest_i]

    va_rel = va_f / (tr_f + va_f)
    k_val = max(2, int(round(1 / va_rel)))
    sgkf2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True,
                                 random_state=seed)
    tr_i, va_i = next(sgkf2.split(rest, rest.is_positive, groups=rest.cluster))
    return rest.iloc[tr_i], rest.iloc[va_i], df.iloc[test_i]


train, val, test = grouped_split(master, SPLIT_FRACS, SEED)

# ------------------------------------------------------- ASSERTIONS
print("\n" + "=" * 64)
print("LEAKAGE ASSERTIONS")
print("=" * 64)
c_tr, c_va, c_te = set(train.cluster), set(val.cluster), set(test.cluster)
ok = True
for a, b, na, nb in [(c_tr, c_va, "train", "val"),
                     (c_tr, c_te, "train", "test"),
                     (c_va, c_te, "val", "test")]:
    inter = a & b
    status = "PASS" if not inter else f"FAIL ({len(inter)} shared)"
    print(f"  cluster overlap {na:5s} / {nb:5s} : {status}")
    ok &= not inter

s_tr, s_te = set(train.sequence), set(test.sequence)
dup = s_tr & s_te
print(f"  identical sequences train / test : "
      f"{'PASS' if not dup else f'FAIL ({len(dup)})'}")
ok &= not dup

total = len(train) + len(val) + len(test)
print(f"  all peptides accounted for       : "
      f"{'PASS' if total == len(master) else f'FAIL ({total}/{len(master)})'}")
ok &= (total == len(master))

if not ok:
    sys.exit("\n[STOP] Leakage assertion failed. Split NOT written.")

for name, d in [("train", train), ("val", val), ("test", test)]:
    d.to_csv(path(f"{name}.csv"), index=False)

split_col = pd.Series("train", index=master.index)
split_col[master.pid.isin(val.pid)] = "val"
split_col[master.pid.isin(test.pid)] = "test"
master["split"] = split_col.values
master[["pid", "sequence", "is_positive", "cluster", "split"]].to_csv(
    path("split_clustered.csv"), index=False)

print("\n  split sizes and balance:")
for name, d in [("train", train), ("val", val), ("test", test)]:
    print(f"    {name:5s} n={len(d):4d}  positive fraction "
          f"{d.is_positive.mean():.3f}  clusters={d.cluster.nunique()}")

# --------------------------------------------------- random split
print("\n" + "=" * 64)
print("RANDOM SPLIT - for the clustered-versus-random comparison")
print("=" * 64)
print("Identical data, identical proportions, split at random with no")
print("regard for sequence identity, as in conventional protocols.")
print("Both partitions are evaluated and reported side by side.\n")

r_rest, r_test = train_test_split(
    master, test_size=SPLIT_FRACS[2], stratify=master.is_positive,
    random_state=SEED)
r_train, r_val = train_test_split(
    r_rest, test_size=SPLIT_FRACS[1] / (SPLIT_FRACS[0] + SPLIT_FRACS[1]),
    stratify=r_rest.is_positive, random_state=SEED)

rand_col = pd.Series("train", index=master.index)
rand_col[master.pid.isin(r_val.pid)] = "val"
rand_col[master.pid.isin(r_test.pid)] = "test"
master["split_random"] = rand_col.values
master[["pid", "sequence", "is_positive", "cluster", "split_random"]].rename(
    columns={"split_random": "split"}).to_csv(path("split_random.csv"),
                                              index=False)

# quantify how much leakage the random split actually admits
rt_clusters = set(r_train.cluster)
leaked = sum(1 for c in r_test.cluster if c in rt_clusters)
leak_frac = leaked / len(r_test)
print(f"  random-split test peptides sharing a cluster with train:")
print(f"    {leaked} / {len(r_test)}  ({leak_frac:.1%})")
print("\n  Those test peptides have a near-identical counterpart in the")
print("  training partition, so the random protocol admits homology")
print("  leakage. Whether that leakage changes the score is a separate")
print("  question, measured by evaluating both partitions.")

with open(path("split_leakage_summary.txt"), "w") as fh:
    fh.write(f"clustered_split_cluster_overlap=0\n")
    fh.write(f"random_split_test_leaked={leaked}\n")
    fh.write(f"random_split_test_n={len(r_test)}\n")
    fh.write(f"random_split_leak_fraction={leak_frac:.4f}\n")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

names = ["train", "val", "test"]
pos = [int(d.is_positive.sum()) for d in (train, val, test)]
neg = [len(d) - p for d, p in zip((train, val, test), pos)]
ax1.bar(names, pos, color=OKABE_ITO["blue"], label="active")
ax1.bar(names, neg, bottom=pos, color=OKABE_ITO["vermil"], label="inactive")
for i, (p, n) in enumerate(zip(pos, neg)):
    ax1.text(i, p + n, f"{p + n}\n{p / (p + n):.2f}", ha="center",
             va="bottom", fontsize=6)
ax1.set_ylabel("peptides")
ax1.set_title("Clustered split (fraction = positive)")
ax1.legend(frameon=False, loc="lower right")
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

ax2.bar(["clustered\nsplit", "random\nsplit"], [0.0, leak_frac * 100],
        color=[OKABE_ITO["green"], OKABE_ITO["vermil"]])
ax2.set_ylabel("test peptides with a\ntrain-set analogue (%)")
ax2.set_title("Leakage admitted by split strategy")
ax2.text(0, 1.5, "0%", ha="center", fontsize=7)
ax2.text(1, leak_frac * 100 + 1.5, f"{leak_frac:.1%}", ha="center", fontsize=7)
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_04_split_and_leakage", caption_n=len(master))

print("\n" + "=" * 64)
print("Step 04 complete. All leakage assertions passed.")
print("  Next: python 05_model.py   (defines architecture, trains nothing)")
print("=" * 64)
