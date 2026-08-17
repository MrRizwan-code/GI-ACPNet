"""
========================================================================
GI-ACPNet — Step 02: clean and merge -> pepgnn_master.csv
========================================================================
Turns the raw fetch into the single table every downstream step reads.

Cleaning rules, all of them deliberate:
  - uppercase, strip whitespace
  - keep only the 20 standard amino acids (drop X, B, Z, U, O and any
    sequence containing them — ESM-2 handles them poorly and there are
    few enough that dropping is cleaner than imputing)
  - length window 5-50 residues (ACPs are short; longer entries are
    usually protein fragments, and graphs of 200+ residues blow up the
    edge count for no benefit)
  - de-duplicate on sequence
  - if a sequence appears as BOTH positive and negative, DROP IT. It is
    unresolvable and keeping it teaches the model noise. The count is
    reported, not hidden.

Per-organ labels (y_colon, y_liver, y_stomach, y_pancreas) are carried
through for the limitations section only. The paper is single-task:
"active against ANY GI cancer". Stomach and pancreas are too data-limited
for per-tissue tasks (per-tissue macro-AUROC 0.592, stomach had 8 test
positives) — that gets one sentence in limitations and no figure.

Optional subsampling, used ONLY if step 01's class-balance guard tripped:
    python 02_clean_merge.py --subsample-positives 0.62
It subsamples positives (seeded, reproducible) to hit a target positive
fraction, and records what it did in the output.

Inputs:  cancerppd2_gi_positives.csv, acpdl_negatives.fasta
Outputs: pepgnn_master.csv, plot_02_class_balance_and_lengths.png/pdf
========================================================================
"""
import argparse

import numpy as np
import pandas as pd

from config import (banner, path, require, savefig, fig_style, AA20,
                    OKABE_ITO, W_DOUBLE, POS_FRAC_WARN)

ap = argparse.ArgumentParser()
ap.add_argument("--subsample-positives", type=float, default=None,
                metavar="FRAC",
                help="target positive fraction, e.g. 0.62. Only use if "
                     "step 01 warned about class balance.")
ap.add_argument("--min-len", type=int, default=5)
ap.add_argument("--max-len", type=int, default=50)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

banner("02", "clean and merge")
fig_style()
require("cancerppd2_gi_positives.csv", "acpdl_negatives.fasta")

VALID = set(AA20)


def clean_seq(s):
    """Return the cleaned sequence, or None if it fails the rules."""
    if not isinstance(s, str):
        return None
    s = "".join(s.split()).upper()
    if not s or not set(s).issubset(VALID):
        return None
    if not (args.min_len <= len(s) <= args.max_len):
        return None
    return s


# ------------------------------------------------------------ positives
raw = pd.read_csv(path("cancerppd2_gi_positives.csv"))
print(f"positives raw records      : {len(raw)}")

raw["clean"] = raw["seq"].apply(clean_seq)
dropped_pos = raw["clean"].isna().sum()
raw = raw.dropna(subset=["clean"])
print(f"  dropped (non-standard AA, length window): {dropped_pos}")

organ_col = "organ" if "organ" in raw.columns else None
pos_records = []
for seq, grp in raw.groupby("clean"):
    organs = set(grp[organ_col].dropna()) if organ_col else set()
    axes = set(grp["query_axis"].dropna()) if "query_axis" in grp else set()
    pos_records.append({
        "sequence": seq,
        "is_positive": 1,
        "source": "CancerPPD2",
        "found_by": "+".join(sorted(axes)) if axes else "unknown",
        "y_colon": int("colon" in organs),
        "y_liver": int("liver" in organs),
        "y_stomach": int("stomach" in organs),
        "y_pancreas": int("pancreas" in organs),
    })
pos = pd.DataFrame(pos_records)
print(f"unique clean positives     : {len(pos)}")

# ------------------------------------------------------------ negatives
neg_seqs = []
with open(path("acpdl_negatives.fasta")) as fh:
    for line in fh:
        line = line.strip()
        if line and not line.startswith(">"):
            c = clean_seq(line)
            if c:
                neg_seqs.append(c)
neg_seqs = sorted(set(neg_seqs))
neg = pd.DataFrame({
    "sequence": neg_seqs,
    "is_positive": 0,
    "source": "ACP-DL",
    "found_by": "acpdl",
    "y_colon": 0, "y_liver": 0, "y_stomach": 0, "y_pancreas": 0,
})
print(f"unique clean negatives     : {len(neg)}")

# ------------------------------------------------------------- conflicts
conflict = set(pos.sequence) & set(neg.sequence)
if conflict:
    print(f"\n  [!] {len(conflict)} sequence(s) labelled BOTH positive and")
    print("      negative. Dropping from both — the label is unresolvable")
    print("      and keeping it teaches the model noise.")
    pos = pos[~pos.sequence.isin(conflict)]
    neg = neg[~neg.sequence.isin(conflict)]

master = pd.concat([pos, neg], ignore_index=True)
master["length"] = master.sequence.str.len()

# --------------------------------------------------------- subsampling
subsample_note = "none"
if args.subsample_positives is not None:
    target = args.subsample_positives
    n_neg = int((master.is_positive == 0).sum())
    n_pos_target = int(round(target * n_neg / (1 - target)))
    n_pos_now = int((master.is_positive == 1).sum())
    if n_pos_target < n_pos_now:
        rng = np.random.default_rng(args.seed)
        pos_idx = master.index[master.is_positive == 1].to_numpy()
        keep = rng.choice(pos_idx, size=n_pos_target, replace=False)
        drop = set(pos_idx) - set(keep)
        master = master.drop(index=list(drop)).reset_index(drop=True)
        subsample_note = (f"positives subsampled {n_pos_now} -> {n_pos_target} "
                          f"(seed {args.seed}) to reach pos_frac {target:.2f}")
        print(f"\n  SUBSAMPLED: {subsample_note}")
        print("  State this in the paper. Do not report it as if the")
        print("  dataset came out this way naturally.")
    else:
        print(f"\n  --subsample-positives {target} requested but current "
              f"fraction is already at or below it. No action taken.")

master = master.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
master.to_csv(path("pepgnn_master.csv"), index=False)

# ------------------------------------------------------------- summary
n_pos = int((master.is_positive == 1).sum())
n_neg = int((master.is_positive == 0).sum())
pos_frac = n_pos / len(master)

print("\n" + "=" * 64)
print("MASTER DATASET")
print("=" * 64)
print(f"  total peptides    : {len(master)}")
print(f"  positives         : {n_pos}")
print(f"  negatives         : {n_neg}")
print(f"  positive fraction : {pos_frac:.3f}")
print(f"  length min/median/max : {master.length.min()} / "
      f"{int(master.length.median())} / {master.length.max()}")
print(f"  subsampling       : {subsample_note}")

if "found_by" in master.columns:
    print("\n  positives by discovery axis:")
    for k, v in master[master.is_positive == 1].found_by.value_counts().items():
        print(f"    {k:22s} {v:5d}")

print("\n  per-organ positive counts (limitations section only —")
print("  the paper is single-task, ANY GI cancer):")
for organ in ["colon", "liver", "stomach", "pancreas"]:
    print(f"    {organ:10s} {int(master[f'y_{organ}'].sum()):5d}")

if pos_frac > POS_FRAC_WARN:
    print(f"\n  *** WARNING — positive fraction {pos_frac:.3f} exceeds "
          f"{POS_FRAC_WARN:.2f}. ***")
    print("  Re-run with --subsample-positives, or source more negatives.")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

bars = ax1.bar(["active", "inactive"], [n_pos, n_neg],
               color=[OKABE_ITO["blue"], OKABE_ITO["vermil"]])
for b, v in zip(bars, [n_pos, n_neg]):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), str(v),
             ha="center", va="bottom", fontsize=7)
ax1.set_ylabel("peptides")
ax1.set_title(f"Class balance (positive fraction {pos_frac:.3f})")
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

bins = np.arange(args.min_len, args.max_len + 2) - 0.5
ax2.hist([master.loc[master.is_positive == 1, "length"],
          master.loc[master.is_positive == 0, "length"]],
         bins=bins, stacked=True, label=["active", "inactive"],
         color=[OKABE_ITO["blue"], OKABE_ITO["vermil"]])
ax2.set_xlabel("peptide length (residues)")
ax2.set_ylabel("count")
ax2.set_title("Length distribution")
ax2.legend(frameon=False)
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_02_class_balance_and_lengths", caption_n=len(master))

print("\n" + "=" * 64)
print("Step 02 complete. Saved pepgnn_master.csv")
print("  Next: python 03_build_graphs.py   (GPU, run under tmux)")
print("=" * 64)
