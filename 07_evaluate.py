"""
========================================================================
GI-ACPNet — Step 07: locked test evaluation  *** RUN ONCE ***
========================================================================
This is the only script that touches the test set.

WHY "RUN ONCE" IS A REAL RULE, not a stylistic preference. Every time you
look at test performance and then change something — the threshold, the
architecture, the seed count, which ensemble members to keep — you have
used the test set for selection. Do that a few times and your test AUROC
is a validation AUROC wearing a disguise, and the honest-evaluation
argument that this whole paper rests on collapses.

So this script:
  - reads the MCC-optimal threshold from VALIDATION, never re-tuning it
    on test
  - writes a lock file the first time it runs
  - refuses to run again unless you pass --i-know-what-im-doing, and
    prints what re-running costs you if you do

Everything selectable was already selected: depth and width in step 06
phase 1, the ensemble members in phase 2, the threshold on validation.

REFERENCE for sanity-checking. Numbers close to these mean the pipeline
is behaving; numbers far above should make you suspicious of leakage
before you celebrate:
    AUROC 0.921 (95% CI 0.876-0.955), AUPRC 0.936

Inputs:  graphs.pt, split_*.csv, model_seed*.pt,
         ensemble_val_predictions*.csv
Outputs: test_metrics.csv, test_predictions.csv, model_cis.csv,
         plot_07_roc_pr.png/pdf
========================================================================
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve, precision_recall_curve
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    BATCH_TRAIN, DROPOUT, OURS, OKABE_ITO, W_DOUBLE,
                    N_BOOTSTRAP)
from model_utils import (load_split_graphs, make_phys_tensor, evaluate_model,
                         mcc_optimal_threshold, full_metrics, bootstrap_ci)
from _05_model_import import GIACPNet, N_PHYS

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["clustered", "random"], default="clustered")
ap.add_argument("--i-know-what-im-doing", action="store_true",
                help="re-open an already-evaluated test set")
args = ap.parse_args()

TAG = "" if args.split == "clustered" else "_random"
LOCK = path(f"TEST_SET_OPENED{TAG}.lock")

banner("07", f"locked test evaluation ({args.split} split)")
fig_style()

if os.path.exists(LOCK) and not args.i_know_what_im_doing:
    with open(LOCK) as fh:
        stamp = fh.read().strip()
    print("[STOP] The test set has already been evaluated.")
    print(f"       {stamp}")
    print("\n  Re-running after seeing test results turns model selection")
    print("  into test-set fitting, which is precisely the practice this")
    print("  paper criticises in the field. Results are already saved in")
    print("  test_metrics.csv — read those instead.")
    print("\n  If a genuine bug forced a rebuild, re-run with")
    print("  --i-know-what-im-doing and DISCLOSE the re-run in the paper.")
    sys.exit(1)

require("graphs.pt", f"split_{args.split}.csv",
        f"ensemble_val_predictions{TAG}.csv")

DEV = device()
tr_g, va_g, te_g, meta = load_split_graphs(args.split)
te_phys = make_phys_tensor(te_g)
te_loader = DataLoader(te_g, batch_size=BATCH_TRAIN, shuffle=False)
y_test = np.array([float(g.y.item()) for g in te_g])
print(f"test set: {len(te_g)} peptides ({int(y_test.sum())} positive)")

# ----------------------------------- threshold from VALIDATION only
val_df = pd.read_csv(path(f"ensemble_val_predictions{TAG}.csv"))
THRESH, val_mcc = mcc_optimal_threshold(val_df.y_true.values,
                                        val_df.y_pred_ensemble.values)
print(f"threshold: {THRESH:.4f} (MCC-optimal on VALIDATION, "
      f"val MCC {val_mcc:.4f})")
print("  This threshold is now FIXED. It is not re-tuned on test.\n")

# ------------------------------------------------- per-seed + ensemble
per_seed, seed_metrics = {}, []
for seed in SEEDS:
    ckpt_p = path(f"model_seed{seed}{TAG}.pt")
    if not os.path.exists(ckpt_p):
        print(f"  [warn] missing {os.path.basename(ckpt_p)} — skipping")
        continue
    ck = torch.load(ckpt_p, map_location=DEV, weights_only=False)
    model = GIACPNet(in_dim=ck["in_dim"], hidden=ck["hidden"],
                     n_layers=ck["n_layers"], dropout=DROPOUT,
                     n_phys=ck["n_phys"]).to(DEV)
    model.load_state_dict(ck["state_dict"])
    _, _, p, y = evaluate_model(model, te_loader, te_phys, DEV)
    per_seed[seed] = p
    m = full_metrics(y, p, THRESH)
    m["model"] = f"seed_{seed}"
    seed_metrics.append(m)
    print(f"  seed {seed:4d}  test AUROC {m['auroc']:.4f}  "
          f"F1 {m['f1']:.4f}  MCC {m['mcc']:.4f}")

if not per_seed:
    sys.exit("[STOP] no trained models found. Run 06_train.py first.")

ens = np.mean([per_seed[s] for s in per_seed], axis=0)   # uniform average
M = full_metrics(y_test, ens, THRESH)

lo_roc, hi_roc = bootstrap_ci(y_test, ens, "auroc")
lo_pr, hi_pr = bootstrap_ci(y_test, ens, "auprc")

print("\n" + "=" * 64)
print(f"{OURS} ENSEMBLE — LOCKED TEST RESULTS ({args.split} split)")
print("=" * 64)
print(f"  n = {len(y_test)} ({int(y_test.sum())} positive, "
      f"{len(y_test) - int(y_test.sum())} negative)")
print(f"  models in ensemble : {len(per_seed)} (uniform average)")
print(f"  threshold          : {THRESH:.4f} (validation-derived)")
print()
print(f"  AUROC      {M['auroc']:.4f}   95% CI [{lo_roc:.4f}, {hi_roc:.4f}]")
print(f"  AUPRC      {M['auprc']:.4f}   95% CI [{lo_pr:.4f}, {hi_pr:.4f}]")
print(f"  Accuracy   {M['accuracy']:.4f}")
print(f"  Precision  {M['precision']:.4f}")
print(f"  Recall     {M['recall']:.4f}")
print(f"  F1         {M['f1']:.4f}")
print(f"  MCC        {M['mcc']:.4f}")
print(f"\n  ({N_BOOTSTRAP} bootstrap resamples)")

spread = (max(m["auroc"] for m in seed_metrics) -
          min(m["auroc"] for m in seed_metrics))
print(f"  seed spread (test AUROC): {spread:.4f}")

if args.split == "clustered":
    print("\n  Reference: AUROC 0.921 [0.876-0.955], AUPRC 0.936")
    d = M["auroc"] - 0.921
    print(f"  difference from reference: {d:+.4f}")
    if M["auroc"] > 0.97:
        print("\n  [!] This is well above the reference ceiling (~0.92).")
        print("      Before treating this as an improvement, check step 04's")
        print("      assertions and confirm you did not evaluate on the")
        print("      random split.")

# ------------------------------------------------------------- save
rows = seed_metrics + [{**M, "model": f"{OURS}_ensemble"}]
pd.DataFrame(rows).to_csv(path(f"test_metrics{TAG}.csv"), index=False)
pd.DataFrame({
    "sequence": [g.seq for g in te_g],
    "y_true": y_test,
    "y_pred": ens,
    **{f"y_pred_seed{s}": per_seed[s] for s in per_seed},
}).to_csv(path(f"test_predictions{TAG}.csv"), index=False)
pd.DataFrame([{
    "model": OURS, "metric": "auroc", "value": M["auroc"],
    "ci_low": lo_roc, "ci_high": hi_roc, "n": len(y_test),
}, {
    "model": OURS, "metric": "auprc", "value": M["auprc"],
    "ci_low": lo_pr, "ci_high": hi_pr, "n": len(y_test),
}]).to_csv(path(f"model_cis{TAG}.csv"), index=False)

with open(LOCK, "w") as fh:
    fh.write(f"test set opened {datetime.now().isoformat(timespec='seconds')} "
             f"— AUROC {M['auroc']:.4f}, n={len(y_test)}")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

fpr, tpr, _ = roc_curve(y_test, ens)
ax1.plot(fpr, tpr, lw=1.2, color=OKABE_ITO["blue"],
         label=f"{OURS} (AUROC {M['auroc']:.3f})")
ax1.plot([0, 1], [0, 1], ls=":", lw=0.6, color=OKABE_ITO["grey"])
ax1.set_xlabel("false positive rate")
ax1.set_ylabel("true positive rate")
ax1.set_title("ROC (locked test set)")
leg = ax1.legend(frameon=False, loc="lower right")
leg.get_texts()[0].set_fontweight("bold")
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

prec, rec, _ = precision_recall_curve(y_test, ens)
ax2.plot(rec, prec, lw=1.2, color=OKABE_ITO["blue"],
         label=f"AUPRC {M['auprc']:.3f}")
ax2.axhline(y_test.mean(), ls=":", lw=0.6, color=OKABE_ITO["grey"])
ax2.set_xlabel("recall")
ax2.set_ylabel("precision")
ax2.set_title("Precision-recall")
ax2.legend(frameon=False, loc="lower left")
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, f"plot_07_roc_pr{TAG}", caption_n=len(y_test))

print("\n" + "=" * 64)
print("Step 07 complete. TEST SET NOW LOCKED.")
print("  DOWNLOAD test_metrics.csv and test_predictions.csv now.")
print("  Next: python 17_train_baselines.py")
print("=" * 64)
