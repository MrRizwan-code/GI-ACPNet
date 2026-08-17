"""
========================================================================
GI-ACPNet — Step 06: depth sweep + 5-seed ensemble
========================================================================
Two phases, both driven by VALIDATION only. The test set is not touched
here and must not be — step 07 opens it exactly once.

PHASE 1 — DEPTH SWEEP (1-6 layers x hidden {128, 256} = 12 configs)
The sweep exists to MEASURE the depth/oversmoothing tradeoff, not to
find a winner. Peptide graphs average ~21 residues; message passing
saturates after 2-3 hops and deeper stacks oversmooth, which flattens
attention and costs you the interpretability the paper is built on. Run
A's sweep already selected 2 layers. A SHALLOW WINNER IS A REPORTABLE
NEGATIVE RESULT — do not treat it as a failure and do not add layers
expecting gains.

PHASE 2 — 5-SEED ENSEMBLE
Retrain the winning config under seeds [13, 42, 77, 101, 202]. Five, not
three: seed spread on this dataset is ~0.026 AUROC, which is larger than
the gap between our model and the best baseline (0.009). Three seeds
would not resolve that, and reporting a single seed would be indefensible.
Ensemble by UNIFORM AVERAGE — simpler to defend than a learned weighting,
and the difference is inside the noise anyway.

EARLY STOPPING is not optional here. Every seed overfits after ~5 epochs:
validation AUROC peaks and then degrades while training loss keeps
falling. That is limitation #3 in the paper. Patience 10 on validation
AUROC catches it.

--split random   trains on the RANDOM split instead, for the split
                 measurement (the clustered-vs-random split comparison). Same model, same
                 data, same everything else.

RUN UNDER TMUX. The sweep is 12 configs and the ensemble is 5 more runs.

    tmux new -s train
    python 06_train.py

Inputs:  graphs.pt, train.csv, val.csv, pepgnn_master.csv
Outputs: sweep_results.csv, model_seed{N}.pt, ensemble_val_predictions.csv,
         training_history.csv, plot_06_sweep.png/pdf, plot_06_ensemble.png/pdf
========================================================================
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    DEPTH_SWEEP, HIDDEN_SWEEP, BATCH_TRAIN, LR, WEIGHT_DECAY,
                    MAX_EPOCHS, PATIENCE, DROPOUT, OKABE_ITO, W_DOUBLE)
from model_utils import (load_split_graphs, make_phys_tensor, set_seed,
                         evaluate_model)
from _05_model_import import GIACPNet, N_PHYS

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["clustered", "random"],
                default="clustered")
ap.add_argument("--skip-sweep", action="store_true",
                help="reuse sweep_results.csv and go straight to the ensemble")
args = ap.parse_args()

TAG = "" if args.split == "clustered" else "_random"
banner("06", f"depth sweep + 5-seed ensemble ({args.split} split)")
fig_style()
require("graphs.pt", f"split_{args.split}.csv")

DEV = device()
print(f"device: {DEV}")
if DEV.type == "cpu":
    print("[warn] training on CPU will be very slow. Check nvidia-smi.")

tr_g, va_g, te_g, meta = load_split_graphs(args.split)
print(f"graphs: train {len(tr_g)}  val {len(va_g)}  test {len(te_g)}")
IN_DIM = meta["feat_dim"]
print(f"node feature dim: {IN_DIM}\n")

tr_phys = make_phys_tensor(tr_g)
va_phys = make_phys_tensor(va_g)


def train_one(hidden, n_layers, seed, verbose=False):
    """
    Train one model. Returns (best_val_auroc, state_dict, history).

    Model selection is on validation AUROC, and the returned state is the
    BEST epoch, not the last — with overfitting this sharp, the last
    epoch is meaningfully worse.
    """
    set_seed(seed)
    model = GIACPNet(in_dim=IN_DIM, hidden=hidden, n_layers=n_layers,
                     dropout=DROPOUT, n_phys=N_PHYS).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)

    y_tr = np.array([float(g.y.item()) for g in tr_g])
    pos_weight = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)],
                              device=DEV, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(tr_g, batch_size=BATCH_TRAIN, shuffle=True)
    val_loader = DataLoader(va_g, batch_size=BATCH_TRAIN, shuffle=False)

    best_auc, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tot, nb = 0.0, 0
        for bi, batch in enumerate(loader):
            batch = batch.to(DEV)
            idx = slice(bi * BATCH_TRAIN, bi * BATCH_TRAIN + batch.num_graphs)
            opt.zero_grad()
            out = model(batch, phys=tr_phys[idx].to(DEV))
            loss = crit(out, batch.y.view(-1).to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1

        va_auc, va_ap, _, _ = evaluate_model(model, val_loader, va_phys, DEV)
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1),
                        "val_auroc": va_auc, "val_auprc": va_ap})
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"      epoch {epoch:3d}  loss {tot / max(nb,1):.4f}  "
                  f"val AUROC {va_auc:.4f}")

        if va_auc > best_auc + 1e-5:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                if verbose:
                    print(f"      early stop at epoch {epoch} "
                          f"(best {best_auc:.4f})")
                break
    return best_auc, best_state, history


# ------------------------------------------------------ PHASE 1: sweep
sweep_path = path(f"sweep_results{TAG}.csv")
if args.skip_sweep:
    require(f"sweep_results{TAG}.csv")
    sweep = pd.read_csv(sweep_path)
    print("reusing existing sweep results\n")
else:
    print("=" * 64)
    print("PHASE 1 — DEPTH SWEEP (validation-selected, test untouched)")
    print("=" * 64)
    rows, t0 = [], time.time()
    for hidden in HIDDEN_SWEEP:
        for nl in DEPTH_SWEEP:
            t1 = time.time()
            auc, _, hist = train_one(hidden, nl, SEEDS[0])
            rows.append({"hidden": hidden, "n_layers": nl,
                         "val_auroc": auc, "epochs": len(hist),
                         "seconds": time.time() - t1})
            print(f"  hidden {hidden:4d}  layers {nl}  "
                  f"val AUROC {auc:.4f}  ({len(hist)} epochs, "
                  f"{time.time() - t1:.0f}s)")
    sweep = pd.DataFrame(rows).sort_values("val_auroc", ascending=False)
    sweep.to_csv(sweep_path, index=False)
    print(f"\n  sweep took {(time.time() - t0) / 60:.1f} min")

best = sweep.iloc[0]
BEST_HIDDEN, BEST_LAYERS = int(best.hidden), int(best.n_layers)
print(f"\n  SELECTED: hidden={BEST_HIDDEN}, layers={BEST_LAYERS} "
      f"(val AUROC {best.val_auroc:.4f})")
if BEST_LAYERS <= 3:
    print("  A shallow winner is the expected result and a reportable")
    print("  negative: message passing saturates on ~21-residue graphs.")
    print("  Do NOT add layers hoping for gains.")

# --------------------------------------------------- PHASE 2: ensemble
print("\n" + "=" * 64)
print(f"PHASE 2 — {len(SEEDS)}-SEED ENSEMBLE (uniform average)")
print("=" * 64)

val_preds, histories, seed_aucs = {}, [], {}
val_loader = DataLoader(va_g, batch_size=BATCH_TRAIN, shuffle=False)

for seed in SEEDS:
    t1 = time.time()
    auc, state, hist = train_one(BEST_HIDDEN, BEST_LAYERS, seed, verbose=True)
    torch.save({"state_dict": state, "hidden": BEST_HIDDEN,
                "n_layers": BEST_LAYERS, "in_dim": IN_DIM,
                "n_phys": N_PHYS, "seed": seed, "split": args.split},
               path(f"model_seed{seed}{TAG}.pt"))
    seed_aucs[seed] = auc

    model = GIACPNet(in_dim=IN_DIM, hidden=BEST_HIDDEN,
                     n_layers=BEST_LAYERS, dropout=DROPOUT,
                     n_phys=N_PHYS).to(DEV)
    model.load_state_dict(state)
    _, _, p, y = evaluate_model(model, val_loader, va_phys, DEV)
    val_preds[seed] = p

    for h in hist:
        h["seed"] = seed
    histories.extend(hist)
    print(f"    seed {seed}: val AUROC {auc:.4f} "
          f"({time.time() - t1:.0f}s)  -> model_seed{seed}{TAG}.pt")

pd.DataFrame(histories).to_csv(path(f"training_history{TAG}.csv"), index=False)

y_val = np.array([float(g.y.item()) for g in va_g])
ens_val = np.mean([val_preds[s] for s in SEEDS], axis=0)
ens_auc = roc_auc_score(y_val, ens_val)
ens_ap = average_precision_score(y_val, ens_val)

pd.DataFrame({"y_true": y_val, "y_pred_ensemble": ens_val,
              **{f"y_pred_seed{s}": val_preds[s] for s in SEEDS}}
             ).to_csv(path(f"ensemble_val_predictions{TAG}.csv"), index=False)

spread = max(seed_aucs.values()) - min(seed_aucs.values())
print("\n" + "=" * 64)
print("VALIDATION RESULTS (test set still untouched)")
print("=" * 64)
for s in SEEDS:
    print(f"  seed {s:4d}   val AUROC {seed_aucs[s]:.4f}")
print(f"  {'seed spread':13s} {spread:.4f}")
print(f"  {'ENSEMBLE':13s} val AUROC {ens_auc:.4f}  AUPRC {ens_ap:.4f}")
print(f"\n  Seed spread {spread:.4f} — compare to the gap between models")
print("  in step 18. If spread exceeds that gap, ranking differences are")
print("  noise and must not be claimed as performance differences.")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

for hidden, mark in zip(HIDDEN_SWEEP, ["o", "s"]):
    sub = sweep[sweep.hidden == hidden].sort_values("n_layers")
    ax1.plot(sub.n_layers, sub.val_auroc, marker=mark, ms=3, lw=1,
             label=f"hidden {hidden}")
ax1.axvline(BEST_LAYERS, ls=":", lw=0.8, color=OKABE_ITO["grey"])
ax1.set_xlabel("message-passing layers")
ax1.set_ylabel("validation AUROC")
ax1.set_title("Depth sweep (oversmoothing)")
ax1.legend(frameon=False)
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

hist_df = pd.DataFrame(histories)
for s in SEEDS:
    sub = hist_df[hist_df.seed == s]
    ax2.plot(sub.epoch, sub.val_auroc, lw=0.8, alpha=0.8, label=f"seed {s}")
ax2.set_xlabel("epoch")
ax2.set_ylabel("validation AUROC")
ax2.set_title("Per-seed training (early stopping)")
ax2.legend(frameon=False, ncol=2, fontsize=5)
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, f"plot_06_sweep_and_ensemble{TAG}", caption_n=len(va_g))

print("\n" + "=" * 64)
print(f"Step 06 complete ({args.split} split).")
print("  DOWNLOAD the model_seed*.pt files now.")
if args.split == "clustered":
    print("  Next: python 06_train.py --split random  ")
    print("  Then: python 07_evaluate.py               (opens test ONCE)")
print("=" * 64)
