"""
========================================================================
GI-ACPNet — Step 06b: train the hybrid arm 
========================================================================
Trains GIACPNetHybrid under a protocol IDENTICAL to step 06 in every
respect except the model class.

  same split (clustered)      same seeds [13, 42, 77, 101, 202]
  same depth and width        same optimiser, LR, weight decay
  same early stopping         same batch size
  same physicochemical feats  same loss and class weighting

DEPTH AND WIDTH ARE NOT RE-SWEPT. They are read from the graph-only
sweep in step 06. Running a fresh sweep for the hybrid would reintroduce
a second difference between the arms and destroy the ablation — the
comparison would then be "best graph model vs best hybrid model", which
is a different and much weaker claim than "identical model, with and
without a CNN branch".

If the hybrid would have preferred a different depth, that is itself part
of what the ablation measures and should not be tuned away.

Also records BRANCH WEIGHTS per seed, which is the instrumentation behind
the branch-weight mechanism: how much of the readout weight mass sits on the
CNN branch versus the graph branch.

RUN UNDER TMUX.

Inputs:  graphs.pt, split_clustered.csv, sweep_results.csv
Outputs: model_seed{N}_hybrid.pt, ensemble_val_predictions_hybrid.csv,
         branch_weights.csv, training_history_hybrid.csv
========================================================================
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    BATCH_TRAIN, LR, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE,
                    DROPOUT, OKABE_ITO, W_DOUBLE)
from model_utils import (load_split_graphs, make_phys_tensor, set_seed,
                         evaluate_model)
from _05_model_import import N_PHYS, load_hybrid

banner("06b", "train hybrid arm (graph + CNN)")
fig_style()
require("graphs.pt", "split_clustered.csv", "sweep_results.csv")

GIACPNetHybrid = load_hybrid()
DEV = device()

# depth/width inherited from the graph-only sweep — NOT re-swept
sweep = pd.read_csv(path("sweep_results.csv")).sort_values(
    "val_auroc", ascending=False)
BEST_HIDDEN = int(sweep.iloc[0].hidden)
BEST_LAYERS = int(sweep.iloc[0].n_layers)
print(f"inherited config: hidden={BEST_HIDDEN}, layers={BEST_LAYERS}")
print("  (deliberately NOT re-swept — a second difference between the")
print("   arms would destroy the ablation)\n")

tr_g, va_g, te_g, meta = load_split_graphs("clustered")
IN_DIM = meta["feat_dim"]
tr_phys = make_phys_tensor(tr_g)
va_phys = make_phys_tensor(va_g)
y_tr = np.array([float(g.y.item()) for g in tr_g])

val_loader = DataLoader(va_g, batch_size=BATCH_TRAIN, shuffle=False)
val_preds, histories, seed_aucs, branch_rows = {}, [], {}, []

for seed in SEEDS:
    t0 = time.time()
    set_seed(seed)
    model = GIACPNetHybrid(in_dim=IN_DIM, hidden=BEST_HIDDEN,
                           n_layers=BEST_LAYERS, dropout=DROPOUT,
                           n_phys=N_PHYS).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    pw = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)],
                      device=DEV, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    loader = DataLoader(tr_g, batch_size=BATCH_TRAIN, shuffle=True)

    best, best_state, bad, hist = -1.0, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tot, nb = 0.0, 0
        for bi, batch in enumerate(loader):
            batch = batch.to(DEV)
            sl = slice(bi * BATCH_TRAIN, bi * BATCH_TRAIN + batch.num_graphs)
            opt.zero_grad()
            loss = crit(model(batch, phys=tr_phys[sl].to(DEV)),
                        batch.y.view(-1).to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1

        va_auc, va_ap, _, _ = evaluate_model(model, val_loader, va_phys, DEV)
        hist.append({"epoch": epoch, "train_loss": tot / max(nb, 1),
                     "val_auroc": va_auc, "seed": seed})
        if epoch % 5 == 0 or epoch == 1:
            print(f"    seed {seed} epoch {epoch:3d}  "
                  f"loss {tot/max(nb,1):.4f}  val AUROC {va_auc:.4f}")

        if va_auc > best + 1e-5:
            best = va_auc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "hidden": BEST_HIDDEN,
                "n_layers": BEST_LAYERS, "in_dim": IN_DIM,
                "n_phys": N_PHYS, "seed": seed, "arm": "hybrid"},
               path(f"model_seed{seed}_hybrid.pt"))

    bw = model.branch_weights()
    bw["seed"] = seed
    branch_rows.append(bw)

    _, _, p, _ = evaluate_model(model.to(DEV), val_loader, va_phys, DEV)
    val_preds[seed] = p
    seed_aucs[seed] = best
    histories.extend(hist)
    print(f"  seed {seed}: val AUROC {best:.4f} ({time.time()-t0:.0f}s)")

pd.DataFrame(histories).to_csv(path("training_history_hybrid.csv"),
                               index=False)

y_val = np.array([float(g.y.item()) for g in va_g])
ens = np.mean([val_preds[s] for s in SEEDS if s in val_preds], axis=0)
pd.DataFrame({"y_true": y_val, "y_pred_ensemble": ens,
              **{f"y_pred_seed{s}": v for s, v in val_preds.items()}}
             ).to_csv(path("ensemble_val_predictions_hybrid.csv"), index=False)

bwd = pd.DataFrame(branch_rows)
bwd.to_csv(path("branch_weights.csv"), index=False)

print("\n" + "=" * 64)
print("HYBRID VALIDATION RESULTS")
print("=" * 64)
for s in SEEDS:
    if s in seed_aucs:
        print(f"  seed {s:4d}  val AUROC {seed_aucs[s]:.4f}")
print(f"  ENSEMBLE   val AUROC {roc_auc_score(y_val, ens):.4f}  "
      f"AUPRC {average_precision_score(y_val, ens):.4f}")

print("\n" + "=" * 64)
print("BRANCH WEIGHT DISTRIBUTION — the branch-weight mechanism")
print("=" * 64)
cols = [c for c in bwd.columns if c != "seed"]
for c in sorted(cols, key=lambda k: -bwd[k].mean()):
    print(f"  {c:18s} {bwd[c].mean():.3f} ± {bwd[c].std():.3f}")

graph_frac = sum(bwd[c].mean() for c in cols if c.startswith("graph"))
cnn_frac = bwd["cnn"].mean() if "cnn" in bwd else 0.0
print(f"\n  graph branches total : {graph_frac:.3f}")
print(f"  CNN branch           : {cnn_frac:.3f}")
print("  hybrid reference: CNN 0.44, graph 0.28, physicochemical 0.28")
if cnn_frac > 0.30:
    print("\n  The CNN branch carries a large share of the readout weight.")
    print("  That is the proposed mechanism for attention flattening: the")
    print("  model has a second route to the answer, and attention pooling")
    print("  acts on the graph branch only. Step 23 tests this causally.")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(W_DOUBLE / 2, 2.4))
ks = sorted(cols, key=lambda k: -bwd[k].mean())
ax.bar(ks, [bwd[k].mean() for k in ks],
       yerr=[bwd[k].std() for k in ks], capsize=3,
       color=OKABE_ITO["orange"], ecolor="k", error_kw={"elinewidth": 0.7})
ax.set_ylabel("fraction of readout weight")
t = ax.set_title("Trained hybrid: branch contributions")
t.set_fontweight("bold")
ax.tick_params(axis="x", rotation=30)
for lbl in ax.get_xticklabels():
    lbl.set_ha("right")
fig.tight_layout()
savefig(fig, "plot_06b_branch_weights", caption_n=len(SEEDS))

print("\n" + "=" * 64)
print("Step 06b complete. Next: python 23_ablation.py")
print("=" * 64)
