"""
========================================================================
GI-ACPNet — Step 24: repeated homology-controlled splits (robustness)
========================================================================
Answers the reviewer question: "is AUROC 0.921 a property of the model,
or a lucky draw of one homology-controlled split?"

WHAT THIS DOES. It repeats the EXACT clustered-splitting procedure from
step 04 under many different split seeds, retrains, and evaluates, then
reports the DISTRIBUTION of test AUROC across splits (mean, SD, range).

WHAT IT DOES NOT DO. It does not re-cluster (CD-HIT clustering is fixed —
we reuse cluster_map.csv), and it does not touch model selection: depth
and width are inherited from the completed sweep. Only the assignment of
CLUSTERS to train/val/test changes between repeats. Every split therefore
remains leakage-controlled by construction — the step-04 assertions are
re-run on every repeat and the split is skipped if any assertion fails.

THIS IS A ROBUSTNESS ANALYSIS, NOT MODEL SELECTION. The headline result
in the paper (the single locked split from step 07) is unchanged. This
step reports the spread AROUND that result. Nothing here is tuned on any
test set; each repeat's test partition is scored exactly once.

  --n-splits N     number of repeated splits (default 10)
  --single-seed    train ONE seed per split instead of the 5-seed
                   ensemble (≈5x faster; note it in the paper)

RUN UNDER TMUX. Full mode is N x (ensemble training time).

Inputs:  graphs.pt, pepgnn_master.csv, cluster_map.csv, sweep_results.csv
Outputs: repeated_splits_results.csv, plot_24_repeated_splits.png/pdf
========================================================================
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    SPLIT_FRACS, BATCH_TRAIN, LR, WEIGHT_DECAY, MAX_EPOCHS,
                    PATIENCE, DROPOUT, OKABE_ITO, W_DOUBLE)
from model_utils import (make_phys_tensor, set_seed, evaluate_model)
from _05_model_import import GIACPNet, N_PHYS

ap = argparse.ArgumentParser()
ap.add_argument("--n-splits", type=int, default=10,
                help="number of repeated homology-controlled splits")
ap.add_argument("--single-seed", action="store_true",
                help="train one seed per split instead of the 5-seed ensemble")
args = ap.parse_args()

banner("24", f"repeated homology-controlled splits (n={args.n_splits})")
fig_style()
require("graphs.pt", "pepgnn_master.csv", "cluster_map.csv",
        "sweep_results.csv")

DEV = device()

# ------------------------------------------------ inherited configuration
# Depth/width are NOT re-selected — read the winning config from the sweep,
# exactly as the reported model uses. This keeps the model fixed and lets
# ONLY the split vary.
sweep = pd.read_csv(path("sweep_results.csv")).sort_values(
    "val_auroc", ascending=False)
BEST_HIDDEN = int(sweep.iloc[0].hidden)
BEST_LAYERS = int(sweep.iloc[0].n_layers)
print(f"inherited config: hidden={BEST_HIDDEN}, layers={BEST_LAYERS}")
print(f"training mode   : {'single seed' if args.single_seed else '5-seed ensemble'}\n")

# ------------------------------------------------ master + clusters + graphs
master = pd.read_csv(path("pepgnn_master.csv")).reset_index(drop=True)
master["pid"] = master.index
cmap = pd.read_csv(path("cluster_map.csv"))
master = master.merge(cmap[["pid", "cluster"]], on="pid", how="left")
if master.cluster.isna().any():
    raise SystemExit("[STOP] some peptides missing a cluster in cluster_map.csv")
master["cluster"] = master.cluster.astype(int)

blob = torch.load(path("graphs.pt"), weights_only=False)
graphs = blob["graphs"]
IN_DIM = blob["feat_dim"]
by_idx = {g.idx: g for g in graphs}


def grouped_split(df, fracs, seed):
    """Identical to step 04's grouped_split: cluster-level stratified split."""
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


def assert_leakage_free(tr, va, te):
    """Re-run step 04's assertions. Returns True only if all pass."""
    c_tr, c_va, c_te = set(tr.cluster), set(va.cluster), set(te.cluster)
    if (c_tr & c_va) or (c_tr & c_te) or (c_va & c_te):
        return False
    if set(tr.sequence) & set(te.sequence):
        return False
    if len(tr) + len(va) + len(te) != len(master):
        return False
    return True


def graphs_for(df):
    """Graphs for the peptides in a split partition, in a fixed order."""
    return [by_idx[pid] for pid in df.pid if pid in by_idx]


def train_one(tr_g, va_g, seed):
    """Train a single GIACPNet seed; return best val-AUROC state dict."""
    set_seed(seed)
    tr_phys = make_phys_tensor(tr_g)
    va_phys = make_phys_tensor(va_g)
    y_tr = np.array([float(g.y.item()) for g in tr_g])
    model = GIACPNet(in_dim=IN_DIM, hidden=BEST_HIDDEN, n_layers=BEST_LAYERS,
                     dropout=DROPOUT, n_phys=N_PHYS).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    pw = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)],
                      device=DEV, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    va_loader = DataLoader(va_g, batch_size=BATCH_TRAIN, shuffle=False)

    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loader = DataLoader(tr_g, batch_size=BATCH_TRAIN, shuffle=True)
        for bi, batch in enumerate(loader):
            batch = batch.to(DEV)
            sl = slice(bi * BATCH_TRAIN, bi * BATCH_TRAIN + batch.num_graphs)
            opt.zero_grad()
            loss = crit(model(batch, phys=tr_phys[sl].to(DEV)),
                        batch.y.view(-1).to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        va_auc, _, _, _ = evaluate_model(model, va_loader, va_phys, DEV)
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
    return model


# ------------------------------------------------------------ main loop
seed_list = list(range(1000, 1000 + args.n_splits))   # split seeds 1000..
ens_seeds = [SEEDS[0]] if args.single_seed else SEEDS

rows = []
for i, split_seed in enumerate(seed_list, 1):
    tr_df, va_df, te_df = grouped_split(master, SPLIT_FRACS, split_seed)
    if not assert_leakage_free(tr_df, va_df, te_df):
        print(f"  [skip] split seed {split_seed}: leakage assertion failed")
        continue

    tr_g = graphs_for(tr_df)
    va_g = graphs_for(va_df)
    te_g = graphs_for(te_df)
    te_phys = make_phys_tensor(te_g)
    te_loader = DataLoader(te_g, batch_size=BATCH_TRAIN, shuffle=False)
    y_te = np.array([float(g.y.item()) for g in te_g])

    # train the ensemble (or a single seed) on THIS split
    probs = []
    for s in ens_seeds:
        model = train_one(tr_g, va_g, s)
        _, _, p, _ = evaluate_model(model, te_loader, te_phys, DEV)
        probs.append(p)
    ens = np.mean(probs, axis=0)

    from sklearn.metrics import roc_auc_score, average_precision_score
    auroc = roc_auc_score(y_te, ens)
    auprc = average_precision_score(y_te, ens)
    rows.append({"split_seed": split_seed, "auroc": auroc, "auprc": auprc,
                 "n_test": len(y_te), "n_test_pos": int(y_te.sum())})
    print(f"  split {i:2d}/{len(seed_list)} (seed {split_seed}): "
          f"AUROC {auroc:.4f}  AUPRC {auprc:.4f}  "
          f"(n_test={len(y_te)}, pos={int(y_te.sum())})")

res = pd.DataFrame(rows)
res.to_csv(path("repeated_splits_results.csv"), index=False)

# ------------------------------------------------------------ summary
print("\n" + "=" * 64)
print("REPEATED HOMOLOGY-CONTROLLED SPLITS — AUROC DISTRIBUTION")
print("=" * 64)
a = res.auroc.values
print(f"  splits completed : {len(a)}")
print(f"  mean AUROC       : {a.mean():.4f}")
print(f"  std  AUROC       : {a.std(ddof=1):.4f}")
print(f"  min / max        : {a.min():.4f} / {a.max():.4f}")
print(f"  range            : {a.max() - a.min():.4f}")
print(f"  median           : {np.median(a):.4f}")
lo, hi = np.percentile(a, [2.5, 97.5])
print(f"  2.5–97.5 pctile  : [{lo:.4f}, {hi:.4f}]")

print("\n  DRAFT SENTENCE for the paper (fill nothing — numbers are real):")
print(f'    "Across {len(a)} independent homology-controlled splits, test')
print(f'     AUROC was {a.mean():.3f} ± {a.std(ddof=1):.3f} (range')
print(f'     {a.min():.3f}–{a.max():.3f}), confirming that the reported')
print(f'     performance is stable across split draws rather than an')
print(f'     artifact of a single partition."')

# ------------------------------------------------------------ plot
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(W_DOUBLE / 2, 2.6))
ax.hist(a, bins=min(10, len(a)), color=OKABE_ITO["blue"], alpha=0.85,
        edgecolor="k", linewidth=0.5)
ax.axvline(a.mean(), color=OKABE_ITO["vermil"], lw=1.2,
           label=f"mean {a.mean():.3f}")
ax.set_xlabel("test AUROC")
ax.set_ylabel("number of splits")
t = ax.set_title(f"AUROC across {len(a)} homology-controlled splits")
t.set_fontweight("bold")
ax.legend(frameon=False)
fig.tight_layout()
savefig(fig, "plot_24_repeated_splits", caption_n=len(a))

print("\n" + "=" * 64)
print("Step 24 complete. Report the distribution, not a new point estimate.")
print("=" * 64)
