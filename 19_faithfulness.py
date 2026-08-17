"""
========================================================================
GI-ACPNet — Step 19: attention faithfulness 
========================================================================
Does the attention actually DRIVE the prediction, or is it a pretty
heatmap that happens to correlate with nothing?

Almost every ACP paper with an attention mechanism DISPLAYS attention.
Very few VALIDATE it. That gap is the contribution here.

THE TEST. Mask the top-k highest-attention residues and measure how far
the prediction falls. Then mask k residues chosen at RANDOM and measure
again. If attention is faithful, masking the top-k hurts substantially
more than masking random-k. If the two curves sit on top of each other,
the attention is decorative and any residue-level claim built on it is
unsupported — which would be a genuine finding too, just a different one.

The random baseline is the whole point. A deletion curve alone is not
evidence: masking ANY residue degrades a prediction somewhat, so a
falling curve proves nothing on its own.

THREE MEASUREMENTS, all standard in the explainability literature and
almost unused in ACP work:

  DELETION CURVE      prediction vs fraction of residues masked, for
                      top-k, random-k, and bottom-k orderings

  COMPREHENSIVENESS   mean drop when the top-k residues are REMOVED.
                      High = those residues carried the evidence.

  SUFFICIENCY         drop when ONLY the top-k are KEPT. Low = those
                      residues alone are nearly enough.

MASKING METHOD. A masked residue's node features are set to the training-
set mean rather than to zero. Zeroing pushes the input off the data
manifold and the resulting drop measures "this is a weird input", not
"this residue mattered". Graph structure is left untouched — masking
edges too would confound residue importance with connectivity.

Inputs:  graphs.pt, split_clustered.csv, model_seed*.pt
Outputs: faithfulness_curves.csv, faithfulness_summary.csv,
         plot_19_faithfulness.png/pdf
========================================================================
"""
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    BATCH_TRAIN, DROPOUT, OURS, OKABE_ITO, W_DOUBLE)
from model_utils import (load_split_graphs, make_phys_tensor, evaluate_model,
                         set_seed)
from _05_model_import import GIACPNet

banner("19", "attention faithfulness")
fig_style()
require("graphs.pt", "split_clustered.csv")

DEV = device()
set_seed(SEEDS[0])
tr_g, va_g, te_g, meta = load_split_graphs("clustered")

# training-set mean node feature — the on-manifold mask value
mean_feat = torch.from_numpy(
    np.concatenate([g.x.numpy() for g in tr_g]).mean(axis=0)).float()
print(f"mask value: training-set mean node feature "
      f"({mean_feat.shape[0]}-dim), not zeros\n")

# ------------------------------------------------------ load ensemble
models = []
for seed in SEEDS:
    p = path(f"model_seed{seed}.pt")
    if not os.path.exists(p):
        continue
    ck = torch.load(p, map_location=DEV, weights_only=False)
    m = GIACPNet(in_dim=ck["in_dim"], hidden=ck["hidden"],
                 n_layers=ck["n_layers"], dropout=DROPOUT,
                 n_phys=ck["n_phys"]).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    models.append(m)
if not models:
    raise SystemExit("[STOP] no trained models. Run 06_train.py first.")
print(f"ensemble: {len(models)} models")

te_phys = make_phys_tensor(te_g)
loader = DataLoader(te_g, batch_size=BATCH_TRAIN, shuffle=False)

# baseline predictions and attention on unmasked input
base_probs, atts_per_model = [], []
for m in models:
    _, _, p, y, a = evaluate_model(m, loader, te_phys, DEV,
                                   return_attention=True)
    base_probs.append(p)
    atts_per_model.append(a)
base = np.mean(base_probs, axis=0)
y_true = np.array([float(g.y.item()) for g in te_g])
attention = [np.mean([a[i] for a in atts_per_model], axis=0)
             for i in range(len(te_g))]
print(f"baseline mean predicted probability: {base.mean():.4f}\n")


def masked_copy(g, mask_idx):
    """A copy of graph g with the given residues set to the mean feature."""
    x = g.x.clone()
    if len(mask_idx):
        x[torch.tensor(list(mask_idx), dtype=torch.long)] = mean_feat
    d = Data(x=x, edge_index=g.edge_index, edge_type=g.edge_type, y=g.y)
    d.seq = g.seq
    d.idx = g.idx
    return d


@torch.no_grad()
def predict(graphs, phys):
    """Ensemble probability for a list of graphs."""
    ld = DataLoader(graphs, batch_size=BATCH_TRAIN, shuffle=False)
    out = []
    for m in models:
        probs, cur = [], 0
        for b in ld:
            n = b.num_graphs
            pb = phys[cur:cur + n].to(DEV)
            probs.append(torch.sigmoid(m(b.to(DEV), phys=pb)).cpu().numpy())
            cur += n
        out.append(np.concatenate(probs))
    return np.mean(out, axis=0)


FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_RANDOM = 5   # random orderings are averaged; one draw is too noisy
rng = np.random.default_rng(SEEDS[0])

print("=" * 64)
print("DELETION CURVES")
print("=" * 64)
print(f"  {'frac':>6s} {'top-k':>9s} {'random-k':>9s} {'bottom-k':>9s} "
      f"{'gap':>8s}")

curves = []
for frac in FRACS:
    variants = {"top": [], "bottom": [], "random": []}
    for g, a in zip(te_g, attention):
        L = len(g.seq)
        k = int(round(frac * L))
        order = np.argsort(-a)                      # descending attention
        variants["top"].append(masked_copy(g, order[:k]))
        variants["bottom"].append(masked_copy(g, order[::-1][:k]))
        variants["random"].append(
            masked_copy(g, rng.choice(L, size=k, replace=False)))

    p_top = predict(variants["top"], te_phys)
    p_bot = predict(variants["bottom"], te_phys)
    p_rnd = np.mean([predict(
        [masked_copy(g, rng.choice(len(g.seq),
                                   size=int(round(frac * len(g.seq))),
                                   replace=False)) for g in te_g], te_phys)
        for _ in range(N_RANDOM)], axis=0)

    row = {
        "fraction_masked": frac,
        "prob_top_k": float(p_top.mean()),
        "prob_random_k": float(p_rnd.mean()),
        "prob_bottom_k": float(p_bot.mean()),
        "drop_top_k": float((base - p_top).mean()),
        "drop_random_k": float((base - p_rnd).mean()),
        "drop_bottom_k": float((base - p_bot).mean()),
    }
    row["gap"] = row["drop_top_k"] - row["drop_random_k"]
    curves.append(row)
    print(f"  {frac:6.1f} {row['prob_top_k']:9.4f} "
          f"{row['prob_random_k']:9.4f} {row['prob_bottom_k']:9.4f} "
          f"{row['gap']:+8.4f}")

cur = pd.DataFrame(curves)
cur.to_csv(path("faithfulness_curves.csv"), index=False)

# ------------------------------------ comprehensiveness / sufficiency
print("\n" + "=" * 64)
print("COMPREHENSIVENESS AND SUFFICIENCY (top 20% of residues)")
print("=" * 64)

K = 0.2
comp_list, suff_list, comp_rand = [], [], []
for g, a, b in zip(te_g, attention, base):
    L = len(g.seq)
    k = max(1, int(round(K * L)))
    order = np.argsort(-a)
    top, rest = order[:k], order[k:]
    p_rm = predict([masked_copy(g, top)], make_phys_tensor([g]))[0]
    p_keep = predict([masked_copy(g, rest)], make_phys_tensor([g]))[0]
    p_rnd = predict([masked_copy(g, rng.choice(L, size=k, replace=False))],
                    make_phys_tensor([g]))[0]
    comp_list.append(b - p_rm)
    suff_list.append(b - p_keep)
    comp_rand.append(b - p_rnd)

comp = float(np.mean(comp_list))
suff = float(np.mean(suff_list))
comp_r = float(np.mean(comp_rand))

from scipy import stats as st
w_stat, w_p = st.wilcoxon(comp_list, comp_rand)

print(f"  comprehensiveness (top-k removed)    : {comp:+.4f}")
print(f"  comprehensiveness (random-k removed) : {comp_r:+.4f}")
print(f"  difference                           : {comp - comp_r:+.4f}")
print(f"  Wilcoxon signed-rank                 : W={w_stat:.0f}, p={w_p:.2e}")
print(f"  sufficiency (only top-k kept)        : {suff:+.4f}")
print("    (sufficiency near 0 means the top residues alone nearly")
print("     reproduce the prediction — that is the good direction)")

pd.DataFrame([{
    "comprehensiveness_topk": comp,
    "comprehensiveness_randomk": comp_r,
    "comprehensiveness_gap": comp - comp_r,
    "wilcoxon_W": float(w_stat), "wilcoxon_p": float(w_p),
    "sufficiency_topk": suff,
    "k_fraction": K, "n_peptides": len(te_g),
    "auc_deletion_gap": float(np.trapz(cur.gap, cur.fraction_masked)),
}]).to_csv(path("faithfulness_summary.csv"), index=False)

# ------------------------------------------------------ verdict
print("\n" + "=" * 64)
print("VERDICT")
print("=" * 64)
gap_auc = float(np.trapz(cur.gap, cur.fraction_masked))
if comp > comp_r and w_p < 0.05 and gap_auc > 0.01:
    print("  ATTENTION IS FAITHFUL.")
    print(f"  Masking the top {K:.0%} of residues by attention degrades the")
    print(f"  prediction by {comp:.4f}, versus {comp_r:.4f} for randomly")
    print(f"  chosen residues (Wilcoxon p = {w_p:.2e}).")
    print()
    print("  Claim this as validated interpretability, not displayed")
    print("  interpretability. It is the distinction almost no ACP paper")
    print("  makes, and it is what licenses the step 20 biology.")
else:
    print("  ATTENTION IS NOT DEMONSTRABLY FAITHFUL on this test set.")
    print(f"  top-k drop {comp:.4f} vs random-k {comp_r:.4f}, "
          f"p = {w_p:.2e}")
    print()
    print("  Report this honestly. A negative faithfulness result is")
    print("  publishable and is far better than asserting interpretability")
    print("  that does not survive testing — but it does mean the")
    print("  residue-level biological claims in step 20 lose their support,")
    print("  and the paper should say so rather than proceeding as if not.")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.8))

ax1.plot(cur.fraction_masked, cur.prob_top_k, marker="o", ms=2.5, lw=1.1,
         color=OKABE_ITO["vermil"], label="top-k by attention")
ax1.plot(cur.fraction_masked, cur.prob_random_k, marker="s", ms=2.5, lw=1.1,
         color=OKABE_ITO["grey"], label="random-k")
ax1.plot(cur.fraction_masked, cur.prob_bottom_k, marker="^", ms=2.5, lw=1.1,
         color=OKABE_ITO["blue"], label="bottom-k by attention")
ax1.set_xlabel("fraction of residues masked")
ax1.set_ylabel("mean predicted probability")
ax1.set_title("Deletion curves")
ax1.legend(frameon=False)
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

bars = ax2.bar(["top-k\nremoved", "random-k\nremoved", "only top-k\nkept"],
               [comp, comp_r, suff],
               color=[OKABE_ITO["vermil"], OKABE_ITO["grey"],
                      OKABE_ITO["blue"]])
for b, v in zip(bars, [comp, comp_r, suff]):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height(),
             f"{v:+.3f}", ha="center", va="bottom", fontsize=6)
ax2.axhline(0, lw=0.6, color="k")
ax2.set_ylabel("prediction drop")
ax2.set_title(f"Comprehensiveness / sufficiency (top {K:.0%})")
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_19_faithfulness", caption_n=len(te_g))

print("\n" + "=" * 64)
print("Step 19 complete. Next: python 20_biology.py")
print("=" * 64)
