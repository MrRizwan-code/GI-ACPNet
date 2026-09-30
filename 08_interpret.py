"""
========================================================================
GI-ACPNet - Step 08: attention interpretation
========================================================================
Extracts per-residue attention from the pooling layer and computes the
ACTIVE-minus-INACTIVE contrast per amino acid. This is the descriptive
input to the biological analysis developed in step 20.

SCOPE OF THIS SCRIPT. It prints the enrichment TABLE and warns if
attention is near-uniform. It does NOT assert a chemical-group
conclusion. Step 20 tests specific hypotheses with significance testing
and FDR correction. Drawing a conclusion by eye from an uncorrected
table is not supported.

WHAT SHARP VERSUS FLAT ATTENTION MEANS. The graph-only model gives
structured attention, and the hybrid variant with an added convolutional
branch gives nearly uniform attention (per-residue attention-weight
standard deviation 0.204 versus 0.045; mean normalised entropy 0.959
versus 0.996; enrichment range 0.878 versus 0.186). Attention pooling
acts on the GRAPH branch only, so once a second readout route exists the
graph attention channel carries less of the decision. The convolutional
branch accounts for 15.7% of the readout weight on average across seeds.

Attention weights are normalised per peptide to sum to 1, so a raw value
depends on peptide length. Everything below uses the ENRICHMENT ratio:
observed attention on residue type X divided by what X would receive if
attention were uniform. 1.0 means no preference.

Inputs:  graphs.pt, split_clustered.csv, model_seed*.pt
Outputs: residue_attention.csv, aa_importance.csv, aa_contrast.csv,
         plot_08_aa_importance.png/pdf,
         plot_08_attention_top_peptides.png/pdf
========================================================================
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    BATCH_TRAIN, DROPOUT, AA20, OURS, OKABE_ITO, W_DOUBLE)
from model_utils import load_split_graphs, make_phys_tensor, evaluate_model
from _05_model_import import GIACPNet, KD, CHARGE

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["graph", "hybrid"], default="graph",
                help="which trained arm to interpret (the ablation uses hybrid)")
args = ap.parse_args()

ARM_TAG = "" if args.arm == "graph" else "_hybrid"
banner("08", f"attention interpretation ({args.arm} arm)")
fig_style()
require("graphs.pt", "split_clustered.csv")

DEV = device()
tr_g, va_g, te_g, meta = load_split_graphs("clustered")
te_phys = make_phys_tensor(te_g)
loader = DataLoader(te_g, batch_size=BATCH_TRAIN, shuffle=False)

# ------------------------------------------- average attention over seeds
# One seed's attention is noisy. Averaging across the ensemble members
# gives the stable picture, consistent with how predictions are reported.
all_att, used = [], []
for seed in SEEDS:
    ck_p = path(f"model_seed{seed}{ARM_TAG}.pt")
    if not os.path.exists(ck_p):
        continue
    ck = torch.load(ck_p, map_location=DEV, weights_only=False)
    if args.arm == "hybrid":
        from _05_model_import import load_hybrid
        Model = load_hybrid()
    else:
        Model = GIACPNet
    model = Model(in_dim=ck["in_dim"], hidden=ck["hidden"],
                  n_layers=ck["n_layers"], dropout=DROPOUT,
                  n_phys=ck["n_phys"]).to(DEV)
    model.load_state_dict(ck["state_dict"])
    _, _, p, y, atts = evaluate_model(model, loader, te_phys, DEV,
                                      return_attention=True)
    all_att.append(atts)
    used.append(seed)

if not all_att:
    raise SystemExit(f"[STOP] no model_seed*{ARM_TAG}.pt found. "
                     f"Run 06_train.py first.")
print(f"averaging attention over {len(used)} seeds: {used}\n")

att_mean = [np.mean([a[i] for a in all_att], axis=0)
            for i in range(len(te_g))]

# ------------------------------------------------------ tidy long table
rows = []
for g, a in zip(te_g, att_mean):
    L = len(g.seq)
    for pos, (aa, w) in enumerate(zip(g.seq, a)):
        rows.append({
            "sequence": g.seq, "position": pos, "rel_position": pos / max(L - 1, 1),
            "aa": aa, "attention": float(w),
            "attention_x_len": float(w) * L,     # length-normalised
            "is_positive": int(g.y.item()),
        })
res = pd.DataFrame(rows)
res.to_csv(path(f"residue_attention{ARM_TAG}.csv"), index=False)
print(f"saved residue_attention{ARM_TAG}.csv ({len(res)} residues)")

# ---------------------------------------------------------- enrichment
overall = res.groupby("aa").attention_x_len.mean()
counts = res.aa.value_counts()
imp = pd.DataFrame({
    "aa": overall.index,
    "enrichment": overall.values,
    "n_residues": [counts.get(a, 0) for a in overall.index],
})
imp["hydropathy"] = imp.aa.map(KD)
imp["charge"] = imp.aa.map(lambda a: CHARGE.get(a, 0))
imp = imp.sort_values("enrichment", ascending=False)
imp.to_csv(path(f"aa_importance{ARM_TAG}.csv"), index=False)

print("\n" + "=" * 64)
print("PER-RESIDUE ATTENTION ENRICHMENT (1.0 = uniform, no preference)")
print("=" * 64)
print(f"  {'aa':3s} {'enrich':>8s} {'n':>6s} {'hydropathy':>11s} {'charge':>7s}")
for r in imp.itertuples():
    print(f"  {r.aa:3s} {r.enrichment:8.3f} {r.n_residues:6d} "
          f"{r.hydropathy:11.1f} {r.charge:7.1f}")

rng = imp.enrichment.max() - imp.enrichment.min()
sd = float(imp.enrichment.std())
print(f"\n  range {imp.enrichment.min():.3f}-{imp.enrichment.max():.3f} "
      f"(span {rng:.3f}), SD {sd:.3f}")

# NO chemical-group conclusion is drawn here. See the docstring.
if sd < 0.10 or rng < 0.30:
    print("\n  [!] ATTENTION IS NEAR-UNIFORM.")
    print(f"      SD {sd:.3f}, range {rng:.3f}. The model is spreading")
    print("      attention almost evenly, so residue-level interpretation")
    print("      is NOT supported for this arm. Reported values: the")
    print("      graph-only arm has enrichment range 0.878 and the hybrid")
    print("      arm 0.186.")
    if args.arm == "graph":
        print("      Flat attention on the GRAPH arm is unexpected — check")
        print("      the depth selected in step 06. Deep stacks oversmooth.")
    else:
        print("      Flat attention on the HYBRID arm is the expected result")
        print("      and is the reported ablation finding.")
else:
    print(f"\n  Attention is structured (SD {sd:.3f}). Residue-level")
    print("  interpretation is supported. Step 20 tests which contrasts")
    print("  survive significance testing and FDR correction.")

# ---------------------------------------------- active/inactive contrast
act = res[res.is_positive == 1].groupby("aa").attention_x_len.mean()
ina = res[res.is_positive == 0].groupby("aa").attention_x_len.mean()
contrast = pd.DataFrame({
    "aa": sorted(set(act.index) | set(ina.index)),
}).assign(
    active=lambda d: d.aa.map(act),
    inactive=lambda d: d.aa.map(ina),
).dropna()
contrast["contrast"] = contrast.active - contrast.inactive
contrast = contrast.sort_values("contrast", ascending=False)
contrast.to_csv(path(f"aa_contrast{ARM_TAG}.csv"), index=False)

print("\n" + "=" * 64)
print("ACTIVE MINUS INACTIVE CONTRAST - input to the biological analysis")
print("=" * 64)
print(f"  {'aa':3s} {'active':>8s} {'inactive':>9s} {'contrast':>9s}")
for r in contrast.head(6).itertuples():
    print(f"  {r.aa:3s} {r.active:8.3f} {r.inactive:9.3f} {r.contrast:+9.3f}")
print("  ...")
for r in contrast.tail(6).itertuples():
    print(f"  {r.aa:3s} {r.active:8.3f} {r.inactive:9.3f} {r.contrast:+9.3f}")

max_c = contrast.contrast.abs().max()
print(f"\n  max |contrast| : {max_c:.3f}")
print("  The contrast is descriptive. Which residues survive")
print("  significance testing with FDR correction is decided in step 20.")

if max_c < 0.10:
    print("\n  [!] Contrast is very weak. Do not build a biological claim")
    print("      on it. Step 20 will test significance; a null there is a")
    print("      legitimate reportable result, not a failure to be tuned away.")

# ---------------------------------------------------------------- plots
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.8))

cols = [OKABE_ITO["blue"] if c > 0 else OKABE_ITO["vermil"]
        for c in imp.charge]
ax1.bar(imp.aa, imp.enrichment, color=cols)
ax1.axhline(1.0, ls=":", lw=0.7, color="k")
ax1.set_xlabel("amino acid")
ax1.set_ylabel("attention enrichment")
ax1.set_title("Attention by residue type")
ax1.text(-0.16, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

cc = [OKABE_ITO["blue"] if v > 0 else OKABE_ITO["vermil"]
      for v in contrast.contrast]
ax2.bar(contrast.aa, contrast.contrast, color=cc)
ax2.axhline(0, lw=0.7, color="k")
ax2.set_xlabel("amino acid")
ax2.set_ylabel("active - inactive")
ax2.set_title("Attention contrast")
ax2.text(-0.16, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, f"plot_08_aa_importance{ARM_TAG}", caption_n=len(te_g))

# attention maps for the most confidently predicted active peptides
pred_p = path("test_predictions.csv")
if os.path.exists(pred_p) and args.arm == "graph":
    pr = pd.read_csv(pred_p)
    conf = pr[pr.y_true == 1].nlargest(6, "y_pred")
    seqs = list(conf.sequence)
    sel = [(g, a) for g, a in zip(te_g, att_mean) if g.seq in seqs][:6]
    if sel:
        fig, axes = plt.subplots(len(sel), 1,
                                 figsize=(W_DOUBLE, 0.55 * len(sel) + 0.6))
        axes = np.atleast_1d(axes)
        for ax, (g, a) in zip(axes, sel):
            an = a / a.max() if a.max() > 0 else a
            ax.imshow(an[None, :], aspect="auto", cmap="viridis",
                      vmin=0, vmax=1)
            ax.set_yticks([])
            ax.set_xticks(range(len(g.seq)))
            ax.set_xticklabels(list(g.seq), fontsize=5)
            ax.set_ylabel(f"{g.seq[:8]}…", fontsize=5, rotation=0,
                          ha="right", va="center")
        axes[0].set_title("Per-residue attention, most confident actives")
        fig.tight_layout()
        savefig(fig, "plot_08_attention_top_peptides", caption_n=len(sel))

print("\n" + "=" * 64)
print("Step 08 complete.")
print("  The table above is DESCRIPTIVE. No chemical-group claim is made")
print("  here; step 20 tests it with Mann-Whitney and FDR correction.")
print("  Next: python 19_faithfulness.py")
print("=" * 64)
