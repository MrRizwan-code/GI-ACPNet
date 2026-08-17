"""
========================================================================
GI-ACPNet — Step 20: biology 
========================================================================
The only BIOLOGICAL result in the paper, and the one that makes a
biologist reviewer care rather than a methods reviewer.

PART A — Y/D CONTRAST, SIGNIFICANCE-TESTED
The graph-only arm found tyrosine attention rising from 1.055 in inactive peptides to
1.931 in active ones (+0.876), and aspartate falling by -0.584. Step 08
computes those contrasts descriptively. This step asks whether they
SURVIVE TESTING: Mann-Whitney U per amino acid, then Benjamini-Hochberg
FDR across all 20, because testing 20 residues and reporting the largest
without correction is exactly the practice that produces irreproducible
findings.

Mann-Whitney rather than a t-test: attention weights are bounded, skewed,
and not remotely normal. Effect size is reported as rank-biserial
correlation, since a p-value on n≈180 says almost nothing about magnitude.

PART B — POSITIONAL AND AMPHIPATHICITY ANALYSIS
Membrane-active ACPs are widely believed to work by forming amphipathic
helices — hydrophobic residues on one face, cationic on the other —
which insert into and disrupt the cancer cell membrane. That mechanism
was NOT given to the model. It never saw a helix, a wheel, or a
hydrophobic moment.

So: project high-attention residues onto a helical wheel at 100 degrees
per residue and test whether they cluster on one face more than chance.
If they do, the model REDISCOVERED a known mechanism from sequence and
contact structure alone. That is a much stronger claim than "the model
attends to hydrophobic residues", and it is testable rather than
asserted.

Also tested: N-terminal vs C-terminal vs central attention bias, and
whether attention correlates with hydrophobicity and charge.

DEPENDENCY ON STEP 19. If the faithfulness test failed, these residues
are not demonstrably driving the prediction and every claim below is
weakened. This script checks for that and says so rather than letting
you quote a p-value out of context.

Inputs:  residue_attention.csv, aa_contrast.csv,
         (optional) faithfulness_summary.csv
Outputs: biology_aa_tests.csv, amphipathicity_results.csv,
         positional_bias.csv, plot_20_biology.png/pdf,
         plot_20_helical_wheel.png/pdf
========================================================================
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import (banner, path, require, savefig, fig_style, AA20,
                    OKABE_ITO, W_DOUBLE, W_SINGLE, SEEDS)
from _05_model_import import KD, CHARGE

banner("20", "biology: Y/D contrast + amphipathicity")
fig_style()
require("residue_attention.csv")

res = pd.read_csv(path("residue_attention.csv"))
print(f"residues: {len(res)} across {res.sequence.nunique()} peptides")
print(f"  active {res[res.is_positive==1].sequence.nunique()}, "
      f"inactive {res[res.is_positive==0].sequence.nunique()}\n")

# ------------------------------- check the faithfulness precondition
faith_ok = None
fp = path("faithfulness_summary.csv")
if os.path.exists(fp):
    f = pd.read_csv(fp).iloc[0]
    faith_ok = (f.comprehensiveness_gap > 0) and (f.wilcoxon_p < 0.05)
    print(f"step 19 faithfulness: "
          f"{'PASSED' if faith_ok else 'NOT ESTABLISHED'} "
          f"(gap {f.comprehensiveness_gap:+.4f}, p {f.wilcoxon_p:.2e})")
    if not faith_ok:
        print("  [!] Attention was not shown to drive predictions, so the")
        print("      findings below describe what the model attends to, NOT")
        print("      what it uses. State that limitation explicitly.")
else:
    print("[note] faithfulness_summary.csv not found — run 19 first for")
    print("       the strongest version of these claims.")
print()

# ========================================================== PART A
print("=" * 64)
print("PART A — PER-AMINO-ACID CONTRAST (Mann-Whitney + BH-FDR)")
print("=" * 64)

rows = []
for aa in AA20:
    sub = res[res.aa == aa]
    a = sub.loc[sub.is_positive == 1, "attention_x_len"].values
    i = sub.loc[sub.is_positive == 0, "attention_x_len"].values
    if len(a) < 10 or len(i) < 10:
        continue
    u, p = stats.mannwhitneyu(a, i, alternative="two-sided")
    # rank-biserial correlation: bounded [-1, 1], interpretable as
    # "probability an active residue outranks an inactive one", rescaled
    rb = 2 * u / (len(a) * len(i)) - 1
    rows.append({
        "aa": aa, "n_active": len(a), "n_inactive": len(i),
        "mean_active": float(a.mean()), "mean_inactive": float(i.mean()),
        "contrast": float(a.mean() - i.mean()),
        "U": float(u), "p_raw": float(p), "rank_biserial": float(rb),
        "hydropathy": KD.get(aa, np.nan), "charge": CHARGE.get(aa, 0),
    })

tests = pd.DataFrame(rows)
if len(tests):
    rej, p_adj, _, _ = multipletests(tests.p_raw.values, alpha=0.05,
                                     method="fdr_bh")
    tests["p_fdr"] = p_adj
    tests["significant"] = rej
tests = tests.sort_values("contrast", ascending=False)
tests.to_csv(path("biology_aa_tests.csv"), index=False)

print(f"  {'aa':3s} {'active':>8s} {'inactive':>9s} {'contrast':>9s} "
      f"{'r_rb':>7s} {'p_raw':>9s} {'p_FDR':>9s} sig")
for r in tests.itertuples():
    print(f"  {r.aa:3s} {r.mean_active:8.3f} {r.mean_inactive:9.3f} "
          f"{r.contrast:+9.3f} {r.rank_biserial:+7.3f} {r.p_raw:9.2e} "
          f"{r.p_fdr:9.2e} {'YES' if r.significant else ' no'}")

n_sig = int(tests.significant.sum()) if len(tests) else 0
print(f"\n  {n_sig} of {len(tests)} amino acids significant after BH-FDR")

print("\n  graph-only reference: Y +0.876, D -0.584, Q -0.354, N -0.325, E -0.204")
for aa in ["Y", "D"]:
    if aa in set(tests.aa):
        r = tests[tests.aa == aa].iloc[0]
        print(f"    {aa}: contrast {r.contrast:+.3f}, p_FDR {r.p_fdr:.2e}, "
              f"{'SIGNIFICANT' if r.significant else 'not significant'}")

if n_sig == 0:
    print("\n  [!] No residue survives FDR correction. That is a legitimate")
    print("      NEGATIVE result — report it. Do not drop the correction to")
    print("      manufacture a finding; twenty uncorrected tests will always")
    print("      produce something at p < 0.05.")

# ========================================================== PART B
print("\n" + "=" * 64)
print("PART B — POSITIONAL BIAS")
print("=" * 64)

res["region"] = pd.cut(res.rel_position, [-0.01, 0.33, 0.67, 1.01],
                       labels=["N-term", "central", "C-term"])
pos_rows = []
for lab in ["N-term", "central", "C-term"]:
    for is_pos, name in [(1, "active"), (0, "inactive")]:
        v = res[(res.region == lab) & (res.is_positive == is_pos)]
        pos_rows.append({"region": lab, "class": name,
                         "mean_attention": float(v.attention_x_len.mean()),
                         "n": len(v)})
pos = pd.DataFrame(pos_rows)
pos.to_csv(path("positional_bias.csv"), index=False)
print(f"  {'region':9s} {'class':9s} {'mean attn':>10s} {'n':>7s}")
for r in pos.itertuples():
    print(f"  {r.region:9s} {getattr(r,'_2'):9s} {r.mean_attention:10.3f} "
          f"{r.n:7d}")

act = res[res.is_positive == 1]
kw_h, kw_p = stats.kruskal(
    *[act.loc[act.region == l, "attention_x_len"].values
      for l in ["N-term", "central", "C-term"]])
print(f"\n  Kruskal-Wallis across regions (actives): "
      f"H={kw_h:.3f}, p={kw_p:.3e}")
print(f"  {'Positional bias present.' if kw_p < 0.05 else 'No positional bias detected.'}")

# ------------------------------------------------- amphipathicity
print("\n" + "=" * 64)
print("AMPHIPATHICITY — did the model rediscover the helix mechanism?")
print("=" * 64)
print("An alpha helix advances 100 degrees per residue. Project each")
print("peptide's high-attention residues onto that wheel and test whether")
print("they cluster on ONE FACE more than chance. The model was never")
print("shown a helix, so clustering would mean it inferred the mechanism.\n")

DEG = 100.0
rng = np.random.default_rng(SEEDS[0])


def mean_resultant_length(angles, weights=None):
    """
    Circular concentration R in [0, 1].

    R near 0 = angles spread evenly around the wheel (no face preference).
    R near 1 = tightly clustered on one face (amphipathic).
    """
    a = np.asarray(angles)
    w = np.ones_like(a) if weights is None else np.asarray(weights)
    if w.sum() == 0:
        return 0.0
    return float(np.hypot((w * np.cos(a)).sum(), (w * np.sin(a)).sum()) / w.sum())


amph_rows = []
for seq, grp in res.groupby("sequence"):
    grp = grp.sort_values("position")
    L = len(grp)
    if L < 7:                      # under two helical turns: meaningless
        continue
    ang = np.deg2rad(grp.position.values * DEG)
    w = grp.attention_x_len.values

    R_obs = mean_resultant_length(ang, w)
    # permutation null: shuffle attention across positions, keeping the
    # geometry fixed. This asks specifically whether ATTENTION is
    # face-clustered, not whether the wheel geometry happens to be.
    null = np.array([mean_resultant_length(ang, rng.permutation(w))
                     for _ in range(200)])
    amph_rows.append({
        "sequence": seq,
        "is_positive": int(grp.is_positive.iloc[0]),
        "length": L,
        "R_observed": R_obs,
        "R_null_mean": float(null.mean()),
        "R_z": float((R_obs - null.mean()) / (null.std() + 1e-9)),
        "p_perm": float((null >= R_obs).mean()),
        # hydrophobic moment, the classical amphipathicity measure
        "hydrophobic_moment": float(np.hypot(
            sum(KD.get(a, 0) * np.cos(t) for a, t in zip(grp.aa, ang)),
            sum(KD.get(a, 0) * np.sin(t) for a, t in zip(grp.aa, ang)))) / L,
    })

amph = pd.DataFrame(amph_rows)
amph.to_csv(path("amphipathicity_results.csv"), index=False)

if len(amph):
    a_act = amph[amph.is_positive == 1]
    a_ina = amph[amph.is_positive == 0]
    print(f"  peptides analysed: {len(amph)} "
          f"({len(a_act)} active, {len(a_ina)} inactive)")
    print(f"  mean attention face-clustering R:")
    print(f"    active   {a_act.R_observed.mean():.4f} "
          f"(null {a_act.R_null_mean.mean():.4f}, "
          f"z {a_act.R_z.mean():+.3f})")
    print(f"    inactive {a_ina.R_observed.mean():.4f} "
          f"(null {a_ina.R_null_mean.mean():.4f}, "
          f"z {a_ina.R_z.mean():+.3f})")

    u, p_clust = stats.mannwhitneyu(a_act.R_z, a_ina.R_z,
                                    alternative="greater")
    print(f"\n  active vs inactive face-clustering (Mann-Whitney, one-sided):")
    print(f"    U={u:.0f}, p={p_clust:.3e}")

    u2, p_mom = stats.mannwhitneyu(a_act.hydrophobic_moment,
                                   a_ina.hydrophobic_moment,
                                   alternative="greater")
    print(f"  hydrophobic moment, active {a_act.hydrophobic_moment.mean():.3f} "
          f"vs inactive {a_ina.hydrophobic_moment.mean():.3f}")
    print(f"    U={u2:.0f}, p={p_mom:.3e}")

    n_sig_pep = int((amph.p_perm < 0.05).sum())
    print(f"\n  peptides with individually significant face-clustering: "
          f"{n_sig_pep}/{len(amph)} ({n_sig_pep/len(amph):.1%})")

    print("\n  " + "-" * 60)
    if p_clust < 0.05:
        print("  THE MODEL INDEPENDENTLY RECOVERED AMPHIPATHIC STRUCTURE.")
        print("  Attention clusters on one helical face significantly more")
        print("  in active peptides than inactive ones, and no helix, wheel,")
        print("  or hydrophobic moment was ever supplied as a feature.")
        print("  This is a mechanistic result, not a performance result —")
        print("  it is the kind of finding that survives the observation")
        print("  that the AUROC ties with a random forest.")
    else:
        print("  No significant face-clustering difference. Report as a")
        print("  negative result: the model achieves its accuracy without")
        print("  recovering the classical amphipathicity mechanism. That is")
        print("  informative and honest, and it does not undermine the")
        print("  faithfulness result from step 19.")

# ---------------------------------------------- correlation with chemistry
print("\n" + "=" * 64)
print("ATTENTION VS RESIDUE CHEMISTRY")
print("=" * 64)
by_aa = res.groupby("aa").attention_x_len.mean()
hyd = np.array([KD.get(a, 0) for a in by_aa.index])
chg = np.array([CHARGE.get(a, 0) for a in by_aa.index])
for name, arr in [("hydropathy (Kyte-Doolittle)", hyd), ("net charge", chg)]:
    r, p = stats.spearmanr(by_aa.values, arr)
    print(f"  Spearman vs {name:28s}: rho={r:+.3f}, p={p:.3f}")
print("\n  These are DESCRIPTIVE. Twenty amino acids is a small sample for")
print("  correlation, and the earlier version of this pipeline asserted a")
print("  cationic/hydrophobic preference that its own table contradicted.")
print("  Report the correlation with its p-value or not at all.")

# ---------------------------------------------------------------- plots
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.8))

if len(tests):
    t2 = tests.sort_values("contrast")
    cols = [OKABE_ITO["blue"] if s else OKABE_ITO["grey"]
            for s in t2.significant]
    ax1.barh(t2.aa, t2.contrast, color=cols)
    ax1.axvline(0, lw=0.7, color="k")
    ax1.set_xlabel("attention contrast (active - inactive)")
    ax1.set_title("Per-residue contrast (blue = FDR significant)")
    ax1.tick_params(axis="y", labelsize=5)
ax1.text(-0.22, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

if len(amph):
    ax2.hist([a_act.R_z, a_ina.R_z], bins=20, label=["active", "inactive"],
             color=[OKABE_ITO["blue"], OKABE_ITO["vermil"]])
    ax2.axvline(0, ls=":", lw=0.7, color="k")
    ax2.set_xlabel("face-clustering z vs permutation null")
    ax2.set_ylabel("peptides")
    ax2.set_title("Helical-face clustering of attention")
    ax2.legend(frameon=False)
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_20_biology", caption_n=res.sequence.nunique())

# helical wheel for the single most face-clustered active peptide
if len(amph) and len(a_act):
    best = a_act.nlargest(1, "R_z").iloc[0]
    g = res[res.sequence == best.sequence].sort_values("position")
    ang = np.deg2rad(g.position.values * DEG)
    w = g.attention_x_len.values
    wn = (w - w.min()) / (w.max() - w.min() + 1e-9)

    fig, ax = plt.subplots(figsize=(W_SINGLE, W_SINGLE),
                           subplot_kw={"projection": "polar"})
    sc = ax.scatter(ang, np.ones_like(ang) * 0.85, c=wn, s=70,
                    cmap="viridis", vmin=0, vmax=1, zorder=3)
    for t, aa, r_ in zip(ang, g.aa, wn):
        ax.text(t, 1.05, aa, ha="center", va="center", fontsize=6,
                fontweight="bold" if r_ > 0.6 else "normal")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([])
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels([])
    t = ax.set_title(f"Helical wheel — {best.sequence[:18]}\n"
                     f"face-clustering z = {best.R_z:+.2f}", pad=14)
    t.set_fontweight("bold")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="attention (scaled)")
    fig.tight_layout()
    savefig(fig, "plot_20_helical_wheel", caption_n=1)

print("\n" + "=" * 64)
print("Step 20 complete. Next: python 21_uncertainty.py")
print("=" * 64)
