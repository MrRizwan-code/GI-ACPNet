"""
========================================================================
GI-ACPNet — Step 22: external validation
========================================================================
Two purposes.

(a) SCORE FIELD-STANDARD BENCHMARKS. Score ACP606, ACP135 and ACP99, the
    field's common test sets, as a generalisation check.

(b) MANDATORY CD-HIT OVERLAP CHECK. Every external set is clustered
    against the training set first. Overlapping clusters are REMOVED and
    the removal is reported, and the non-overlapping remainder is scored
    separately. Skipping this would reproduce exactly the leakage this
    paper criticises.

*** NON-NEGOTIABLE CAVEAT ***
Our NEGATIVES came from ACP740 and ACP240. Those two datasets therefore
CANNOT serve as external tests under any framing — the overlap is total
by construction. This script hard-blocks them.

IF OVERLAP IS HEAVY, THAT IS THE FINDING. "No truly independent
GI-specific ACP benchmark exists" is a defensible result that motivates
building a leakage-controlled split. Report it as a result rather than as
a failure to find clean data.

SCOPE CAVEAT TO STATE HONESTLY. ACP606/135/99 are PAN-CANCER; this model
is GI-specific. Performance will drop and it should. It is a
generalisation check under domain shift, not a like-for-like comparison.

DATA. Place the benchmark FASTA files in the working directory before
running. They are not fetched automatically — the canonical sources move
and a silent partial download here would corrupt the comparison:
    ACP606.fasta   ACP135.fasta   ACP99.fasta
FASTA headers must end in |1 (active) or |0 (inactive).

Inputs:  graphs.pt, train.csv, model_seed*.pt, ACP*.fasta
Outputs: external_overlap.csv, external_metrics.csv,
         plot_22_external.png/pdf
========================================================================
"""
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    BATCH_TRAIN, DROPOUT, CDHIT_IDENTITY, OURS, AA20,
                    CONTACT_THRESHOLD, LOCAL_WINDOW, MIN_SEQSEP,
                    esm_choice, OKABE_ITO, W_DOUBLE)
from model_utils import (mcc_optimal_threshold, full_metrics, bootstrap_ci)
from _05_model_import import GIACPNet, phys_features, N_PHYS

banner("22", "external validation")
fig_style()
require("train.csv", "ensemble_val_predictions.csv")

DEV = device()

# *** hard block: our negatives came from these ***
FORBIDDEN = {"acp740", "acp240", "acp-dl", "acpdl"}

BENCHMARKS = ["ACP606", "ACP135", "ACP99"]
present = [b for b in BENCHMARKS if os.path.exists(path(f"{b}.fasta"))]
if not present:
    print("[STOP] No benchmark FASTA files found in the working directory.")
    print("  Expected any of: " + ", ".join(f"{b}.fasta" for b in BENCHMARKS))
    print("\n  These must be downloaded manually — the canonical sources")
    print("  move, and a silent partial download would quietly corrupt the")
    print("  comparison. Header format: >name|1 for active, >name|0 for")
    print("  inactive.")
    print("\n  REMINDER: ACP740 and ACP240 are NOT valid external sets here.")
    print("  They supplied this study's negatives.")
    raise SystemExit(1)

print(f"benchmarks found: {', '.join(present)}\n")


def read_fasta(fp):
    """Read a labelled FASTA. Returns (sequences, labels)."""
    seqs, labs, name, buf = [], [], None, []
    with open(fp) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None and buf:
                    seqs.append("".join(buf).upper())
                    labs.append(int(name.rsplit("|", 1)[-1])
                                if "|" in name else 1)
                name, buf = line[1:], []
            elif line:
                buf.append(line)
    if name is not None and buf:
        seqs.append("".join(buf).upper())
        labs.append(int(name.rsplit("|", 1)[-1]) if "|" in name else 1)
    return seqs, labs


# ------------------------------------------------- overlap check first
train = pd.read_csv(path("train.csv"))
train_seqs = set(train.sequence)
print("=" * 64)
print("MANDATORY CD-HIT OVERLAP CHECK")
print("=" * 64)
print(f"training set: {len(train_seqs)} sequences")
print(f"clustering external sets against training at "
      f"{CDHIT_IDENTITY:.0%} identity\n")

if not shutil.which("cd-hit"):
    raise SystemExit("[STOP] cd-hit not on PATH. The overlap check is not "
                     "optional — it is what distinguishes this evaluation "
                     "from the ones this paper criticises.")

overlap_rows, clean_sets = [], {}

for bench in present:
    if bench.lower() in FORBIDDEN:
        print(f"  [BLOCKED] {bench} supplied this study's negatives and "
              f"cannot be an external test.")
        continue

    seqs, labs = read_fasta(path(f"{bench}.fasta"))
    keep = [(s, l) for s, l in zip(seqs, labs)
            if set(s).issubset(set(AA20)) and 5 <= len(s) <= 50]
    seqs = [s for s, _ in keep]
    labs = [l for _, l in keep]

    # exact matches first — cheap and unambiguous
    exact = sum(1 for s in seqs if s in train_seqs)

    # then cluster the union and find shared clusters
    combined = path(f"_ovl_{bench}.fasta")
    with open(combined, "w") as fh:
        for i, s in enumerate(sorted(train_seqs)):
            fh.write(f">TR_{i}\n{s}\n")
        for i, s in enumerate(seqs):
            fh.write(f">EX_{i}\n{s}\n")

    out = path(f"_ovl_{bench}_out")
    n_word = 5 if CDHIT_IDENTITY >= 0.7 else 4
    r = subprocess.run(
        f"cd-hit -i {combined} -o {out} -c {CDHIT_IDENTITY} -n {n_word} "
        f"-M 4000 -T 4 -d 0 -l 4",
        shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [FAIL] cd-hit on {bench}: {r.stderr[-200:]}")
        continue

    members, cid = {}, -1
    for line in open(out + ".clstr"):
        line = line.strip()
        if line.startswith(">Cluster"):
            cid = int(line.split()[1])
            members[cid] = []
        elif line:
            members[cid].append(line.split(">")[1].split("...")[0].strip())

    contaminated = set()
    for cid, names in members.items():
        has_tr = any(n.startswith("TR_") for n in names)
        if has_tr:
            for n in names:
                if n.startswith("EX_"):
                    contaminated.add(int(n[3:]))

    n_over = len(contaminated)
    frac = n_over / len(seqs) if seqs else 0.0
    clean_idx = [i for i in range(len(seqs)) if i not in contaminated]
    clean_sets[bench] = ([seqs[i] for i in clean_idx],
                         [labs[i] for i in clean_idx])

    overlap_rows.append({
        "benchmark": bench, "n_total": len(seqs),
        "n_exact_match": exact, "n_cluster_overlap": n_over,
        "overlap_fraction": frac, "n_clean": len(clean_idx),
        "n_clean_positive": int(sum(labs[i] for i in clean_idx)),
    })

    print(f"  {bench}")
    print(f"    total sequences        : {len(seqs)}")
    print(f"    exact matches to train : {exact}")
    print(f"    cluster overlap        : {n_over} ({frac:.1%})")
    print(f"    clean remainder        : {len(clean_idx)} "
          f"({sum(labs[i] for i in clean_idx)} positive)")
    if frac > 0.5:
        print(f"    [!] Over half of {bench} overlaps with training.")
        print("        Report THIS as the finding: no truly independent")
        print("        GI-specific ACP benchmark exists, which is precisely")
        print("        why building one was worth doing.")
    for f in [combined, out, out + ".clstr"]:
        if os.path.exists(f):
            os.remove(f)

ovl = pd.DataFrame(overlap_rows)
ovl.to_csv(path("external_overlap.csv"), index=False)

# ------------------------------------------- build graphs for clean sets
print("\n" + "=" * 64)
print("SCORING THE CLEAN REMAINDERS")
print("=" * 64)

usable = {b: v for b, v in clean_sets.items() if len(v[0]) >= 20}
if not usable:
    print("  No benchmark retains >=20 clean sequences after overlap removal.")
    print("\n  THAT IS THE RESULT. Write it up: the field's standard ACP")
    print("  benchmarks share near-identical sequences with any reasonable")
    print("  training set, so an honest external evaluation on them is not")
    print("  possible. This justifies the leakage-controlled split — the leakage-free")
    print("  GI-specific benchmark built in steps 01-04.")
    raise SystemExit(0)

import esm
MODEL_NAME, EMB_DIM, N_LAYERS = esm_choice()
print(f"loading ESM-2 ({MODEL_NAME}) to embed external sequences...")
emb_model, alphabet = esm.pretrained.load_model_and_alphabet_hub(MODEL_NAME)
bc = alphabet.get_batch_converter()
emb_model = emb_model.to(DEV).eval()

import math
PE_DIM = 32


def pe(length, dim):
    p = np.zeros((length, dim), dtype=np.float32)
    pos = np.arange(length)[:, None]
    div = np.exp(np.arange(0, dim, 2) * -(math.log(10000.0) / dim))
    p[:, 0::2] = np.sin(pos * div)
    p[:, 1::2] = np.cos(pos * div[: p[:, 1::2].shape[1]])
    return p


def build(seqs, labs):
    """Identical graph construction to step 03 — same thresholds, same types."""
    graphs = []
    for b0 in range(0, len(seqs), 8):
        chunk = seqs[b0:b0 + 8]
        _, _, toks = bc([(f"s{i}", s) for i, s in enumerate(chunk)])
        with torch.no_grad():
            o = emb_model(toks.to(DEV), repr_layers=[N_LAYERS],
                          return_contacts=True)
        reps = o["representations"][N_LAYERS].cpu().numpy()
        cms = o["contacts"].cpu().numpy()
        for r, s in enumerate(chunk):
            L = len(s)
            x = np.concatenate([reps[r, 1:L + 1, :], pe(L, PE_DIM)], axis=1)
            src, dst, typ = [], [], []

            def add(i, j, t):
                src.extend([i, j]); dst.extend([j, i]); typ.extend([t, t])

            for i in range(L - 1):
                add(i, i + 1, 0)
            for i in range(L):
                for j in range(i + 2, min(i + LOCAL_WINDOW + 1, L)):
                    add(i, j, 1)
            cm = cms[r, :L, :L]
            for i in range(L):
                for j in range(i + MIN_SEQSEP, L):
                    if cm[i, j] > CONTACT_THRESHOLD:
                        add(i, j, 2)
            if not src:
                add(0, 0, 0)
            g = Data(x=torch.tensor(x, dtype=torch.float32),
                     edge_index=torch.tensor([src, dst], dtype=torch.long),
                     edge_type=torch.tensor(typ, dtype=torch.long),
                     y=torch.tensor([float(labs[b0 + r])]))
            g.seq = s
            graphs.append(g)
    return graphs


# ---------------------------------------------------------- load models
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
    raise SystemExit("[STOP] no trained models found.")

val = pd.read_csv(path("ensemble_val_predictions.csv"))
THRESH, _ = mcc_optimal_threshold(val.y_true.values,
                                  val.y_pred_ensemble.values)
print(f"threshold {THRESH:.4f} (from validation — NOT retuned externally)\n")

ext_rows = []
for bench, (seqs, labs) in usable.items():
    graphs = build(seqs, labs)
    phys = torch.tensor(np.stack([phys_features(g.seq) for g in graphs]),
                        dtype=torch.float32)
    ld = DataLoader(graphs, batch_size=BATCH_TRAIN, shuffle=False)

    preds = []
    for m in models:
        pr, cur = [], 0
        with torch.no_grad():
            for b in ld:
                n = b.num_graphs
                pr.append(torch.sigmoid(
                    m(b.to(DEV), phys=phys[cur:cur + n].to(DEV))).cpu().numpy())
                cur += n
        preds.append(np.concatenate(pr))
    p = np.mean(preds, axis=0)
    y = np.array([float(g.y.item()) for g in graphs])

    if len(set(y)) < 2:
        print(f"  {bench}: single-class after cleaning — AUROC undefined, "
              f"skipping")
        continue

    M = full_metrics(y, p, THRESH)
    lo, hi = bootstrap_ci(y, p, "auroc")
    M.update({"benchmark": bench, "n": len(y), "n_positive": int(y.sum()),
              "ci_low": lo, "ci_high": hi})
    ext_rows.append(M)
    print(f"  {bench:8s} n={len(y):4d}  AUROC {M['auroc']:.4f} "
          f"[{lo:.4f}, {hi:.4f}]  F1 {M['f1']:.4f}  MCC {M['mcc']:.4f}")

ext = pd.DataFrame(ext_rows)
if len(ext):
    ext.to_csv(path("external_metrics.csv"), index=False)

# ------------------------------------------------------------- framing
print("\n" + "=" * 64)
print("HOW TO FRAME THIS IN THE PAPER")
print("=" * 64)
print("Published numbers on these benchmarks: ACP-EPC 0.984 accuracy on")
print("ACP99, 0.935 on ACP135; ESM2-GRU AUC 0.975 on ACP606. Those are")
print("tiny test sets — ACP99 has 99 sequences, so 0.984 is one or two")
print("errors — and the splitting protocol is generally unstated.")
print()
print("State plainly, in this order:")
print("  1. These sets are PAN-CANCER; GI-ACPNet is GI-specific. Any drop")
print("     is domain shift, and this is a generalisation check, not a")
print("     like-for-like comparison.")
print("  2. Overlapping clusters were REMOVED before scoring — see the")
print("     overlap table. Most published comparisons do not do this.")
print("  3. The threshold came from OUR validation set and was not")
print("     retuned on the external data.")
print()
if len(ext):
    best = ext.auroc.max()
    if best >= 0.85:
        print(f"  Best clean external AUROC {best:.4f} — this supports the")
        print("  offensive framing: not weaker, evaluated honestly.")
    else:
        print(f"  Best clean external AUROC {best:.4f}. Report the drop as")
        print("  domain shift and lean on the overlap table, which is the")
        print("  more interesting result anyway.")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.8))

if len(ovl):
    x = np.arange(len(ovl))
    ax1.bar(x, ovl.overlap_fraction * 100, color=OKABE_ITO["vermil"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(ovl.benchmark)
    ax1.set_ylabel("overlap with training (%)")
    ax1.set_title("Sequence-identity contamination")
    for i, r in enumerate(ovl.itertuples()):
        ax1.text(i, r.overlap_fraction * 100 + 1,
                 f"{r.overlap_fraction:.0%}\n(n={r.n_total})",
                 ha="center", fontsize=6)
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

if len(ext):
    x = np.arange(len(ext))
    ax2.bar(x, ext.auroc, color=OKABE_ITO["blue"],
            yerr=[ext.auroc - ext.ci_low, ext.ci_high - ext.auroc],
            capsize=3, ecolor="k", error_kw={"elinewidth": 0.7})
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(ext.benchmark, ext.n)])
    ax2.set_ylim(0.4, 1.0)
    ax2.set_ylabel("AUROC (95% CI)")
    t = ax2.set_title("Clean external performance")
    t.set_fontweight("bold")
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_22_external",
        caption_n=int(ext.n.sum()) if len(ext) else 0)

print("\n" + "=" * 64)
print("Step 22 complete. Next: python 05b_model_hybrid.py (the CNN ablation)")
print("=" * 64)
