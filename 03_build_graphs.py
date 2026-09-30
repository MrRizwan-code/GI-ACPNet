"""
========================================================================
GI-ACPNet - Step 03: build ESM-2 contact graphs
========================================================================
Turns each peptide sequence into a graph:

  NODES    one per residue. Features = ESM-2 per-residue embedding
           (1280-dim on GPU, 320-dim on CPU) + sinusoidal positional
           encoding. The positional encoding matters because ESM-2
           embeddings are contextual but the graph itself has no
           inherent notion of sequence order once you start passing
           messages along contact edges.

  EDGES    typed, so that each relation is learned separately:
             type 0  backbone     i -> i+1
             type 1  local window |i-j| <= 3
             type 2  long-range   predicted contact prob > 0.5
                                  AND |i-j| >= 4
           Type 2 is the relation a sequence-only model cannot see.
           Separating the three types means RGCNConv learns different
           weights for "next residue" and "folded-back contact" instead
           of blurring them into one adjacency. Note that type-2 edges
           are sparse on this dataset (see the summary printed at the
           end of this script and the edge-type breakdown reported in
           the manuscript).

FIRST RUN DOWNLOADS ESM-2 (~2.5 GB for the 650M model). Run under tmux:

    tmux new -s graphs
    python 03_build_graphs.py
    # detach with Ctrl-B then D; reattach with: tmux attach -t graphs

Batch size 8 is deliberate. Contact-map extraction holds an L x L
attention tensor per sequence per layer, so memory scales badly with
batch size even though the peptides are short. 8 fits comfortably in
24 GB alongside the 650M model.

RESUMABLE: writes shards of 200 peptides. If it dies at peptide 700,
re-running skips the first 600 and continues. A failure here must not
cost you the whole embedding pass.

Inputs:  pepgnn_master.csv
Outputs: graphs.pt (list of PyG Data objects), graph_stats.csv,
         plot_03_graph_size_distribution.png/pdf
========================================================================
"""
import gc
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from config import (banner, path, require, savefig, fig_style, device,
                    esm_choice, BATCH_GRAPH, CONTACT_THRESHOLD, LOCAL_WINDOW,
                    MIN_SEQSEP, OKABE_ITO, W_DOUBLE)

banner("03", "build ESM-2 contact graphs")
fig_style()
require("pepgnn_master.csv")

DEV = device()
MODEL_NAME, EMB_DIM, N_LAYERS = esm_choice()
print(f"device        : {DEV}")
print(f"ESM-2 model   : {MODEL_NAME} ({EMB_DIM}-dim, layer {N_LAYERS})")
print(f"batch size    : {BATCH_GRAPH}")
if DEV.type == "cpu":
    print("\n[warn] No GPU detected. Falling back to the 8M/320-dim model.")
    print("       This is fine for debugging but is NOT the configuration")
    print("       the paper reports. Check nvidia-smi before a real run.")

master = pd.read_csv(path("pepgnn_master.csv"))
print(f"peptides      : {len(master)}\n")

# ------------------------------------------------------------- ESM-2
print("loading ESM-2 (first run downloads the weights, be patient)...")
t0 = time.time()
import esm

model, alphabet = esm.pretrained.load_model_and_alphabet_hub(MODEL_NAME)
batch_converter = alphabet.get_batch_converter()
model = model.to(DEV).eval()
print(f"loaded in {time.time() - t0:.1f}s\n")


def positional_encoding(length, dim):
    """
    Standard sinusoidal positional encoding.

    Gives the model an explicit, continuous notion of "where in the
    peptide am I", which matters for the amphipathicity analysis in
    step 20 — helical periodicity is a positional property.
    """
    pe = np.zeros((length, dim), dtype=np.float32)
    pos = np.arange(length)[:, None]
    div = np.exp(np.arange(0, dim, 2) * -(math.log(10000.0) / dim))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


PE_DIM = 32


def build_edges(L, contacts):
    """
    Build the typed edge list for one peptide.

    Returns (edge_index [2, E], edge_type [E]) as int64 tensors.
    Edges are undirected, stored in both directions, because message
    passing should flow both ways along the backbone and across contacts.
    """
    src, dst, typ = [], [], []

    def add(i, j, t):
        src.append(i); dst.append(j); typ.append(t)
        src.append(j); dst.append(i); typ.append(t)

    # type 0 — backbone
    for i in range(L - 1):
        add(i, i + 1, 0)

    # type 1 — local window (skip i+1, already backbone)
    for i in range(L):
        for j in range(i + 2, min(i + LOCAL_WINDOW + 1, L)):
            add(i, j, 1)

    # type 2 — predicted long-range contact
    n_contact = 0
    if contacts is not None:
        for i in range(L):
            for j in range(i + MIN_SEQSEP, L):
                if contacts[i, j] > CONTACT_THRESHOLD:
                    add(i, j, 2)
                    n_contact += 1

    if not src:  # single-residue edge case; self-loop keeps PyG happy
        add(0, 0, 0)

    ei = torch.tensor([src, dst], dtype=torch.long)
    et = torch.tensor(typ, dtype=torch.long)
    return ei, et, n_contact


# ---------------------------------------------------------- resumable
SHARD = 200
os.makedirs(path("graph_shards"), exist_ok=True)


def shard_file(k):
    return path("graph_shards", f"shard_{k:04d}.pt")


from torch_geometric.data import Data

n_shards = math.ceil(len(master) / SHARD)
done = [k for k in range(n_shards) if os.path.exists(shard_file(k))]
if done:
    print(f"resuming: {len(done)}/{n_shards} shards already built "
          f"({len(done) * SHARD} peptides)\n")

stats = []
t_start = time.time()

for k in range(n_shards):
    if os.path.exists(shard_file(k)):
        continue
    lo, hi = k * SHARD, min((k + 1) * SHARD, len(master))
    chunk = master.iloc[lo:hi]
    shard_graphs = []

    for b0 in range(0, len(chunk), BATCH_GRAPH):
        rows = chunk.iloc[b0:b0 + BATCH_GRAPH]
        data_list = [(f"p{i}", s) for i, s in
                     zip(rows.index, rows.sequence.tolist())]
        _, _, toks = batch_converter(data_list)
        toks = toks.to(DEV)

        with torch.no_grad():
            out = model(toks, repr_layers=[N_LAYERS], return_contacts=True)
        reps = out["representations"][N_LAYERS].cpu().numpy()
        cmaps = out["contacts"].cpu().numpy()
        del out
        if DEV.type == "cuda":
            torch.cuda.empty_cache()

        for r, (idx, row) in enumerate(rows.iterrows()):
            seq = row.sequence
            L = len(seq)
            # token 0 is BOS, so residues are tokens 1..L
            emb = reps[r, 1:L + 1, :]
            pe = positional_encoding(L, PE_DIM)
            x = np.concatenate([emb, pe], axis=1).astype(np.float32)

            cm = cmaps[r, :L, :L]
            ei, et, n_ct = build_edges(L, cm)

            g = Data(
                x=torch.from_numpy(x),
                edge_index=ei,
                edge_type=et,
                y=torch.tensor([float(row.is_positive)]),
            )
            g.seq = seq
            g.idx = int(idx)
            shard_graphs.append(g)

            stats.append({
                "idx": int(idx), "length": L,
                "n_nodes": L, "n_edges": int(ei.shape[1]),
                "n_contact_edges": n_ct * 2,
                "is_positive": int(row.is_positive),
            })

    torch.save(shard_graphs, shard_file(k))
    elapsed = time.time() - t_start
    pct = (k + 1) / n_shards
    eta = elapsed / pct - elapsed if pct > 0 else 0
    print(f"  shard {k + 1:3d}/{n_shards}  peptides {lo}-{hi}  "
          f"[{elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left]")
    del shard_graphs
    gc.collect()

# ------------------------------------------------------------- merge
print("\nmerging shards...")
graphs = []
for k in range(n_shards):
    graphs.extend(torch.load(shard_file(k), weights_only=False))
print(f"  {len(graphs)} graphs")

feat_dim = graphs[0].x.shape[1]
torch.save({"graphs": graphs, "feat_dim": feat_dim,
            "esm_model": MODEL_NAME, "emb_dim": EMB_DIM, "pe_dim": PE_DIM},
           path("graphs.pt"))

stats_df = pd.DataFrame(stats)
if len(stats_df):
    stats_df.to_csv(path("graph_stats.csv"), index=False)

print("\n" + "=" * 64)
print("GRAPH SUMMARY")
print("=" * 64)
print(f"  graphs built        : {len(graphs)}")
print(f"  node feature dim    : {feat_dim}  ({EMB_DIM} ESM-2 + {PE_DIM} positional)")
if len(stats_df):
    print(f"  nodes  min/mean/max : {stats_df.n_nodes.min()} / "
          f"{stats_df.n_nodes.mean():.1f} / {stats_df.n_nodes.max()}")
    print(f"  edges  min/mean/max : {stats_df.n_edges.min()} / "
          f"{stats_df.n_edges.mean():.1f} / {stats_df.n_edges.max()}")
    print(f"  contact edges (mean): {stats_df.n_contact_edges.mean():.1f}")
    zero_ct = int((stats_df.n_contact_edges == 0).sum())
    print(f"  peptides with NO long-range contact edge: {zero_ct} "
          f"({100 * zero_ct / len(stats_df):.1f}%)")
    if zero_ct > 0.5 * len(stats_df):
        print("\n  [!] More than half the peptides have no type-2 edge.")
        print("      That is plausible for very short peptides but worth")
        print("      checking — if it is near 100%, the contact threshold")
        print("      (config.CONTACT_THRESHOLD) is too strict and the")
        print("      relational structure collapses to a chain.")

# ---------------------------------------------------------------- plot
if len(stats_df):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

    ax1.hist(stats_df.n_nodes, bins=30, color=OKABE_ITO["blue"])
    ax1.set_xlabel("nodes (residues)")
    ax1.set_ylabel("peptides")
    ax1.set_title("Graph size")
    ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
             fontsize=10, fontweight="bold", va="top")

    ax2.scatter(stats_df.n_nodes, stats_df.n_edges, s=3, alpha=0.4,
                color=OKABE_ITO["green"])
    ax2.set_xlabel("nodes")
    ax2.set_ylabel("edges")
    ax2.set_title("Edges vs nodes")
    ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
             fontsize=10, fontweight="bold", va="top")

    fig.tight_layout()
    savefig(fig, "plot_03_graph_size_distribution", caption_n=len(graphs))

print("\n" + "=" * 64)
print("Step 03 complete. Saved graphs.pt")
print("  Shards kept in graph_shards/ — delete them once you are")
print("  confident graphs.pt is good, they are only for resuming.")
print("  Next: python 04_split_no_leakage.py")
print("=" * 64)
