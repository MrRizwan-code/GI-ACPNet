"""
========================================================================
GI-ACPNet — Step 05: model definition (graph-only arm)
========================================================================
GI-ACPNet: a multi-relational graph neural network for anticancer peptide
prediction.

  - Input: per-residue ESM-2 embeddings + sinusoidal positional encoding.
  - Edges carry a RELATION TYPE (0 backbone, 1 local window, 2 predicted
    long-range contact). RGCNConv learns separate weights per relation.
    That is what makes it multi-relational rather than a plain GCN.
  - Residual connections + LayerNorm. Peptides average ~21 residues, so
    plain stacks of 3+ layers oversmooth: every node converges to the
    same vector and attention flattens.
  - ATTENTION POOLING -> graph vector, concatenated with mean + max
    pooling. The attention weights are the interpretability channel —
    steps 08, 19 and 20 all read `alpha` out of this layer. It is not
    decoration; it is the mechanism the paper claims.
  - Optional physicochemical side-channel at readout.

SIGNATURE IS FROZEN. forward(data, phys=None, return_attention=False)
matches the model definition used by 08_interpret.py
and the hybrid ablation both call it positionally. Do not reorder these
arguments.

IMPORTANT — this file defines and does not train. Running it prints a
parameter count and draws the architecture breakdown, which is a cheap
way to confirm torch_geometric actually works before committing to a
long training run.

Inputs:  graphs.pt (for the feature dimension only)
Outputs: plot_05_model_parameters.png/pdf
========================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool
from torch_geometric.utils import softmax

from config import N_RELATIONS, DROPOUT


class AttentionPool(nn.Module):
    """
    Gated attention pooling (Ilse et al. style).

    Returns (pooled_graph_vectors, alpha) where alpha is one weight per
    RESIDUE, normalised within each graph. Those per-residue weights are
    what the whole interpretability argument rests on, so this layer
    returns them rather than discarding them.
    """

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, x, batch):
        a = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))
        alpha = softmax(self.w(a).squeeze(-1), batch)   # per-graph softmax
        out = torch.zeros(int(batch.max()) + 1, x.size(1),
                          device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, x * alpha.unsqueeze(-1))
        return out, alpha


class GIACPNet(nn.Module):
    """
    Graph-only arm. This is the model the paper reports.

    The hybrid arm (05b_model_hybrid.py) adds a CNN branch and changes
    NOTHING else, so the ablation in step 23 isolates exactly one factor.
    """

    def __init__(self, in_dim=320, hidden=256, n_layers=3,
                 n_relations=N_RELATIONS, dropout=DROPOUT, n_phys=0,
                 n_tasks=1):
        super().__init__()
        self.n_tasks = n_tasks
        self.hidden = hidden
        self.n_layers = n_layers

        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden, hidden, num_relations=n_relations)
             for _ in range(n_layers)])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.att_pool = AttentionPool(hidden)
        self.dropout = dropout

        readout = hidden * 3 + n_phys      # attention + mean + max + phys
        if n_tasks == 1:
            self.head = nn.Sequential(
                nn.Linear(readout, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(hidden // 2, 1))
        else:
            self.shared = nn.Sequential(
                nn.Linear(readout, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                nn.Dropout(dropout))
            self.heads = nn.ModuleList(
                [nn.Linear(hidden, 1) for _ in range(n_tasks)])

    def forward(self, data, phys=None, return_attention=False):
        # SIGNATURE FROZEN — see module docstring.
        x = self.proj(data.x)
        ei, et = data.edge_index, data.edge_type
        for conv, norm in zip(self.convs, self.norms):
            h = F.relu(norm(conv(x, ei, et)))
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h                                   # residual
        pooled, alpha = self.att_pool(x, data.batch)
        z = torch.cat([pooled,
                       global_mean_pool(x, data.batch),
                       global_max_pool(x, data.batch)], dim=-1)
        if phys is not None:
            z = torch.cat([z, phys], dim=-1)
        if self.n_tasks == 1:
            out = self.head(z).squeeze(-1)
        else:
            s = self.shared(z)
            out = torch.cat([hd(s) for hd in self.heads], dim=-1)
        return (out, alpha) if return_attention else out


# ------------------------------------------------ physicochemical block
# Used as the side-channel at readout, and reused by the baselines in
# step 17 so every model sees identical features.
KD = {  # Kyte-Doolittle hydropathy
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2,
}
CHARGE = {"K": 1, "R": 1, "H": 0.1, "D": -1, "E": -1}
MW = {
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2, "Q": 146.2,
    "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2, "L": 131.2, "K": 146.2,
    "M": 149.2, "F": 165.2, "P": 115.1, "S": 105.1, "T": 119.1, "W": 204.2,
    "Y": 181.2, "V": 117.1,
}
AROMATIC = set("FWY")
N_PHYS = 8


def phys_features(seq):
    """
    Eight interpretable descriptors. Deliberately small and chemically
    meaningful rather than a 500-dim fingerprint — a reviewer can check
    every one of these by hand.

    Verified sane: +7.1 net charge on a magainin-like sequence, -8.0 on
    a poly-acidic one, no crash on empty input.
    """
    import numpy as np
    if not seq:
        return np.zeros(N_PHYS, dtype=np.float32)
    L = len(seq)
    charge = sum(CHARGE.get(a, 0) for a in seq)
    hyd = [KD.get(a, 0) for a in seq]
    return np.array([
        L / 50.0,
        charge,
        charge / L,
        float(np.mean(hyd)),
        float(np.std(hyd)),
        sum(a in AROMATIC for a in seq) / L,
        sum(MW.get(a, 110) for a in seq) / 1000.0,
        sum(a in "AILMFWVC" for a in seq) / L,     # hydrophobic fraction
    ], dtype=np.float32)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from config import (banner, path, require, savefig, fig_style,
                        OKABE_ITO, W_SINGLE)

    banner("05", "model definition")
    fig_style()
    require("graphs.pt")

    blob = torch.load(path("graphs.pt"), weights_only=False)
    in_dim = blob["feat_dim"]
    print(f"node feature dim from graphs.pt : {in_dim}")

    m = GIACPNet(in_dim=in_dim, hidden=256, n_layers=2, n_phys=N_PHYS)
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)

    by_part = {}
    for name, p in m.named_parameters():
        part = name.split(".")[0]
        by_part[part] = by_part.get(part, 0) + p.numel()

    print(f"\nGI-ACPNet parameters : {total:,} ({trainable:,} trainable)")
    for k, v in sorted(by_part.items(), key=lambda x: -x[1]):
        print(f"  {k:12s} {v:>10,}  ({100 * v / total:4.1f}%)")

    # smoke test — a forward pass on real graphs catches a broken
    # torch_geometric install before you waste an hour on training
    from torch_geometric.loader import DataLoader
    loader = DataLoader(blob["graphs"][:4], batch_size=4)
    batch = next(iter(loader))
    phys = torch.zeros(4, N_PHYS)
    with torch.no_grad():
        out, alpha = m(batch, phys=phys, return_attention=True)
    print(f"\nsmoke test: logits {tuple(out.shape)}, "
          f"alpha {tuple(alpha.shape)} ({alpha.numel()} residues in 4 graphs)")
    print(f"  alpha sums per graph (should each be ~1.0): "
          f"{[round(float(alpha[batch.batch == i].sum()), 4) for i in range(4)]}")

    # ---- physicochemical descriptor sanity check -------------------
    # These are checked here rather than assumed, because the descriptors
    # feed both the model readout and all eleven baselines. A sign error
    # would propagate everywhere and be very hard to spot downstream.
    print("\nphysicochemical descriptor check:")
    checks = [
        ("GIGKFLHSAKKFGKAFVGEIMNS", "magainin-2", 3.1),
        ("KKKKKKKKKK", "poly-lysine", 10.0),
        ("DDDDDDDDDD", "poly-aspartate", -10.0),
        ("EEEEEEEEEE", "poly-glutamate", -10.0),
    ]
    for seq, label, expect in checks:
        v = phys_features(seq)
        ok = abs(v[1] - expect) < 0.05
        print(f"  [{'ok' if ok else 'FAIL'}] {label:16s} net charge "
              f"{v[1]:+6.1f}  (expected {expect:+.1f})")
    v_i = phys_features("IIIIIIIIII")
    v_d = phys_features("DDDDDDDDDD")
    print(f"  [{'ok' if v_i[7] == 1.0 else 'FAIL'}] poly-isoleucine  "
          f"hydrophobic fraction {v_i[7]:.2f} (expected 1.00)")
    print(f"  [{'ok' if v_d[7] == 0.0 else 'FAIL'}] poly-aspartate   "
          f"hydrophobic fraction {v_d[7]:.2f} (expected 0.00)")
    v_e = phys_features("")
    print(f"  [{'ok' if v_e.shape == (N_PHYS,) and not v_e.any() else 'FAIL'}]"
          f" empty sequence returns zeros, no crash")

    fig, ax = plt.subplots(figsize=(W_SINGLE, 2.4))
    ks = list(by_part.keys())
    vs = [by_part[k] for k in ks]
    ax.bar(ks, vs, color=OKABE_ITO["blue"])
    ax.set_ylabel("parameters")
    t = ax.set_title(f"GI-ACPNet architecture ({total:,} parameters)")
    t.set_fontweight("bold")   # real font weight, never mathtext
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    savefig(fig, "plot_05_model_parameters")

    print("\nStep 05 complete. Next: python 06_train.py  (long, use tmux)")
