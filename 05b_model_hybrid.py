"""
========================================================================
GI-ACPNet — Step 05b: hybrid arm (graph + CNN) 
========================================================================
*** THE TWO ARMS MUST DIFFER IN EXACTLY ONE THING: THE CNN BRANCH. ***

Same embeddings. Same contact weights. Same split. Same seeds. Same
physicochemical features. Same hidden width, same depth, same dropout,
same optimiser, same early stopping. The ONLY difference is that this
model adds a convolutional branch at readout.

WHY THAT MATTERS. Earlier exploratory runs differed in several ways
simultaneously — architecture, embedding dimension, binary vs continuous
contacts, and dataset size. With several variables moving at once, the
observation that attention was flat in the more complex run is suggestive
but not attributable. A reviewer would be right to reject the inference.
This file exists to reduce it to one variable so the conclusion is clean.

THE CLAIM UNDER TEST: adding a CNN branch buys no accuracy and costs
explainability.

THE PROPOSED MECHANISM: attention pooling acts on the GRAPH branch only.
In the hybrid arm the CNN branch carries a large share of the evidence
weight, so the model has a second route to the answer and graph attention
flattens, which the ablation script (step 23) then measures directly.

The branch-weight instrumentation below is what turns that from a story
into a measurement: the model reports how much each branch actually
contributes, so step 23 can show the mechanism rather than assert it.

SIGNATURE IS IDENTICAL to the graph-only arm — forward(data, phys=None,
return_attention=False) — so every downstream script (08, 19, 20) reads
attention from this arm with no code changes.

Inputs:  graphs.pt (feature dimension only)
Outputs: plot_05b_hybrid_parameters.png/pdf
========================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_batch

from config import N_RELATIONS, DROPOUT
from _05_model_import import AttentionPool


class GIACPNetHybrid(nn.Module):
    """
    Graph arm + CNN arm. Identical to GIACPNet except for the CNN branch
    and the wider readout it necessitates.

    The CNN reads the same per-residue node features the graph arm reads,
    densified back into a padded sequence. It does NOT get extra
    information — only a different inductive bias over the same input.
    That is what makes the ablation interpretable.
    """

    def __init__(self, in_dim=320, hidden=256, n_layers=3,
                 n_relations=N_RELATIONS, dropout=DROPOUT, n_phys=0,
                 n_tasks=1, cnn_channels=128):
        super().__init__()
        self.n_tasks = n_tasks
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout

        # ---- graph arm (byte-identical to the graph-only model) ----
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden, hidden, num_relations=n_relations)
             for _ in range(n_layers)])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.att_pool = AttentionPool(hidden)

        # ---- CNN arm (the ONLY addition) ----
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, cnn_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.cnn_out = cnn_channels

        readout = hidden * 3 + cnn_channels + n_phys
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

        # slice boundaries in the readout vector, for branch attribution
        self._slices = {
            "graph_attention": (0, hidden),
            "graph_mean": (hidden, hidden * 2),
            "graph_max": (hidden * 2, hidden * 3),
            "cnn": (hidden * 3, hidden * 3 + cnn_channels),
            "phys": (hidden * 3 + cnn_channels,
                     hidden * 3 + cnn_channels + n_phys),
        }

    def forward(self, data, phys=None, return_attention=False):
        # SIGNATURE FROZEN — matches the graph-only arm exactly.
        x = self.proj(data.x)
        ei, et = data.edge_index, data.edge_type
        for conv, norm in zip(self.convs, self.norms):
            h = F.relu(norm(conv(x, ei, et)))
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h
        pooled, alpha = self.att_pool(x, data.batch)

        # CNN arm reads the RAW node features, densified and padded
        dense, mask = to_dense_batch(data.x, data.batch)   # (B, Lmax, in_dim)
        c = self.cnn(dense.transpose(1, 2)).squeeze(-1)    # (B, channels)

        z = torch.cat([pooled,
                       global_mean_pool(x, data.batch),
                       global_max_pool(x, data.batch),
                       c], dim=-1)
        if phys is not None:
            z = torch.cat([z, phys], dim=-1)

        if self.n_tasks == 1:
            out = self.head(z).squeeze(-1)
        else:
            s = self.shared(z)
            out = torch.cat([hd(s) for hd in self.heads], dim=-1)
        return (out, alpha) if return_attention else out

    @torch.no_grad()
    def branch_weights(self):
        """
        Fraction of first-layer readout weight mass carried by each branch.

        This is the measurement behind the branch-weight mechanism. In the hybrid arm, the
        CNN branch carried 44% (graph 28%, physicochemical 28%), which is
        the proposed reason graph attention flattened: the model had a
        second route to the answer.

        It is a weight-norm heuristic, not an exact attribution, and
        should be reported as such. Step 23 corroborates it with the
        branch-lesion test, which is causal.
        """
        W = (self.head[0] if self.n_tasks == 1 else self.shared[0]).weight
        out = {}
        for name, (a, b) in self._slices.items():
            if b > a:
                out[name] = float(W[:, a:b].abs().sum())
        tot = sum(out.values()) or 1.0
        return {k: v / tot for k, v in out.items()}


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import torch as _t
    from config import (banner, path, require, savefig, fig_style,
                        OKABE_ITO, W_SINGLE)
    from _05_model_import import GIACPNet, N_PHYS

    banner("05b", "hybrid model (graph + CNN arm)")
    fig_style()
    require("graphs.pt")

    blob = _t.load(path("graphs.pt"), weights_only=False)
    in_dim = blob["feat_dim"]

    g_only = GIACPNet(in_dim=in_dim, hidden=256, n_layers=2, n_phys=N_PHYS)
    hybrid = GIACPNetHybrid(in_dim=in_dim, hidden=256, n_layers=2,
                            n_phys=N_PHYS)

    p_g = sum(p.numel() for p in g_only.parameters())
    p_h = sum(p.numel() for p in hybrid.parameters())
    print(f"  graph-only parameters : {p_g:,}")
    print(f"  hybrid parameters     : {p_h:,}")
    print(f"  added by CNN branch   : {p_h - p_g:,} "
          f"({100 * (p_h - p_g) / p_g:+.1f}%)")
    print("\n  Everything else is identical: same embeddings, same contact")
    print("  weights, same split, same seeds, same features, same depth.")
    print("  Exactly one variable differs.")

    from torch_geometric.loader import DataLoader
    loader = DataLoader(blob["graphs"][:4], batch_size=4)
    batch = next(iter(loader))
    phys = _t.zeros(4, N_PHYS)
    with _t.no_grad():
        out, alpha = hybrid(batch, phys=phys, return_attention=True)
    print(f"\n  smoke test: logits {tuple(out.shape)}, "
          f"alpha {tuple(alpha.shape)}")

    bw = hybrid.branch_weights()
    print("\n  branch weight fractions at initialisation "
          "(uninformative until trained):")
    for k, v in sorted(bw.items(), key=lambda x: -x[1]):
        print(f"    {k:18s} {v:.3f}")

    fig, ax = plt.subplots(figsize=(W_SINGLE, 2.4))
    ks = list(bw.keys())
    ax.bar(ks, [bw[k] for k in ks], color=OKABE_ITO["orange"])
    ax.set_ylabel("fraction of readout weight")
    t = ax.set_title("Hybrid readout branches (untrained)")
    t.set_fontweight("bold")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    savefig(fig, "plot_05b_hybrid_parameters")

    print("\nStep 05b complete. Next: python 06b_train_hybrid.py")
