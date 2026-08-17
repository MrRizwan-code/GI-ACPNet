"""
========================================================================
GI-ACPNet — model_utils.py (shared helpers)
========================================================================
Functions used by more than one step. Kept here so that training,
evaluation, ablation and interpretation all load data and compute
metrics THE SAME WAY. Duplicating this logic across scripts is how
subtle inconsistencies creep in — a different threshold here, a
different pooling there — and those are exactly the inconsistencies a
reviewer finds.

Nothing in this file is a pipeline step. It is imported, not run.
========================================================================
"""
import os
import random

import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef)

from config import path, N_BOOTSTRAP

# torch is imported lazily inside the functions that need it. Several
# helpers here (mcc_optimal_threshold, full_metrics, bootstrap_ci,
# flag_threshold_collapse) are pure numpy/sklearn, and importing torch at
# module level would make them unusable for a quick check on a machine
# where the GPU stack is not yet installed.


def set_seed(seed):
    """
    Seed every RNG that affects training.

    Deterministic algorithms are NOT forced: on RGCNConv the deterministic
    kernels are much slower, and we control seed variance by running five
    seeds and reporting the spread rather than by pretending one run is
    exactly reproducible bit-for-bit.
    """
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_split_graphs(split="clustered"):
    """
    Load graphs.pt and divide it by the requested split.

    Returns (train_graphs, val_graphs, test_graphs, meta).

    The graphs carry `.idx`, which is the row index in pepgnn_master.csv,
    and the split file carries `pid`, which is the same number. That is
    the join key. If it ever breaks, the assertion below catches it
    rather than silently mixing splits.
    """
    import torch
    blob = torch.load(path("graphs.pt"), weights_only=False)
    graphs = blob["graphs"]
    sp = pd.read_csv(path(f"split_{split}.csv"))
    lookup = dict(zip(sp.pid, sp.split))

    missing = [g.idx for g in graphs if g.idx not in lookup]
    if missing:
        raise RuntimeError(
            f"{len(missing)} graph(s) have no split assignment. "
            f"graphs.pt and split_{split}.csv disagree — rebuild one of them.")

    tr = [g for g in graphs if lookup[g.idx] == "train"]
    va = [g for g in graphs if lookup[g.idx] == "val"]
    te = [g for g in graphs if lookup[g.idx] == "test"]
    assert len(tr) + len(va) + len(te) == len(graphs), "split lost graphs"
    return tr, va, te, blob


def make_phys_tensor(graphs):
    """Physicochemical descriptors for a list of graphs, in graph order."""
    import torch
    from _05_model_import import phys_features
    return torch.tensor(np.stack([phys_features(g.seq) for g in graphs]),
                        dtype=torch.float32)


def evaluate_model(model, loader, phys, dev, return_attention=False):
    """
    Run a model over a loader.

    Returns (auroc, auprc, probs, y_true), or with return_attention=True
    additionally a list of per-peptide attention arrays.

    Probabilities are sigmoid of the logit. The loader must NOT be
    shuffled, or the phys tensor rows will not line up with the graphs.
    """
    import torch
    model.eval()
    probs, ys, atts = [], [], []
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            n = batch.num_graphs
            pb = phys[cursor:cursor + n].to(dev)
            batch = batch.to(dev)
            if return_attention:
                out, alpha = model(batch, phys=pb, return_attention=True)
                bvec = batch.batch.cpu().numpy()
                a = alpha.detach().cpu().numpy()
                for i in range(n):
                    atts.append(a[bvec == i])
            else:
                out = model(batch, phys=pb)
            probs.append(torch.sigmoid(out).detach().cpu().numpy())
            ys.append(batch.y.view(-1).detach().cpu().numpy())
            cursor += n
    p = np.concatenate(probs)
    y = np.concatenate(ys)
    auroc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    auprc = average_precision_score(y, p) if len(set(y)) > 1 else float("nan")
    if return_attention:
        return auroc, auprc, p, y, atts
    return auroc, auprc, p, y


def mcc_optimal_threshold(y_true, y_prob):
    """
    Pick the decision threshold that maximises MCC.

    MUST be computed on VALIDATION data only. Tuning a threshold on the
    test set is a silent form of test-set fitting and inflates every
    threshold-dependent metric. Step 07 reads this value from validation
    and applies it to test without re-tuning.
    """
    grid = np.unique(np.round(np.linspace(0.01, 0.99, 197), 4))
    best_t, best_m = 0.5, -2.0
    for t in grid:
        m = matthews_corrcoef(y_true, (y_prob >= t).astype(int))
        if m > best_m:
            best_m, best_t = m, t
    return float(best_t), float(best_m)


def full_metrics(y_true, y_prob, threshold):
    """All reported metrics at a fixed, externally supplied threshold."""
    yh = (y_prob >= threshold).astype(int)
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, yh),
        "precision": precision_score(y_true, yh, zero_division=0),
        "recall": recall_score(y_true, yh, zero_division=0),
        "f1": f1_score(y_true, yh, zero_division=0),
        "mcc": matthews_corrcoef(y_true, yh),
        "threshold": threshold,
    }


def bootstrap_ci(y_true, y_prob, metric="auroc", n=N_BOOTSTRAP, seed=13):
    """
    Percentile bootstrap CI. Resamples PEPTIDES with replacement.

    Resamples that end up single-class are skipped rather than counted as
    a degenerate score, which would drag the interval.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fn = roc_auc_score if metric == "auroc" else average_precision_score
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(fn(y_true[idx], y_prob[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def flag_threshold_collapse(name, metrics):
    """
    Detect the BiLSTM failure mode: good ranking, useless classification.

    the graph-only BiLSTM scored AUROC 0.841 with accuracy 0.435 and F1 0.146 —
    it ranks peptides adequately but every probability sits on one side
    of the threshold. This must be flagged AUTOMATICALLY in the output
    rather than reported silently in a table where it looks like a
    normal row.
    """
    if metrics["auroc"] > 0.75 and (metrics["f1"] < 0.4 or
                                    metrics["accuracy"] < 0.6):
        print(f"    [!] THRESHOLD COLLAPSE — {name}: "
              f"AUROC {metrics['auroc']:.3f} but F1 {metrics['f1']:.3f} / "
              f"accuracy {metrics['accuracy']:.3f}")
        print("        Ranking is fine, calibration is not. Keep the row in")
        print("        the table and footnote it; do not quietly drop it.")
        return True
    return False
