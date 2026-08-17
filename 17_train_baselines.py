"""
========================================================================
GI-ACPNet — Step 17: eleven baselines
========================================================================
Eleven baselines on IDENTICAL features and IDENTICAL splits:

  ML : LogReg, SVM, KNN, RandomForest, ExtraTrees, LightGBM, CatBoost
  DL : ANN, DNN, CNN, BiLSTM

ALL ELEVEN STAY IN. This was asked twice and settled twice. Dropping CNN
and ExtraTrees because they score higher is post-hoc baseline pruning —
reviewers check for exactly this, CNN appears in nearly every ACP paper,
and DeLong already shows those gaps are non-significant (p = 0.58, 0.51).
Also, CNN is the branch under test in the CNN ablation; you cannot
make that argument without a CNN baseline in the table.

The baselines are NOT a contribution. Neither is DeLong/Holm testing, nor
CD-HIT splitting. They are good practice, not novelty. They are here to
show the model TIES with strong baselines, which supports the real
argument: at this dataset size the ceiling is the data, and what
distinguishes GI-ACPNet is residue-level interpretability that
pooled-feature models cannot produce.

FEATURE PARITY is the point. Every baseline gets the mean-pooled ESM-2
embedding plus the same 8 physicochemical descriptors GI-ACPNet sees at
readout. If baselines got weaker features, a tie would prove nothing.
Mean-pooling is also exactly what GI-ACPNet's interpretability advantage
is defined against: pooling discards residue identity, so no amount of
post-hoc analysis recovers which residue mattered.

Inputs:  graphs.pt, split_clustered.csv, ensemble_val_predictions.csv
Outputs: baseline_metrics.csv, baseline_predictions.csv,
         plot_17_baseline_bars.png/pdf
========================================================================
"""
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (banner, path, require, savefig, fig_style, device, SEEDS,
                    OURS, OKABE_ITO, W_DOUBLE)
from model_utils import (load_split_graphs, mcc_optimal_threshold,
                         full_metrics, flag_threshold_collapse, set_seed)
from _05_model_import import phys_features

warnings.filterwarnings("ignore")
banner("17", "eleven baselines (identical features and splits)")
fig_style()
require("graphs.pt", "split_clustered.csv", "ensemble_val_predictions.csv")

DEV = device()
SEED = SEEDS[0]
set_seed(SEED)

tr_g, va_g, te_g, meta = load_split_graphs("clustered")


def featurise(graphs):
    """
    Mean-pooled ESM-2 embedding + 8 physicochemical descriptors.

    Mean pooling over residues is the standard way non-graph models
    consume per-residue embeddings — and it is precisely the step that
    destroys residue-level attribution.
    """
    X = np.stack([
        np.concatenate([g.x.numpy().mean(axis=0), phys_features(g.seq)])
        for g in graphs
    ]).astype(np.float32)
    y = np.array([float(g.y.item()) for g in graphs])
    return X, y


Xtr, ytr = featurise(tr_g)
Xva, yva = featurise(va_g)
Xte, yte = featurise(te_g)
print(f"features: {Xtr.shape[1]}-dim "
      f"({meta['feat_dim']} mean-pooled + 8 physicochemical)")
print(f"train {len(ytr)}  val {len(yva)}  test {len(yte)}\n")

scaler = StandardScaler().fit(Xtr)
Xtr_s, Xva_s, Xte_s = (scaler.transform(x) for x in (Xtr, Xva, Xte))

results, val_probs, test_probs = [], {}, {}


def record(name, kind, p_val, p_test):
    """Threshold from validation, metrics on test. Same rule as step 07."""
    t, _ = mcc_optimal_threshold(yva, p_val)
    m = full_metrics(yte, p_test, t)
    m.update({"model": name, "type": kind})
    results.append(m)
    val_probs[name], test_probs[name] = p_val, p_test
    print(f"  {name:14s} AUROC {m['auroc']:.4f}  F1 {m['f1']:.4f}  "
          f"MCC {m['mcc']:.4f}  (thr {t:.2f})")
    flag_threshold_collapse(name, m)


# --------------------------------------------------------------- ML
print("classical ML:")
ML = {
    "LogReg": (LogisticRegression(max_iter=3000, C=1.0,
                                  random_state=SEED), True),
    "SVM": (SVC(probability=True, kernel="rbf", C=1.0,
                random_state=SEED), True),
    "KNN": (KNeighborsClassifier(n_neighbors=7), True),
    "RandomForest": (RandomForestClassifier(n_estimators=500, n_jobs=-1,
                                            random_state=SEED), False),
    "ExtraTrees": (ExtraTreesClassifier(n_estimators=500, n_jobs=-1,
                                        random_state=SEED), False),
}
try:
    from lightgbm import LGBMClassifier
    ML["LightGBM"] = (LGBMClassifier(n_estimators=400, learning_rate=0.05,
                                     random_state=SEED, verbose=-1), False)
except ImportError:
    print("  [warn] lightgbm unavailable — baseline skipped")
try:
    from catboost import CatBoostClassifier
    ML["CatBoost"] = (CatBoostClassifier(iterations=400, learning_rate=0.05,
                                         random_seed=SEED, verbose=0), False)
except ImportError:
    print("  [warn] catboost unavailable — baseline skipped")

for name, (clf, scale) in ML.items():
    A, B, C = (Xtr_s, Xva_s, Xte_s) if scale else (Xtr, Xva, Xte)
    clf.fit(A, ytr)
    record(name, "ML", clf.predict_proba(B)[:, 1], clf.predict_proba(C)[:, 1])


# --------------------------------------------------------------- DL
class ANN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(model, Xa, ya, Xb, Xc, epochs=120):
    """Train a dense net with early stopping on validation AUROC."""
    from sklearn.metrics import roc_auc_score
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor([(ya == 0).sum() / max((ya == 1).sum(), 1)],
                      device=DEV, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    ta = torch.tensor(Xa, device=DEV)
    tya = torch.tensor(ya, dtype=torch.float32, device=DEV)
    tb = torch.tensor(Xb, device=DEV)
    tc = torch.tensor(Xc, device=DEV)
    best, best_state, bad = -1, None, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = crit(model(ta), tya); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(tb)).cpu().numpy()
        try:
            a = roc_auc_score(yva, pv)
        except ValueError:
            a = 0.0
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return (torch.sigmoid(model(tb)).cpu().numpy(),
                torch.sigmoid(model(tc)).cpu().numpy())


print("\ndeep learning:")
set_seed(SEED)
record("ANN", "DL", *train_mlp(ANN(Xtr_s.shape[1]), Xtr_s, ytr, Xva_s, Xte_s))
set_seed(SEED)
record("DNN", "DL", *train_mlp(DNN(Xtr_s.shape[1]), Xtr_s, ytr, Xva_s, Xte_s))


# ------------------------------------------ sequence models (CNN, BiLSTM)
# These two read the per-residue embeddings directly, so they are the
# fairest possible sequence-level comparison.
def pad_seqs(graphs, maxlen):
    d = graphs[0].x.shape[1]
    out = np.zeros((len(graphs), maxlen, d), dtype=np.float32)
    for i, g in enumerate(graphs):
        a = g.x.numpy()[:maxlen]
        out[i, :len(a)] = a
    return out


MAXLEN = int(max(g.x.shape[0] for g in tr_g + va_g + te_g))
Ptr, Pva, Pte = (pad_seqs(g, MAXLEN) for g in (tr_g, va_g, te_g))
D = Ptr.shape[2]


class CNN(nn.Module):
    """The branch under test in the CNN ablation."""

    def __init__(self, d):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d, 128, 5, padding=2), nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1))
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                nn.Linear(128, 1))

    def forward(self, x):
        return self.fc(self.conv(x.transpose(1, 2))).squeeze(-1)


class BiLSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm = nn.LSTM(d, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(o.mean(dim=1)).squeeze(-1)


def train_seq(model, epochs=60, bs=32):
    from sklearn.metrics import roc_auc_score
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)],
                      device=DEV, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xa = torch.tensor(Ptr); ya = torch.tensor(ytr, dtype=torch.float32)
    best, best_state, bad = -1, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xa))
        for i in range(0, len(Xa), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(model(Xa[j].to(DEV)), ya[j].to(DEV))
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Pva).to(DEV))).cpu().numpy()
        try:
            a = roc_auc_score(yva, pv)
        except ValueError:
            a = 0.0
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 12:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return (torch.sigmoid(model(torch.tensor(Pva).to(DEV))).cpu().numpy(),
                torch.sigmoid(model(torch.tensor(Pte).to(DEV))).cpu().numpy())


set_seed(SEED)
record("CNN", "DL", *train_seq(CNN(D)))
set_seed(SEED)
record("BiLSTM", "DL", *train_seq(BiLSTM(D)))

# ------------------------------------------------------ add our model
ours_test = pd.read_csv(path("test_predictions.csv"))
ours_val = pd.read_csv(path("ensemble_val_predictions.csv"))
t_ours, _ = mcc_optimal_threshold(ours_val.y_true.values,
                                  ours_val.y_pred_ensemble.values)
m_ours = full_metrics(ours_test.y_true.values, ours_test.y_pred.values, t_ours)
m_ours.update({"model": OURS, "type": "GNN (ours)"})
results.append(m_ours)
val_probs[OURS] = ours_val.y_pred_ensemble.values
test_probs[OURS] = ours_test.y_pred.values

# ------------------------------------------------------------- save
res = pd.DataFrame(results).sort_values("auroc", ascending=False)
res.to_csv(path("baseline_metrics.csv"), index=False)
pd.DataFrame({"y_true": yte, **test_probs}).to_csv(
    path("baseline_predictions.csv"), index=False)
pd.DataFrame({"y_true": yva, **val_probs}).to_csv(
    path("baseline_val_predictions.csv"), index=False)

print("\n" + "=" * 64)
print(f"RANKING BY TEST AUROC (n={len(yte)})")
print("=" * 64)
for i, r in enumerate(res.itertuples(), 1):
    star = "  <-- ours" if r.model == OURS else ""
    print(f"  {i:2d}. {r.model:14s} {r.type:12s} {r.auroc:.4f}{star}")

rank = list(res.model).index(OURS) + 1
spread = res.auroc.max() - res.auroc.min()
print(f"\n  {OURS} ranks {rank} of {len(res)}; twelve families span "
      f"{spread:.4f} AUROC.")
print("  Ordering is NOT performance. Step 18 tests whether any of these")
print("  gaps is statistically distinguishable. In the graph-only arm, none was.")

# ---------------------------------------------------------------- plot
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.0))

r2 = res.sort_values("auroc")
cols = [OKABE_ITO["blue"] if m == OURS else OKABE_ITO["grey"]
        for m in r2.model]
ax1.barh(r2.model, r2.auroc, color=cols)
ax1.set_xlim(0.75, max(0.95, r2.auroc.max() + 0.02))
ax1.set_xlabel("test AUROC")
ax1.set_title("All models (ours in blue)")
for lbl in ax1.get_yticklabels():
    if lbl.get_text() == OURS:
        lbl.set_fontweight("bold")
ax1.text(-0.30, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

ax2.scatter(res.auroc, res.f1,
            color=[OKABE_ITO["blue"] if m == OURS else OKABE_ITO["grey"]
                   for m in res.model], s=18)
for r in res.itertuples():
    ax2.annotate(r.model, (r.auroc, r.f1), fontsize=5,
                 xytext=(2, 2), textcoords="offset points")
ax2.set_xlabel("test AUROC")
ax2.set_ylabel("test F1")
ax2.set_title("Ranking vs calibration")
ax2.text(-0.22, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_17_baseline_bars", caption_n=len(yte))

print("\n" + "=" * 64)
print("Step 17 complete. Next: python 18_compare_stats.py")
print("=" * 64)
