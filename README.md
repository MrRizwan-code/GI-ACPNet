# GI-ACPNet

Controlled graph neural network framework for rigorous evaluation and
faithful interpretation of anticancer peptide (ACP) prediction in
gastrointestinal cancers.

GI-ACPNet is a relational graph convolutional network (R-GCN) over
ESM-2 residue graphs with gated attention pooling. The repository contains
the full pipeline used in the manuscript: data construction under
sequence-identity-controlled splitting, model training, an eleven-baseline
comparison with DeLong/Holm testing, attention-faithfulness evaluation,
residue-level biological analysis, conformal uncertainty, and a controlled
CNN-branch ablation.

The scripts are numbered and run **one at a time**, each inspected before
the next. Nothing chains automatically; a failure at a late step does not
invalidate earlier steps.

---

## Requirements

- Python 3.10+
- PyTorch and PyTorch Geometric (RGCNConv, attention pooling)
- ESM-2 (`esm2_t33_650M_UR50D`, 1280-dim)
- scikit-learn, LightGBM, CatBoost
- CD-HIT (`conda install -c bioconda cd-hit`)
- A CUDA GPU is recommended (developed on an RTX 3090)

Install Python dependencies with `pip install -r requirements.txt`.
Install `scikit-learn` (not the `sklearn` stub).

---

## Setup

```bash
export GIACPNET_DIR=$HOME/giacpnet
mkdir -p $GIACPNET_DIR
cd /path/to/scripts
python config.py            # confirms paths and device
```

Add the export to `~/.bashrc` so it survives a reconnect. Every script
reads `GIACPNET_DIR`; none hardcodes a directory. Run long steps under
`tmux` so a dropped SSH session does not kill them. `python check_status.py`
reports which steps are done and prints the next command.

---

## Run order

| Step | Command | Produces |
|---|---|---|
| 00 | `python 00_setup.py` | verified environment |
| 01 | `python 01_fetch_data.py` | positives (dual-query), negatives |
| 02 | `python 02_clean_merge.py` | merged master table |
| 03 | `python 03_build_graphs.py` | `graphs.pt` (ESM-2 contact graphs) |
| 04 | `python 04_split_no_leakage.py` | clustered + random splits |
| 05 | `python 05_model.py` | architecture, smoke test |
| 06 | `python 06_train.py` | depth sweep + 5-seed ensemble |
| 06r | `python 06_train.py --split random` | random-split ensemble |
| 07 | `python 07_evaluate.py` | locked test results |
| 07r | `python 07_evaluate.py --split random` | random-split test results |
| 17 | `python 17_train_baselines.py` | eleven baselines |
| 18 | `python 18_compare_stats.py` | DeLong + Holm + split comparison |
| 08 | `python 08_interpret.py` | attention interpretation |
| 19 | `python 19_faithfulness.py` | attention-faithfulness test |
| 20 | `python 20_biology.py` | residue significance, amphipathicity |
| 21 | `python 21_uncertainty.py` | conformal prediction sets |
| 22 | `python 22_external.py` | external scoring + overlap check |
| 05b | `python 05b_model_hybrid.py` | hybrid (graph + CNN) architecture |
| 06b | `python 06b_train_hybrid.py` | hybrid ensemble |
| 23 | `python 23_ablation.py` | CNN-branch ablation |

`RUN_ALL.sh` runs the sequence end to end, but the first pass is best done
step by step: several steps print output worth reading.

---

## Dataset

Positives are GI-cancer anticancer peptides retrieved from CancerPPD2 via a
dual-query fetch (tissue terms and GI-derived cell lines); negatives are
curated non-ACP peptides from the ACP-DL benchmark (ACP740 + ACP240). After
cleaning and de-duplication the dataset is **784 peptides (432 positive,
352 negative)**, lengths 5–50 residues.

Splitting is sequence-identity-controlled: peptides are clustered with
CD-HIT at 0.80 identity and clusters are assigned wholly to train,
validation, or test, so no test peptide shares a cluster with training.
A random split is also produced for the clustered-vs-random comparison.

---

## Key outputs

| File | Content |
|---|---|
| `test_metrics.csv` | locked-test performance (AUROC, AUPRC, etc.) |
| `model_comparison_stats.csv` | DeLong + Holm across all baselines |
| `split_comparison_summary.csv` | clustered vs random split |
| `faithfulness_summary.csv` | comprehensiveness / sufficiency |
| `biology_aa_tests.csv` | residue enrichment, FDR-corrected |
| `conformal_coverage.csv` | conformal set coverage |
| `ablation_results.csv` | CNN-branch ablation |
| `split_clustered.csv` | the leakage-controlled split |

Outputs on ephemeral compute do not survive instance destruction; download
priority files (`graphs.pt`, `test_metrics.csv`, `ablation_results.csv`) as
you go.

**On external validation (`22_external.py`).** This step scores the
field-standard ACP606/135/99 benchmarks as an *exploratory generalisation
check under domain shift*, not a leakage-free external validation. Those
sets are pan-cancer while this model is GI-specific, and every set is
clustered against the training data first, with overlapping clusters
removed and reported. No truly independent, leakage-free GI-specific ACP
benchmark currently exists; the main evaluation is therefore the
sequence-identity-controlled internal split.

---

## Reference values

Locked test set (n = 156), clustered split:

```
AUROC 0.921 (95% CI 0.876–0.955)   AUPRC 0.936
```

DeLong + Holm across twelve model families: no significant differences
after correction; the families span roughly 0.018 AUROC, and the seed
spread exceeds the gap to the nearest baseline. This is a data-bound
performance ceiling rather than a claim of superiority.

CNN ablation: adding a convolutional branch produces no significant
accuracy change while sharply reducing the spread and active/inactive
contrast of residue attention, because attention pooling acts on the graph
branch only.

Numbers well above the reference AUROC should prompt a leakage check
(confirm the clustered split was used) before being treated as an
improvement.

---

## Notes on implementation

- **DeLong variance guard.** When the DeLong variance is non-finite or
  non-positive (e.g. two identical prediction columns), `18_compare_stats.py`
  raises rather than returning `p = 1.0`, so a failed comparison is never
  reported as a real tie. This is self-verified on every run.
- **Test set opens once.** `07_evaluate.py` writes a lock file the first
  time the test set is scored; re-running requires an explicit override and
  should be disclosed.
- **Baselines are kept in full.** All eleven baselines remain in the
  comparison table regardless of ranking; baselines are not pruned
  post hoc.
- **Depth.** A shallow depth (1–3 layers) is expected: peptide graphs
  average ~21 residues, message passing saturates after a few hops, and
  deeper stacks over-smooth.

---

## License

MIT. See `LICENSE`.

## Citation

Citation details will be added on publication.
