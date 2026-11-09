# GI-ACPNet

Leakage-controlled benchmarking of graph neural networks for anticancer peptide (ACP)
prediction in gastrointestinal cancers, with faithfulness-tested attention and quantified
uncertainty.

GI-ACPNet is a relational graph convolutional network (R-GCN) over ESM-2 residue graphs with
gated attention pooling. This repository contains the full pipeline used in the manuscript:
dataset construction, sequence-disjoint partitioning, model training, an eleven-baseline
comparison with DeLong/Holm testing, attention-faithfulness evaluation, residue-level
biological analysis, conformal uncertainty, and controlled ablations.

> **Revision R2 (November 2026).** The evaluation partition was rebuilt so that the 80%
> sequence-identity boundary is enforced during construction rather than checked afterwards.
> The CD-HIT partition used previously left 32 of 156 test peptides with a training peptide at
> or above 80% identity. The new partition has none. All models were retrained on it. See
> "What changed in R2" below.

---

## Requirements

- Python 3.10+ (the reported run used Python 3.12)
- PyTorch and PyTorch Geometric (RGCNConv, attention pooling)
- ESM-2 (`esm2_t33_650M_UR50D`, 1280-dim)
- scikit-learn, LightGBM, CatBoost, statsmodels
- A CUDA GPU is recommended

`requirements.txt` is the complete environment record of the reported run (180 packages).
Install `scikit-learn`, not the `sklearn` stub.

## Setup

```bash
export GIACPNET_DIR=$HOME/giacpnet
mkdir -p $GIACPNET_DIR
cd /path/to/scripts
python config.py            # confirms paths and device
```

Every script reads `GIACPNET_DIR`; none hardcodes a directory. `python check_status.py` reports
which steps are done and prints the next command.

---

## Reproducing the reported (R2) results

1. Build the dataset and graphs:
   `python 00_setup.py`, `python 01_fetch_data.py`, `python 02_clean_merge.py`,
   `python 03_build_graphs.py` (produces `graphs.pt`).
2. Build the sequence-disjoint partition:
   `python 04_split_graph_disjoint.py` (threshold 0.80, seed 13). It aligns all 306,936
   sequence pairs (Smith-Waterman, identity over the shorter sequence, no length-ratio
   restriction), joins pairs at or above 80% identity, assigns each connected component whole
   to one partition, and refuses to write a split that fails its boundary assertions.
   The exact partition used in the paper is in `data/partition/`. To use it directly, copy the
   files in `data/partition/dropin/` into `$GIACPNET_DIR`; they carry the filenames the
   pipeline expects.
3. Run the full analysis at the fixed architecture:
   `bash r2_runs/B5_final_fixed_arch.sh` (main run, all downstream analyses, and the
   edge-removal ablation), then `bash r2_runs/B6_replication_variance.sh` (four replicate
   runs).
4. Matched-subset analysis (Results 3.1.3, Table S3):
   `python matched_subset_analysis.py results`

### Architecture

On the sequence-disjoint partition the depth-and-width sweep in `06_train.py` did not select a
configuration reproducibly. Two identical runs chose 128 units × 5 layers and 256 units × 6
layers, because the top configurations differ by less than the run-to-run variation. The
architecture was therefore fixed at **3 layers × 128 hidden units** rather than re-selected.
`B5_final_fixed_arch.sh` does this by writing a one-row `sweep_results.csv` (its `val_auroc`
value is a placeholder, not a measurement) and running `06_train.py --skip-sweep`. The
comments in that script describe 3 × 128 as the configuration of the previous revision. That
is true for depth only: the previous revision used 256 hidden units. Both genuine sweeps are
in `evidence/sweep_instability/`.

### Edge-removal ablation

Setting `GIACPNET_STRIP_EDGES=1` empties every graph's edge set, so each relational
convolution becomes a per-residue transform with no message passing (see `model_utils.py`).

---

## Run order (individual scripts)

| Step | Command | Produces |
|---|---|---|
| 00 | `python 00_setup.py` | verified environment |
| 01 | `python 01_fetch_data.py` | positives (dual-query), negatives |
| 02 | `python 02_clean_merge.py` | merged master table |
| 03 | `python 03_build_graphs.py` | `graphs.pt` (ESM-2 contact graphs) |
| 04 | `python 04_split_graph_disjoint.py` | **sequence-disjoint partition (R2)** |
| 05 | `python 05_model.py` | architecture, smoke test |
| 06 | `python 06_train.py` | 5-seed ensemble (sweep, or `--skip-sweep`) |
| 07 | `python 07_evaluate.py` | locked test results |
| 17 | `python 17_train_baselines.py` | eleven baselines |
| 18 | `python 18_compare_stats.py` | DeLong + Holm |
| 08 | `python 08_interpret.py` | attention interpretation |
| 19 | `python 19_faithfulness.py` | attention-faithfulness test |
| 20 | `python 20_biology.py` | residue composition, amphipathicity |
| 21 | `python 21_uncertainty.py` | conformal prediction sets |
| 22 | `python 22_external.py` | external scoring + overlap check |
| 05b | `python 05b_model_hybrid.py` | hybrid (graph + CNN) architecture |
| 06b | `python 06b_train_hybrid.py` | hybrid ensemble |
| 23 | `python 23_ablation.py` | CNN-branch ablation |
| 24 | `python 24_repeated_splits.py` | repeated-split robustness (previous partition) |

Supporting tools: `a1_identity_audit.py` (pairwise training-test identity audit),
`sw_align.py` (two independent Smith-Waterman aligners used to cross-check identities),
`matched_subset_analysis.py` (source-confounding analysis).

`04_split_no_leakage.py` is the CD-HIT partitioner of the previous revision. It is kept for
the record only; its partition does not enforce the pairwise boundary.

---

## Dataset

Positives are GI-cancer anticancer peptides from CancerPPD2 (tissue terms and GI-derived cell
lines); negatives are non-ACP peptides from the ACP-DL benchmark (ACP740 + ACP240). After
cleaning and de-duplication the dataset is **784 peptides (432 positive, 352 negative)**,
lengths 5–50 residues. The R2 partition is 470 / 157 / 157 (train / validation / test).

## Repository contents

| Path | Content |
|---|---|
| `data/partition/` | the sequence-disjoint partition, component map, boundary summary, per-test-peptide nearest identity; `dropin/` holds the same split under pipeline filenames |
| `results/` | all outputs of the reported run (test metrics, confidence intervals, baselines, DeLong/Holm, edge-free ablation, faithfulness, biology, conformal, predictions) |
| `evidence/replication/` | four replicate runs of the identical configuration |
| `evidence/sweep_instability/` | both twelve-configuration sweeps |
| `evidence/superseded_runs/` | runs evaluated before the architecture was fixed |
| `evidence/identity_audit/` | audit of the previous (CD-HIT) partition |
| `evidence/matched_subset/` | output of `matched_subset_analysis.py` |
| `evidence/run_logs/` | full console logs |
| `r2_runs/` | the shell scripts that produced the R2 results |

---

## Reference values (R2, sequence-disjoint test set, n = 157)

```
AUROC 0.886 (95% CI 0.831–0.933)   AUPRC 0.909
Five independent runs: SD 0.0020
```

- DeLong + Holm across GI-ACPNet and eleven baselines: no significant difference after
  correction (smallest adjusted P = 0.134).
- Removing all graph edges lowers AUROC from 0.886 to 0.870 (DeLong P = 0.014).
- Adding a CNN branch does not improve discrimination (0.886 vs 0.882, P = 0.668).
- Attention-ranked residues change predictions 2.9× more than random residues and 6.6× more
  than lowest-ranked residues (P = 3.0×10⁻¹⁸).
- Previous CD-HIT partition, same software: AUROC 0.916. The 0.030 difference is the measured
  cost of enforcing the identity boundary.

Numbers well above these should prompt a leakage check before being treated as an
improvement.

## What changed in R2

- New partitioner (`04_split_graph_disjoint.py`) and identity audit (`a1_identity_audit.py`).
- Architecture fixed at 3 × 128 (see above).
- Edge-removal ablation added.
- Matched-subset confounding analysis added.
- Withdrawn: the claim that the CNN branch collapses attention selectivity, and tryptophan
  enrichment. Neither holds on the sequence-disjoint partition.

## Notes on implementation

- **DeLong variance guard.** `18_compare_stats.py` raises instead of returning `p = 1.0` when
  the DeLong variance is non-finite or non-positive, so a failed comparison is never reported
  as a tie.
- **Test set opens once.** `07_evaluate.py` writes a lock file the first time the test set is
  scored. Re-running needs an explicit override, and every test-set evaluation of the R2
  partition is disclosed in the manuscript's response letter.
- **Baselines are kept in full.** All eleven baselines remain in the comparison table.

## License

MIT. See `LICENSE`.

## Citation

Citation details will be added on publication.
