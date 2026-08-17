"""
========================================================================
GI-ACPNet — check_status.py
========================================================================
Which steps have run, what files exist, and what to do next.

Safe to run at any time. Reads only; changes nothing. Written for the
situation where you reconnect to the box after a dropped SSH session or
come back the next day and cannot remember where you stopped.

    python check_status.py            summary
    python check_status.py --files    every expected file, with sizes
========================================================================
"""
import argparse
import os
from datetime import datetime

from config import DIR, path, PROJECT

ap = argparse.ArgumentParser()
ap.add_argument("--files", action="store_true", help="list every file")
args = ap.parse_args()

# (step, description, [required outputs], next command)
STEPS = [
    ("00", "environment setup",
     ["00_setup_done.txt"], "python 00_setup.py"),
    ("01", "dual-query fetch",
     ["cancerppd2_gi_positives.csv", "acpdl_negatives.fasta",
      "fetch_audit.csv"], "python 01_fetch_data.py"),
    ("02", "clean + merge",
     ["pepgnn_master.csv"], "python 02_clean_merge.py"),
    ("03", "ESM-2 contact graphs",
     ["graphs.pt"], "python 03_build_graphs.py   [tmux]"),
    ("04", "leakage-free splits",
     ["split_clustered.csv", "split_random.csv", "cluster_map.csv",
      "train.csv", "val.csv", "test.csv"], "python 04_split_no_leakage.py"),
    ("05", "model definition",
     ["plot_05_model_parameters.png"], "python 05_model.py"),
    ("06", "depth sweep + ensemble",
     ["sweep_results.csv", "ensemble_val_predictions.csv"],
     "python 06_train.py   [tmux]"),
    ("06r", "ensemble on RANDOM split",
     ["ensemble_val_predictions_random.csv"],
     "python 06_train.py --split random   [tmux]"),
    ("07", "locked test evaluation",
     ["test_metrics.csv", "test_predictions.csv"], "python 07_evaluate.py"),
    ("07r", "test evaluation, random split",
     ["test_metrics_random.csv"],
     "python 07_evaluate.py --split random"),
    ("17", "eleven baselines",
     ["baseline_metrics.csv", "baseline_predictions.csv"],
     "python 17_train_baselines.py"),
    ("18", "DeLong + Holm + split comparison",
     ["model_comparison_stats.csv"], "python 18_compare_stats.py"),
    ("08", "attention interpretation",
     ["residue_attention.csv", "aa_importance.csv", "aa_contrast.csv"],
     "python 08_interpret.py"),
    ("19", "attention faithfulness",
     ["faithfulness_summary.csv", "faithfulness_curves.csv"],
     "python 19_faithfulness.py"),
    ("20", "biology: Y/D + amphipathicity",
     ["biology_aa_tests.csv", "amphipathicity_results.csv"],
     "python 20_biology.py"),
    ("21", "conformal prediction",
     ["conformal_coverage.csv", "conformal_sets.csv"],
     "python 21_uncertainty.py"),
    ("22", "external validation",
     ["external_overlap.csv"], "python 22_external.py"),
    ("05b", "hybrid model definition",
     ["plot_05b_hybrid_parameters.png"], "python 05b_model_hybrid.py"),
    ("06b", "train hybrid arm",
     ["ensemble_val_predictions_hybrid.csv", "branch_weights.csv"],
     "python 06b_train_hybrid.py   [tmux]"),
    ("23", "CNN ablation",
     ["ablation_results.csv"], "python 23_ablation.py"),
]

print("=" * 70)
print(f"{PROJECT} — PIPELINE STATUS")
print(f"working directory: {DIR}")
print(f"checked at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

first_incomplete = None
n_done = 0
for step, desc, outs, cmd in STEPS:
    have = [o for o in outs if os.path.exists(path(o))]
    if len(have) == len(outs):
        mark, status = "[x]", "complete"
        n_done += 1
    elif have:
        mark, status = "[~]", f"partial ({len(have)}/{len(outs)})"
        if first_incomplete is None:
            first_incomplete = (step, cmd)
    else:
        mark, status = "[ ]", "not started"
        if first_incomplete is None:
            first_incomplete = (step, cmd)
    print(f"  {mark} {step:4s} {desc:36s} {status}")
    if args.files:
        for o in outs:
            fp = path(o)
            if os.path.exists(fp):
                sz = os.path.getsize(fp)
                unit = (f"{sz/1e6:.1f} MB" if sz > 1e6
                        else f"{sz/1e3:.1f} KB")
                mt = datetime.fromtimestamp(os.path.getmtime(fp))
                print(f"         {o:44s} {unit:>10s}  "
                      f"{mt.strftime('%m-%d %H:%M')}")
            else:
                print(f"         {o:44s} {'MISSING':>10s}")

print("-" * 70)
print(f"  {n_done}/{len(STEPS)} steps complete")

# ------------------------------------------------------------ warnings
notes = []

lock = path("TEST_SET_OPENED.lock")
if os.path.exists(lock):
    notes.append(f"TEST SET IS LOCKED — {open(lock).read().strip()}")

if not os.path.exists(path("test_metrics_random.csv")) and \
        os.path.exists(path("test_metrics.csv")):
    notes.append("Random-split run not done, so the clustered-vs-random "
                 "comparison cannot be produced yet:\n"
                 "        python 06_train.py --split random\n"
                 "        python 07_evaluate.py --split random")

if os.path.exists(path("graph_shards")):
    n = len([f for f in os.listdir(path("graph_shards"))
             if f.endswith(".pt")])
    if n and os.path.exists(path("graphs.pt")):
        notes.append(f"graph_shards/ still holds {n} resume shards. Safe to "
                     f"delete once graphs.pt is verified.")

for f, why in [("graphs.pt", "expensive to rebuild"),
               ("test_metrics.csv", "locked test results"),
               ("ablation_results.csv", "the CNN ablation result")]:
    if os.path.exists(path(f)):
        notes.append(f"DOWNLOAD {f} ({why}) — outputs do not survive "
                     f"instance destruction.")

if notes:
    print("\nNOTES")
    for n in notes:
        print(f"  - {n}")

print("\n" + "=" * 70)
if first_incomplete:
    print(f"NEXT: step {first_incomplete[0]}")
    print(f"      {first_incomplete[1]}")
else:
    print("All steps complete.")
    print("  Key result files:")
    print("    - ablation_results.csv       (CNN ablation)")
    print("    - faithfulness_summary.csv   (attention faithfulness)")
    print("    - biology_aa_tests.csv       (residue-level biology)")
    print("    - model_comparison_stats.csv (baseline comparison)")
    print("    - split_comparison_summary.csv (clustered vs random)")
print("=" * 70)
