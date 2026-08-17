#!/usr/bin/env bash
# =====================================================================
# GI-ACPNet — RUN_ALL.sh   (OPTIONAL — you may ignore this entirely)
# =====================================================================
# The pipeline is designed to be run STEP BY STEP so you can inspect the
# output of each stage before continuing. That is the recommended way,
# and several of these steps produce output you genuinely need to read:
# the retrieval audit in 01, the class-balance guard in 02, the leakage
# assertions in 04, the depth sweep in 06.
#
# This script exists for the case where you have already validated the
# pipeline once and want to reproduce it unattended. It stops at the
# first failure so a broken step never silently poisons the next one.
#
#   chmod +x RUN_ALL.sh
#   export GIACPNET_DIR=$HOME/giacpnet
#   tmux new -s giacpnet
#   ./RUN_ALL.sh 2>&1 | tee run_all.log
#
# The test set opens exactly once. If 07 has already run, it refuses and
# this script stops — that is correct behaviour, not a bug.
# =====================================================================
set -euo pipefail

if [ -z "${GIACPNET_DIR:-}" ]; then
  echo "GIACPNET_DIR is not set."
  echo "  export GIACPNET_DIR=\$HOME/giacpnet"
  exit 1
fi
mkdir -p "$GIACPNET_DIR"

echo "======================================================================"
echo "GI-ACPNet full pipeline"
echo "  working directory : $GIACPNET_DIR"
echo "  started           : $(date)"
echo "======================================================================"
echo
echo "This runs every step without pausing for inspection."
echo "Ctrl-C now if you would rather run them one at a time."
sleep 5

run () {
  echo
  echo "----------------------------------------------------------------------"
  echo ">>> $*"
  echo "----------------------------------------------------------------------"
  if ! "$@"; then
    echo
    echo "!!! FAILED: $*"
    echo "!!! Stopping. Earlier steps are intact — fix this one and resume"
    echo "!!! from here rather than restarting the pipeline."
    exit 1
  fi
}

# --- base pipeline -------------------------------------------------
run python 00_setup.py
run python 01_fetch_data.py
run python 02_clean_merge.py
run python 03_build_graphs.py
run python 04_split_no_leakage.py
run python 05_model.py
run python 06_train.py

# --- random split, for the clustered-vs-random comparison ---------
run python 06_train.py --split random

# --- locked evaluation ---------------------------------------------
run python 07_evaluate.py
run python 07_evaluate.py --split random

# --- comparison ----------------------------------------------------
run python 17_train_baselines.py
run python 18_compare_stats.py

# --- interpretation and the new modules ----------------------------
run python 08_interpret.py
run python 19_faithfulness.py
run python 20_biology.py
run python 21_uncertainty.py

# 22 needs benchmark FASTA files placed manually; skip if absent
if ls "$GIACPNET_DIR"/ACP*.fasta >/dev/null 2>&1; then
  run python 22_external.py
else
  echo
  echo ">>> SKIPPING 22_external.py — no ACP*.fasta in $GIACPNET_DIR"
  echo "    Place ACP606.fasta / ACP135.fasta / ACP99.fasta there and run"
  echo "    it separately."
fi

# --- the CNN ablation ------------------------------------------------------
run python 05b_model_hybrid.py
run python 06b_train_hybrid.py
run python 23_ablation.py

echo
echo "======================================================================"
echo "Pipeline finished at $(date)"
echo "======================================================================"
python check_status.py
echo
echo "DOWNLOAD YOUR RESULTS NOW. Outputs do not survive instance"
echo "destruction, and the box is pay-per-use."
echo "  tar czf giacpnet_results.tar.gz -C \"$GIACPNET_DIR\" \\"
echo "      --exclude=graph_shards --exclude='*.pt' ."
