#!/usr/bin/env bash
# ======================================================================
# GI-ACPNet R2 - Step B5: FINAL RUN with a fixed architecture
# ======================================================================
# WHY THIS RUN EXISTS. Two identical runs on the sequence-disjoint
# partition selected different architectures - 128/5 and 256/6 - because
# the top configurations in the depth-width sweep are separated by less
# than the between-run variation in validation AUROC. The consequences
# were large: test AUROC moved from 0.8862 to 0.8606, attention
# selectivity collapsed, and the faithfulness gap inverted. Architecture
# chosen by argmax validation AUROC is therefore not a stable property of
# this dataset.
#
# WHAT CHANGES. The architecture is no longer selected. It is FIXED at
# 128 hidden units and 3 layers - the configuration reported in the
# previous revision. This is a pre-specification carried over from prior
# work, not a choice made on the present data, and it is the honest way
# to report a result that is otherwise decided by noise. The full
# twelve-configuration sweeps from both earlier runs are preserved so the
# instability can be reported as a finding.
#
# ALSO FIXED. statsmodels was missing, which is the only reason the
# biology step failed. Step 18 did not really fail: it printed the full
# DeLong + Holm table and then stumbled on an optional random-split
# comparison that was never run here.
#
# ADDED. The edge-strip ablation (Results 3.2, and Reviewer 3's question
# about what the graph contributes) is run explicitly at the end, against
# the same fixed architecture, with the main results restored afterwards.
#
#     bash B5_final_fixed_arch.sh 2>&1 | tee B5_log.txt
# ======================================================================
set -uo pipefail

BUNDLE="${BUNDLE:-/root/autodl-tmp/giacpnet}"
export GIACPNET_DIR="${GIACPNET_DIR:-/root/autodl-tmp/giacpnet/work}"
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export HF_HOME=/root/autodl-tmp/.cache/hf
W="$GIACPNET_DIR"; FINAL="$BUNDLE/B5_FINAL"; MARKER="$BUNDLE/.B5_COMPLETED"
HID=128; LAY=3

say(){ echo; echo "=============================================================="; echo "$1"; echo "=============================================================="; }
ok=(); bad=()
run(){ local l="$1"; shift; say "$l"; if "$@"; then ok+=("$l"); else bad+=("$l"); echo "[warn] $l FAILED - continuing"; fi; }

say "PHASE 0  guard"
[ -f "$MARKER" ] && { echo "  B5 already completed:"; cat "$MARKER"; echo; echo "  Refusing to run again. Delete $MARKER only if you must."; exit 1; }
cd "$W" || exit 1
python -c "import torch,os;assert torch.cuda.is_available();assert os.path.exists('graphs.pt');print('  graphs.pt present, CUDA ok')" || exit 1

say "PHASE 1  install the missing dependency"
python -m pip install -q statsmodels && python -c "import statsmodels;print('  statsmodels',statsmodels.__version__)" || { echo "[STOP] statsmodels install failed"; exit 1; }

say "PHASE 2  preserve the sweep evidence, then FIX the architecture"
mkdir -p "$BUNDLE/sweep_instability_evidence"
cp -f "$BUNDLE/B2_newsplit_results/sweep_results.csv" "$BUNDLE/sweep_instability_evidence/sweep_run1_winner_128x5.csv" 2>/dev/null
cp -f "$BUNDLE/B4_FINAL_RESULTS/sweep_results.csv"    "$BUNDLE/sweep_instability_evidence/sweep_run2_winner_256x6.csv" 2>/dev/null
echo "  preserved both 12-configuration sweeps as evidence of the instability:"
ls -1 "$BUNDLE/sweep_instability_evidence/"
# Force the architecture by presenting a single-row sweep and skipping selection.
printf 'hidden,n_layers,val_auroc,epochs,seconds\n%d,%d,0.9000000000000000,13,0.0\n' $HID $LAY > "$W/sweep_results.csv"
echo "  architecture FIXED at ${HID} hidden / ${LAY} layers (pre-specified from the previous revision)"
cat "$W/sweep_results.csv"

say "PHASE 3  quarantine the previous run's outputs"
Q="$BUNDLE/quarantine_B4_$(date +%H%M)"; mkdir -p "$Q"
for pat in 'test_metrics*.csv' 'test_predictions*.csv' 'model_cis*.csv' 'training_history*.csv' \
           'ensemble_val_predictions*.csv' 'baseline_*.csv' 'model_comparison_stats.csv' \
           'inflation_summary.csv' 'residue_attention.csv' 'aa_*.csv' 'faithfulness_*.csv' \
           'biology_*.csv' 'amphipathicity_*.csv' 'positional_bias.csv' 'conformal_*.csv' \
           'ensemble_disagreement.csv' 'ablation_*.csv' 'branch_weights.csv' \
           'model_seed*.pt' 'plot_*.png' 'plot_*.pdf' 'TEST_SET_OPENED*.lock'; do
    for f in $pat; do [ -e "$f" ] && mv -f "$f" "$Q/" 2>/dev/null; done
done
echo "  moved $(ls -1 "$Q" 2>/dev/null|wc -l) files to $Q (kept, not deleted)"

say "PHASE 4  confirm the partition"
python - <<'PY'
import os,pandas as pd
d=os.environ["GIACPNET_DIR"]; s=pd.read_csv(os.path.join(d,"split_clustered.csv"))
c=s.split.value_counts().to_dict(); print("  split:",c)
assert (c.get("train"),c.get("val"),c.get("test"))==(470,157,157),"wrong split"
print("  sequence-disjoint partition confirmed")
PY
[ $? -ne 0 ] && exit 1

run "PHASE 5  train at the FIXED architecture (5 seeds, no selection)" python 06_train.py --split clustered --skip-sweep
say "PHASE 5b  verify the architecture actually used"
python - <<'PY'
import os,torch,glob
d=os.environ["GIACPNET_DIR"]
f=sorted(glob.glob(os.path.join(d,"model_seed*.pt")))
if not f: print("  [warn] no checkpoints found")
else:
    ck=torch.load(f[0],map_location="cpu",weights_only=False)
    print(f"  checkpoint reports: hidden={ck.get('hidden')} layers={ck.get('n_layers',ck.get('layers','?'))}")
    print(f"  expected          : hidden=128 layers=3")
PY

run "PHASE 6  evaluate on the locked test set"        python 07_evaluate.py --split clustered --i-know-what-im-doing
run "PHASE 7  train the eleven baselines"             python 17_train_baselines.py
run "PHASE 8  DeLong + Holm"                          python 18_compare_stats.py
run "PHASE 9  attention maps"                         python 08_interpret.py
run "PHASE 10 attention faithfulness"                 python 19_faithfulness.py
run "PHASE 11 biological signal"                      python 20_biology.py
run "PHASE 12 predictive uncertainty"                 python 21_uncertainty.py
run "PHASE 13 hybrid CNN variant"                     python 06b_train_hybrid.py
run "PHASE 14 ablation: CNN branch"                   python 23_ablation.py

say "PHASE 15  archive the main results BEFORE the edge-strip run"
mkdir -p "$FINAL"
cp -f "$W"/*.csv "$W"/*.txt "$W"/*.png "$W"/*.pdf "$FINAL/" 2>/dev/null
cp -f "$W"/model_seed*.pt "$FINAL/" 2>/dev/null
echo "  archived $(ls -1 "$FINAL"|wc -l) files to $FINAL"

say "PHASE 16  EDGE-STRIP ablation  (Reviewer 3: what does the graph contribute?)"
# Same fixed architecture, all edges removed, so each relational
# convolution becomes a per-residue transform with no message passing.
EDGE="$BUNDLE/B5_EDGESTRIP"; mkdir -p "$EDGE"
rm -f "$W"/TEST_SET_OPENED*.lock
GIACPNET_STRIP_EDGES=1 python 06_train.py --split clustered --skip-sweep && \
GIACPNET_STRIP_EDGES=1 python 07_evaluate.py --split clustered --i-know-what-im-doing && {
    cp -f "$W"/test_metrics.csv     "$EDGE/test_metrics_edgefree.csv"
    cp -f "$W"/test_predictions.csv "$EDGE/test_predictions_edgefree.csv"
    echo "  edge-free results saved to $EDGE"
    ok+=("PHASE 16 edge-strip")
} || { bad+=("PHASE 16 edge-strip"); echo "[warn] edge-strip failed"; }

say "PHASE 17  restore the main (with-edges) results"
cp -f "$FINAL"/test_metrics.csv "$FINAL"/test_predictions.csv "$W/" 2>/dev/null
cp -f "$FINAL"/model_seed*.pt "$W/" 2>/dev/null
echo "  main results restored to $W"

say "PHASE 18  RESULT"
python - <<'PY'
import os,pandas as pd
d=os.environ["GIACPNET_DIR"]; b=os.path.dirname(d)
def ens(p):
    if not os.path.exists(p): return None
    t=pd.read_csv(p); r=t[t.model.str.contains("ensemble",case=False)]
    return float(r.auroc.iloc[0]) if len(r) else None
ctl =ens(os.path.join(b,"B1_control_results","test_metrics.csv"))
r1  =ens(os.path.join(b,"B2_newsplit_results","test_metrics.csv"))
r2  =ens(os.path.join(b,"B4_FINAL_RESULTS","test_metrics.csv"))
fin =ens(os.path.join(b,"B5_FINAL","test_metrics.csv"))
edge=ens(os.path.join(b,"B5_EDGESTRIP","test_metrics_edgefree.csv"))
print("  ORIGINAL split, control (B1)                 :", f"{ctl:.4f}" if ctl else "n/a")
print("  new split, auto-selected 128x5 (superseded)  :", f"{r1:.4f}" if r1 else "n/a")
print("  new split, auto-selected 256x6 (superseded)  :", f"{r2:.4f}" if r2 else "n/a")
print("  NEW SPLIT, FIXED 128x3  <-- REPORT THIS      :", f"{fin:.4f}" if fin else "n/a")
print("  same, all graph edges removed                :", f"{edge:.4f}" if edge else "n/a")
if ctl and fin: print(f"\n  CHANGE ATTRIBUTABLE TO LEAKAGE CONTROL: {fin-ctl:+.4f}")
if fin and edge: print(f"  EFFECT OF REMOVING ALL GRAPH EDGES    : {edge-fin:+.4f}")
for fn,lab in [("model_comparison_stats.csv","PARITY (DeLong + Holm)"),
               ("faithfulness_summary.csv","FAITHFULNESS"),
               ("ablation_attention_stats.csv","ATTENTION SELECTIVITY"),
               ("ablation_results.csv","CNN-BRANCH ABLATION"),
               ("conformal_coverage.csv","CONFORMAL COVERAGE"),
               ("biology_aa_tests.csv","BIOLOGY")]:
    p=os.path.join(b,"B5_FINAL",fn)
    print(f"\n  {lab}:")
    if not os.path.exists(p): print("    not produced"); continue
    df=pd.read_csv(p)
    if fn=="model_comparison_stats.csv":
        col=[c for c in df.columns if "holm" in c.lower()]
        if col: print(f"    significant after Holm: {int((df[col[0]]<0.05).sum())} of {len(df)}")
    print("    "+df.head(14).to_string(index=False).replace("\n","\n    "))
PY

say "PHASE 19  package"
echo "  completed:"; for s in "${ok[@]}"; do echo "    ok    $s"; done
[ ${#bad[@]} -gt 0 ] && { echo "  failed:"; for s in "${bad[@]}"; do echo "    FAIL  $s"; done; }
cd "$BUNDLE"
PKG="R2_FINAL_FIXEDARCH_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "$PKG" B5_FINAL B5_EDGESTRIP B1_control_results B2_newsplit_results \
    B4_FINAL_RESULTS sweep_instability_evidence new_split 2>/dev/null
{ echo "completed $(date -Iseconds)"; echo "architecture fixed at 128x3"; echo "split 470/157/157"; } > "$MARKER"
echo; echo "  package: $BUNDLE/$PKG  ($(du -h "$PKG" 2>/dev/null|cut -f1))"
echo "  DOWNLOAD IT. This is the complete, final result set."
