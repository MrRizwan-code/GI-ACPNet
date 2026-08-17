"""
========================================================================
GI-ACPNet — Step 01: fetch data (DUAL-QUERY)
========================================================================
POSITIVES: CancerPPD2 anticancer peptides, GI cancers only.
NEGATIVES: curated non-ACP peptides from the ACP-DL benchmark
           (acp740 + acp240), fixed at ~352 sequences.

WHY DUAL-QUERY — this is the point of this rebuild
--------------------------------------------------
An earlier version of this dataset was built by querying CancerPPD2 with
TISSUE terms only. But CancerPPD2 indexes ~1600 unique peptides across
392 cell lines and 28 tissues, and a peptide tested on a GI-derived cell
line is not necessarily tagged with a GI tissue term. Those peptides were
invisible to the tissue-only fetch.

So this script queries BOTH axes and merges:
  Axis 1: dataType=cancer_type  — nine GI tissue/cancer terms
  Axis 2: dataType=cell_line    — ~30 known GI-derived cell lines

Then it reports tissue-only, cell-line-only, union, and overlap counts,
so the gain is auditable rather than silent. If the union substantially
exceeds the tissue-only retrieval, that improved retrieval strategy goes
in the Methods as a legitimate methodological point.

ENDPOINT — verified 2026-07-24 against the official user guide:
  https://webs.iiitd.edu.in/raghava/cancerppd2/api/api.php
      ?dataType=cancer_type&dataValue=Colon%20Cancer
  dataType accepts: cancer_type, cell_line, sequence
  GET only; JSON; the payload is response.json()['data']
An earlier draft guessed 'api/search?query=' and would have silently
returned nothing.

CLASS-BALANCE GUARD — mandatory
-------------------------------
Negatives are FIXED at ~352. Adding positives without adding negatives
pushes the positive fraction up and inflates every threshold-dependent
metric (accuracy, precision, recall, F1, MCC) for free. This script
prints the resulting positive fraction and WARNS above 0.70. If it trips,
either source more curated non-ACPs or subsample positives — and say
which you did in the paper. Do not let the balance drift silently.

NOT doing now: DBAASP, APD3, CancerPPD v1. Cross-database label
harmonisation ("verified ACP" vs "IC50 < X uM") is a separate
methodological problem handled elsewhere.

Outputs:
  cancerppd2_gi_positives.csv   full records, both axes, with query_axis
  acpdl_negatives.fasta         curated non-ACP sequences
  fetch_audit.csv               the count table for the Methods section
  plot_01_fetch_summary.png/pdf
========================================================================
"""
import json
import ssl
import time
import urllib.parse
import urllib.request

import pandas as pd

from config import (DIR, banner, path, savefig, fig_style, POS_FRAC_WARN,
                    OKABE_ITO)

banner("01", "fetch data (dual-query: tissue + cell line)")
fig_style()

ssl._create_default_https_context = ssl._create_unverified_context
HEADERS = {"User-Agent": "Mozilla/5.0 (academic research; GI-ACPNet)"}
API = "https://webs.iiitd.edu.in/raghava/cancerppd2/api/api.php"

# ------------------------------------------------------------ query terms
# Axis 1 — tissue / cancer-type terms.
GI_CANCER_TYPES = [
    "Colon Cancer", "Colorectal Cancer",
    "Liver Cancer", "Hepatic Cancer", "Hepatocellular Carcinoma",
    "Stomach Cancer", "Gastric Cancer",
    "Pancreas Cancer", "Pancreatic Cancer",
]

# Axis 2 — GI-derived cell lines, grouped by organ so the audit table can
# report which organ each new peptide came from.
GI_CELL_LINES = {
    "colon": ["HT-29", "HCT-116", "HCT-15", "Caco-2", "SW480", "SW620",
              "DLD-1", "LoVo", "HCT-8", "COLO 205", "RKO"],
    "liver": ["HepG2", "Huh-7", "SMMC-7721", "Hep3B", "BEL-7402",
              "PLC/PRF/5"],
    "stomach": ["AGS", "MKN-45", "MKN-28", "SGC-7901", "BGC-823",
                "KATO III", "NCI-N87"],
    "pancreas": ["PANC-1", "BxPC-3", "MIA PaCa-2", "Capan-1", "Capan-2",
                 "AsPC-1", "SW1990"],
}

ORGAN_OF_TISSUE = {
    "Colon Cancer": "colon", "Colorectal Cancer": "colon",
    "Liver Cancer": "liver", "Hepatic Cancer": "liver",
    "Hepatocellular Carcinoma": "liver",
    "Stomach Cancer": "stomach", "Gastric Cancer": "stomach",
    "Pancreas Cancer": "pancreas", "Pancreatic Cancer": "pancreas",
}


def api_get(dtype, dval, retries=3):
    """
    One GET against the CancerPPD2 API.

    Returns a list of record dicts, or [] if the term is absent or the
    request fails. A miss is normal — not every spelling of every cancer
    type exists in the database, and querying a term that returns nothing
    is cheaper than guessing which spellings are valid.
    """
    url = (f"{API}?dataType={urllib.parse.quote(dtype)}"
           f"&dataValue={urllib.parse.quote(dval)}")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            raw = urllib.request.urlopen(req, timeout=90).read()
            data = json.loads(raw)
            rows = data.get("data", []) if isinstance(data, dict) else data
            return rows if isinstance(rows, list) else []
        except Exception as e:
            if attempt == retries - 1:
                print(f"      [miss] {dval}: {type(e).__name__}")
                return []
            time.sleep(2 * (attempt + 1))
    return []


# ------------------------------------------------------- axis 1: tissue
print("AXIS 1 — dataType=cancer_type")
print("-" * 64)
tissue_rows = []
for ct in GI_CANCER_TYPES:
    rows = api_get("cancer_type", ct)
    for r in rows:
        r["query_axis"] = "tissue"
        r["query_term"] = ct
        r["organ"] = ORGAN_OF_TISSUE.get(ct, "unknown")
    print(f"  {ct:28s} {len(rows):5d} records")
    tissue_rows.extend(rows)
    time.sleep(0.4)
print(f"  {'TOTAL':28s} {len(tissue_rows):5d} records")

# ---------------------------------------------------- axis 2: cell lines
print("\nAXIS 2 — dataType=cell_line")
print("-" * 64)
cell_rows = []
for organ, lines in GI_CELL_LINES.items():
    organ_total = 0
    for cl in lines:
        rows = api_get("cell_line", cl)
        for r in rows:
            r["query_axis"] = "cell_line"
            r["query_term"] = cl
            r["organ"] = organ
        if rows:
            print(f"  {organ:9s} {cl:14s} {len(rows):5d} records")
        organ_total += len(rows)
        cell_rows.extend(rows)
        time.sleep(0.4)
    print(f"  {organ:9s} {'SUBTOTAL':14s} {organ_total:5d} records")
print(f"  {'':9s} {'TOTAL':14s} {len(cell_rows):5d} records")

if not tissue_rows and not cell_rows:
    print("\n[STOP] Both axes returned nothing. Either the network is")
    print("       blocked or the API changed. Fallback: the CancerPPD2")
    print("       site has a bulk downloads tab —")
    print("       https://webs.iiitd.edu.in/raghava/cancerppd2/")
    print("       Download the full table, save as")
    print(f"       {path('cancerppd2_bulk.csv')}, and re-run.")
    raise SystemExit(1)

# ------------------------------------------------------------- merge
all_rows = tissue_rows + cell_rows
df = pd.DataFrame(all_rows)

SEQ = "seq"
if SEQ not in df.columns:
    raise SystemExit(f"[STOP] no '{SEQ}' column. Got: {df.columns.tolist()}")

df[SEQ] = df[SEQ].astype(str).str.strip().str.upper()
df = df[df[SEQ].str.len() > 0]

# The database stores chemically/terminally modified variants of the same
# sequence as separate entries. Unique SEQUENCES are what the model sees,
# so that is the unit we count and de-duplicate on.
tissue_seqs = set(df.loc[df.query_axis == "tissue", SEQ])
cell_seqs = set(df.loc[df.query_axis == "cell_line", SEQ])

union = tissue_seqs | cell_seqs
overlap = tissue_seqs & cell_seqs
tissue_only = tissue_seqs - cell_seqs
cell_only = cell_seqs - tissue_seqs

# Collapse to one row per unique sequence, recording which axes found it.
df["found_by_tissue"] = df[SEQ].isin(tissue_seqs)
df["found_by_cell_line"] = df[SEQ].isin(cell_seqs)
df = df.drop_duplicates(subset=[SEQ, "query_axis", "query_term"])
df.to_csv(path("cancerppd2_gi_positives.csv"), index=False)

print("\n" + "=" * 64)
print("RETRIEVAL AUDIT — report these numbers in the Methods")
print("=" * 64)
print(f"  unique sequences, tissue query only  : {len(tissue_only):5d}")
print(f"  unique sequences, cell-line only     : {len(cell_only):5d}")
print(f"  found by both (overlap)              : {len(overlap):5d}")
print(f"  UNION (positives available)          : {len(union):5d}")
print(f"  tissue-axis total                    : {len(tissue_seqs):5d}")
print(f"  cell-line-axis total                 : {len(cell_seqs):5d}")
print(f"  gain from adding the cell-line axis  : +{len(cell_only)} sequences")

audit = pd.DataFrame([
    {"category": "tissue_query_only", "n_unique_sequences": len(tissue_only)},
    {"category": "cell_line_query_only", "n_unique_sequences": len(cell_only)},
    {"category": "overlap_both_axes", "n_unique_sequences": len(overlap)},
    {"category": "union_all_positives", "n_unique_sequences": len(union)},
])
audit.to_csv(path("fetch_audit.csv"), index=False)

if "organ" in df.columns:
    print("\n  unique sequences per organ:")
    per_organ = df.groupby("organ")[SEQ].nunique().sort_values(ascending=False)
    for organ, n in per_organ.items():
        print(f"    {organ:12s} {n:5d}")

# ---------------------------------------------------------- negatives
print("\n" + "=" * 64)
print("NEGATIVES — curated non-ACP peptides (ACP-DL benchmark)")
print("=" * 64)
print("Deliberate choice: real curated non-ACPs, not random UniProt")
print("fragments. Random fragments differ from peptides in ways unrelated")
print("to anticancer activity, so a model can learn the artifact instead")
print("of the biology.\n")

ACPDL = {
    "acp740.txt": "https://github.com/haichengyi/ACP-DL/raw/refs/heads/master/acp740.txt",
    "acp240.txt": "https://github.com/haichengyi/ACP-DL/raw/refs/heads/master/acp240.txt",
}
neg_seqs = []
for fn, url in ACPDL.items():
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        raw = urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "replace")
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        n = 0
        for i in range(0, len(lines) - 1, 2):
            h, seq = lines[i], lines[i + 1]
            # header format: >name|label   label 0 == non-ACP
            if h.startswith(">") and h.rsplit("|", 1)[-1].strip() == "0":
                neg_seqs.append(seq.strip().upper())
                n += 1
        print(f"  {fn}: {n} non-ACP negatives")
    except Exception as e:
        print(f"  [FAIL] {fn}: {type(e).__name__}: {e}")

neg_seqs = sorted(set(neg_seqs))
with open(path("acpdl_negatives.fasta"), "w") as fh:
    for i, s in enumerate(neg_seqs):
        fh.write(f">neg_{i}\n{s}\n")
print(f"\n  saved acpdl_negatives.fasta ({len(neg_seqs)} unique negatives)")

# ------------------------------------------------- class-balance guard
n_pos, n_neg = len(union), len(neg_seqs)
pos_frac = n_pos / (n_pos + n_neg) if (n_pos + n_neg) else 0.0

print("\n" + "=" * 64)
print("CLASS-BALANCE GUARD")
print("=" * 64)
print(f"  positives (union, both axes) : {n_pos}")
print(f"  negatives (fixed, ACP-DL)    : {n_neg}")
print(f"  positive fraction            : {pos_frac:.3f}")
print(f"  warning threshold            : {POS_FRAC_WARN:.2f}")

if pos_frac > POS_FRAC_WARN:
    print(f"\n  *** WARNING — positive fraction {pos_frac:.3f} exceeds "
          f"{POS_FRAC_WARN:.2f} ***")
    print("  The negative set is FIXED at ~352, so adding positives shifts")
    print("  the balance and inflates every threshold-dependent metric")
    print("  (accuracy, precision, recall, F1, MCC) for free. A reviewer")
    print("  will notice.")
    print("\n  Choose ONE before continuing, and state it in the paper:")
    print("    (a) source additional curated non-ACPs, or")
    print("    (b) subsample positives to restore the balance")
    print("        (02_clean_merge.py has a --subsample-positives flag)")
    print("\n  Do not let the balance drift silently.")
else:
    print(f"\n  OK — balance is within tolerance.")

# ------------------------------------------------------------- plot
import matplotlib.pyplot as plt
from config import W_DOUBLE

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.6))

cats = ["tissue\nonly", "cell-line\nonly", "both\naxes"]
vals = [len(tissue_only), len(cell_only), len(overlap)]
cols = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]]
bars = ax1.bar(cats, vals, color=cols)
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), str(v),
             ha="center", va="bottom", fontsize=7)
ax1.set_ylabel("unique sequences")
ax1.set_title("Retrieval by query axis")
ax1.text(-0.18, 1.05, "a", transform=ax1.transAxes,
         fontsize=10, fontweight="bold", va="top")

bars2 = ax2.bar(["positives\n(CancerPPD2)", "negatives\n(ACP-DL)"],
                [n_pos, n_neg], color=[OKABE_ITO["blue"], OKABE_ITO["vermil"]])
for b, v in zip(bars2, [n_pos, n_neg]):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height(), str(v),
             ha="center", va="bottom", fontsize=7)
ax2.axhline(n_pos + n_neg, ls=":", lw=0.6, color="grey")
ax2.set_ylabel("unique sequences")
ax2.set_title(f"Class balance (pos. fraction {pos_frac:.3f})")
ax2.text(-0.18, 1.05, "b", transform=ax2.transAxes,
         fontsize=10, fontweight="bold", va="top")

fig.tight_layout()
savefig(fig, "plot_01_fetch_summary", caption_n=n_pos + n_neg)

print("\n" + "=" * 64)
print("Step 01 complete.")
print("  Check the retrieval audit above before continuing.")
print("  Next: python 02_clean_merge.py")
print("=" * 64)
