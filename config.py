"""
========================================================================
GI-ACPNet — config.py
========================================================================
Central configuration. Every other script imports from here.

Nothing in this file runs a computation. It defines:
  - where files live (GIACPNET_DIR, never a hardcoded /content)
  - the model name used in every plot title and results table
  - fixed parameters that were decided and are not to be re-litigated
  - the figure style (300 DPI, Okabe-Ito, serif, embedded fonts)

Import it like this from any script in the same directory:

    from config import DIR, OURS, SEEDS, fig_style

WHY GIACPNET_DIR: the old pipeline called os.chdir("/content"), which only
works on Colab. On a rented box your files live somewhere else. Set the
variable once in your shell and every script follows:

    export GIACPNET_DIR=$HOME/giacpnet
========================================================================
"""
import os
import sys

# ----------------------------------------------------------------- paths
DIR = os.environ.get("GIACPNET_DIR")
if not DIR:
    DIR = os.path.join(os.path.expanduser("~"), "giacpnet")
    print(f"[config] GIACPNET_DIR not set — defaulting to {DIR}")
    print("[config] To set it:  export GIACPNET_DIR=$HOME/giacpnet")
DIR = os.path.abspath(os.path.expanduser(DIR))
os.makedirs(DIR, exist_ok=True)


def path(*parts):
    """Absolute path inside the working directory."""
    return os.path.join(DIR, *parts)


def require(*filenames):
    """
    Fail loudly and early if an input file is missing.

    Every script calls this at the top for the files it reads. This is the
    difference between 'step 7 crashed with a confusing traceback 40 lines
    in' and 'step 7 told you immediately that step 4 never ran'.
    """
    missing = [f for f in filenames if not os.path.exists(path(f))]
    if missing:
        print("\n[STOP] Required input file(s) not found in")
        print(f"       {DIR}")
        for f in missing:
            print(f"         missing: {f}")
        print("\n  Run the earlier step that produces them, or check that")
        print("  GIACPNET_DIR points where you think it does.")
        sys.exit(1)


# ----------------------------------------------------------------- naming
# The model is named GI-ACPNet everywhere:
# script names, filenames, plot titles, and this constant, which is what
# the stats script uses to identify our model in the comparison table.
OURS = "GI-ACPNet"
PROJECT = "GI-ACPNet"

# ----------------------------------------------------------- fixed params
# Decided. Do not re-open. See handoff_v2.md "FIXED PARAMETERS".
SEEDS = [13, 42, 77, 101, 202]          # five, not three
DEPTH_SWEEP = [1, 2, 3, 4, 5, 6]        # measured, not assumed
HIDDEN_SWEEP = [128, 256]               # 6 depths x 2 widths = 12 configs
N_RELATIONS = 3                         # 0 backbone, 1 local, 2 contact
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 60
PATIENCE = 10                           # overfits hard after ~5 epochs
BATCH_GRAPH = 8                         # graph building, fits 24 GB
BATCH_TRAIN = 32                        # training, fits 24 GB
N_BOOTSTRAP = 2000                      # 95% CIs
SPLIT_FRACS = (0.60, 0.20, 0.20)        # train / val / test
CDHIT_IDENTITY = 0.80                   # clustering threshold
POS_FRAC_WARN = 0.70                    # class-balance guard trips above this

# ESM-2 is runtime-detected: the big model on GPU, the small one on CPU,
# so the pipeline still runs end-to-end on a laptop for debugging.
ESM_GPU = ("esm2_t33_650M_UR50D", 1280, 33)
ESM_CPU = ("esm2_t6_8M_UR50D", 320, 6)

# Long-range contact edges. Two residues get a type-2 edge when their
# predicted contact probability clears this and they are far apart in
# sequence (otherwise it is just a local-window edge again).
CONTACT_THRESHOLD = 0.5
LOCAL_WINDOW = 3
MIN_SEQSEP = 4

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# ----------------------------------------------------------------- figures
# Okabe-Ito: colourblind-safe, and the palette reviewers recognise.
OKABE_ITO = {
    "black":   "#000000",
    "orange":  "#E69F00",
    "skyblue": "#56B4E9",
    "green":   "#009E73",
    "yellow":  "#F0E442",
    "blue":    "#0072B2",
    "vermil":  "#D55E00",
    "purple":  "#CC79A7",
    "grey":    "#999999",
}
C_POS = OKABE_ITO["blue"]
C_NEG = OKABE_ITO["vermil"]
C_OURS = OKABE_ITO["blue"]
C_OTHER = OKABE_ITO["grey"]
C_HYBRID = OKABE_ITO["orange"]

# Nature-family column widths, in inches.
W_SINGLE = 89 / 25.4
W_DOUBLE = 183 / 25.4


def fig_style():
    """
    Apply the publication figure style. Call once at the top of any
    script that plots.

    pdf.fonttype=42 embeds TrueType fonts rather than Type 3, which is
    what journal production systems require.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def savefig(fig, stem, caption_n=None):
    """
    Save a figure as both PNG and PDF at 300 DPI.

    stem: filename without extension, e.g. "plot_18_forest"
    caption_n: sample size, printed as a reminder to state it in the caption.
    """
    import matplotlib.pyplot as plt
    for ext in ("png", "pdf"):
        fig.savefig(path(f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    msg = f"  saved {stem}.png + {stem}.pdf"
    if caption_n is not None:
        msg += f"   [caption must state n = {caption_n}]"
    print(msg)


def bold_label(artist):
    """
    Set bold weight on a text artist.

    Never use mathtext for the model name. $\\bf{GI-ACPNet}$ renders the
    hyphen as a minus sign and silently drops the bold. Use real font
    weights instead.
    """
    artist.set_fontweight("bold")


def banner(step, title):
    """Consistent step header so scrollback is readable."""
    line = "=" * 64
    print(line)
    print(f"{PROJECT} — Step {step}: {title}")
    print(line)


def device():
    """Return the torch device, importing torch lazily."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def esm_choice():
    """
    Pick the ESM-2 model by what hardware is actually present.
    Returns (model_name, embedding_dim, n_layers).
    """
    import torch
    return ESM_GPU if torch.cuda.is_available() else ESM_CPU


if __name__ == "__main__":
    banner("config", "configuration check")
    print(f"  working directory : {DIR}")
    print(f"  model name        : {OURS}")
    print(f"  seeds             : {SEEDS}")
    print(f"  depth sweep       : {DEPTH_SWEEP} x hidden {HIDDEN_SWEEP}")
    print(f"  batch (graph/train): {BATCH_GRAPH} / {BATCH_TRAIN}")
    print(f"  bootstrap resamples: {N_BOOTSTRAP}")
    try:
        import torch
        name, dim, nl = esm_choice()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  device            : {dev}")
        print(f"  ESM-2 selected    : {name} ({dim}-dim, {nl} layers)")
    except ImportError:
        print("  device            : torch not installed yet (run 00_setup.py)")
    print("\nconfig OK.")
