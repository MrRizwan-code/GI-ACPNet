"""
========================================================================
GI-ACPNet — Step 00: environment setup and verification
========================================================================
Installs everything the pipeline needs, then VERIFIES each import one at
a time and reports pass/fail per package.

Why verify separately from installing: pip can report success while an
import still fails (wrong CUDA wheel, ABI mismatch, half-written package).
A green pip log is not evidence that the environment works. The import
table at the end is the evidence.

RUN THIS FIRST, and read the table before continuing.

    export GIACPNET_DIR=$HOME/giacpnet
    python 00_setup.py

This step takes 3-8 minutes on a fresh box. It is safe to re-run: pip
skips what is already present.

NOTE ON cd-hit: on a rented Ubuntu box apt-get needs root. If you are not
root and have no sudo, use conda instead:
    conda install -c bioconda cd-hit
Step 04 will not run without the cd-hit binary on PATH.
========================================================================
"""
import os
import subprocess
import shutil
import sys

from config import DIR, banner, path

banner("00", "environment setup and verification")
print(f"working directory: {DIR}\n")


def run(cmd, label):
    """Run a shell command, streaming nothing, reporting only pass/fail."""
    print(f"  ... {label}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()
        tail = tail[-3:] if tail else ["(no output)"]
        print(f"      [warn] exit {r.returncode}")
        for t in tail:
            print(f"      {t[:100]}")
    return r.returncode == 0


# ------------------------------------------------------------ torch first
# torch_geometric's companion wheels must match the installed torch build,
# so torch has to be importable before we can even name the wheel URL.
print("[1/5] base scientific stack")
run(f"{sys.executable} -m pip install -q --upgrade pip", "pip")
run(f"{sys.executable} -m pip install -q numpy pandas scipy matplotlib "
    f"scikit-learn statsmodels", "numpy/pandas/scipy/matplotlib/sklearn/statsmodels")
# NOTE: scikit-learn, never the 'sklearn' stub package. The stub is
# deprecated and errors out on modern setuptools.

print("\n[2/5] torch")
try:
    import torch
    print(f"      torch already present: {torch.__version__}")
except ImportError:
    run(f"{sys.executable} -m pip install -q torch", "torch")
    import torch

TORCH = torch.__version__.split("+")[0]
HAS_CUDA = torch.cuda.is_available()
CUDA = ("cu" + torch.version.cuda.replace(".", "")) if HAS_CUDA else "cpu"
print(f"      torch={TORCH}  build={CUDA}  cuda_available={HAS_CUDA}")
if not HAS_CUDA:
    print("      [warn] no GPU visible. The pipeline will run but slowly,")
    print("             and ESM-2 will fall back to the 8M/320-dim model.")

print("\n[3/5] torch_geometric + companions")
run(f"{sys.executable} -m pip install -q torch_geometric", "torch_geometric")
run(f"{sys.executable} -m pip install -q torch_scatter torch_sparse "
    f"-f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html",
    f"torch_scatter/torch_sparse (torch-{TORCH}+{CUDA})")

print("\n[4/5] domain + baseline packages")
run(f"{sys.executable} -m pip install -q fair-esm", "fair-esm (ESM-2)")
run(f"{sys.executable} -m pip install -q lightgbm catboost xgboost",
    "lightgbm/catboost/xgboost")
run(f"{sys.executable} -m pip install -q biopython requests tqdm",
    "biopython/requests/tqdm")

print("\n[5/5] cd-hit binary")
if shutil.which("cd-hit"):
    print("      cd-hit already on PATH")
else:
    if os.geteuid() == 0:
        run("apt-get -qq update && apt-get -qq install -y cd-hit", "apt-get cd-hit")
    else:
        ok = run("sudo -n apt-get -qq install -y cd-hit", "sudo apt-get cd-hit")
        if not ok:
            run("conda install -y -q -c bioconda cd-hit", "conda cd-hit")

# ------------------------------------------------------------- verify
print("\n" + "=" * 64)
print("VERIFICATION — each import tested individually")
print("=" * 64)

REQUIRED = [
    ("numpy", "arrays"),
    ("pandas", "dataframes"),
    ("scipy", "stats / Mann-Whitney"),
    ("matplotlib", "figures"),
    ("sklearn", "metrics, splits, baselines"),
    ("statsmodels", "FDR correction"),
    ("torch", "tensors / training"),
    ("torch_geometric", "RGCNConv, graph batching"),
    ("esm", "ESM-2 embeddings + contacts"),
    ("lightgbm", "baseline"),
    ("catboost", "baseline"),
    ("Bio", "biopython, FASTA I/O"),
    ("requests", "CancerPPD2 API"),
]

results = []
for mod, why in REQUIRED:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "")
        results.append((True, mod, ver, why))
    except Exception as e:
        results.append((False, mod, type(e).__name__, why))

width = max(len(m) for _, m, _, _ in results)
for ok, mod, ver, why in results:
    tag = " ok " if ok else "FAIL"
    print(f"  [{tag}] {mod:<{width}}  {ver:<12} {why}")

cdhit = shutil.which("cd-hit")
print(f"  [{' ok ' if cdhit else 'FAIL'}] {'cd-hit':<{width}}  "
      f"{'binary':<12} sequence clustering (step 04)")

# functional check: torch_geometric is the one that most often installs
# but does not actually work, because of the scatter/sparse wheels.
print("\nfunctional checks:")
try:
    import torch
    from torch_geometric.nn import RGCNConv
    x = torch.randn(5, 8)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    et = torch.tensor([0, 1, 2, 0])
    out = RGCNConv(8, 4, num_relations=3)(x, ei, et)
    print(f"  [ ok ] RGCNConv forward pass -> {tuple(out.shape)}")
except Exception as e:
    print(f"  [FAIL] RGCNConv: {type(e).__name__}: {e}")

if HAS_CUDA:
    try:
        import torch
        a = torch.randn(1000, 1000, device="cuda")
        _ = (a @ a).sum().item()
        free, total = torch.cuda.mem_get_info()
        print(f"  [ ok ] CUDA matmul on {torch.cuda.get_device_name(0)}")
        print(f"         VRAM {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")
    except Exception as e:
        print(f"  [FAIL] CUDA: {type(e).__name__}: {e}")

# write a marker so check_status.py can see this step completed
n_fail = sum(1 for ok, _, _, _ in results if not ok) + (0 if cdhit else 1)
with open(path("00_setup_done.txt"), "w") as fh:
    fh.write(f"torch={TORCH} cuda={CUDA} gpu={HAS_CUDA} failures={n_fail}\n")

print("\n" + "=" * 64)
if n_fail == 0:
    print("Step 00 complete — all imports verified. Continue to 01_fetch_data.py")
else:
    print(f"Step 00 finished with {n_fail} FAILURE(S).")
    print("Do NOT continue until they are resolved — later steps will")
    print("fail in more confusing ways. Re-run this script after fixing.")
print("=" * 64)
