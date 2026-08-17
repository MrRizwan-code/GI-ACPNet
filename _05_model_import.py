"""
========================================================================
GI-ACPNet — _05_model_import.py
========================================================================
A small import shim, and the reason it exists:

Python module names cannot begin with a digit, so `import 05_model` is a
syntax error. But the pipeline steps are numbered on purpose — you run
them in order and the filenames tell you the order. Renaming them to
`model.py`, `train.py` and so on would lose that.

So the numbered files stay numbered, and anything that needs to IMPORT
one goes through this shim, which loads it by file path instead.

Usage:
    from _05_model_import import GIACPNet, N_PHYS, phys_features

If you add a hybrid model (05b), it is exposed here too, so the ablation
script in step 23 can import both arms side by side.
========================================================================
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(filename, modname):
    """Load a module from a file path, caching it in sys.modules."""
    if modname in sys.modules:
        return sys.modules[modname]
    fp = os.path.join(_HERE, filename)
    if not os.path.exists(fp):
        raise ImportError(
            f"{filename} not found next to this shim ({_HERE}). "
            f"All pipeline scripts must live in the same directory.")
    spec = importlib.util.spec_from_file_location(modname, fp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


_m = _load("05_model.py", "giacpnet_model")

GIACPNet = _m.GIACPNet
AttentionPool = _m.AttentionPool
phys_features = _m.phys_features
N_PHYS = _m.N_PHYS
KD = _m.KD
CHARGE = _m.CHARGE


def load_hybrid():
    """
    Import the hybrid (graph + CNN) arm on demand.

    Kept lazy so the base pipeline runs without 05b_model_hybrid.py
    present — the hybrid is only needed for the CNN ablation.
    """
    h = _load("05b_model_hybrid.py", "giacpnet_model_hybrid")
    return h.GIACPNetHybrid
