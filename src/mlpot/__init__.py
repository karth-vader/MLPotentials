"""mlpot - helpers for the alkali-nitrate MLIP project.

Dataset generation, a classical surrogate potential, small MD driver, and
transport-property analysis. NequIP itself is driven through its own CLI /
configs; this package is the stuff around it.
"""

import os

# --- macOS OpenMP double-init workaround -------------------------------------
# On Apple Silicon the pip `torch` wheel bundles its own libomp, and conda-forge
# numpy/scipy bring llvm-openmp. Both get loaded -> `OMP: Error #15` and an abort
# on `import torch`. conda-forge has no torch >= 2 for osx-arm64, so the pip
# wheel is the only option and the two runtimes can't be deduped.
# KMP_DUPLICATE_LIB_OK=TRUE lets it run. Risk is "may silently produce wrong
# results" - low for our small CPU/MPS dev runs; the real training is on the
# Linux CUDA box where this doesn't happen. See docs/notes.md.
# TODO: drop this once dev has moved off the laptop.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__all__ = ["__version__"]
__version__ = "0.0.1"
