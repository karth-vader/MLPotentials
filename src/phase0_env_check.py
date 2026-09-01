"""Phase 0 sanity check: is the ML stack actually usable on this machine?

Run this after creating the conda env, on the laptop and again on the GPU box.
Just prints what's available - torch version, MPS (laptop), CUDA (GPU box),
and whether nequip imports. Nothing clever.

    python src/phase0_env_check.py
"""

from __future__ import annotations

import os

# macOS: pip torch wheel + conda numpy => OpenMP double-init abort. See docs/notes.md.
# This script is standalone (doesn't import mlpot) so it needs its own copy.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main() -> None:
    try:
        import torch
    except ImportError:
        print("torch not importable - env not set up. `mamba env create -f environment.yml`")
        return

    print(f"torch            {torch.__version__}")
    print(f"  MPS available   {torch.backends.mps.is_available()}")
    print(f"  CUDA available  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device     {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version    {torch.version.cuda}")

    # tiny tensor op on whatever device we've got, just to confirm it runs
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    x = torch.randn(1000, 1000, device=dev)
    _ = (x @ x).sum().item()
    print(f"  matmul on {dev}  ok")

    try:
        import nequip

        print(f"nequip           {getattr(nequip, '__version__', 'unknown')}")
    except ImportError:
        print("nequip           not installed yet")

    # TODO: once we're doing Phase 3, add a torch.compile smoke test here too


if __name__ == "__main__":
    main()
