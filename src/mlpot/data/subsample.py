"""Take an evenly-spaced slice of a dataset - for fast toy training.

NequIP's ASEDataModule `split_dataset` splits the *whole* file (train+val+test
must cover it), so to train on a small slice you subsample the file first.

Also, EMALightningModule only accepts ONE training dataset, so multi-salt
training needs the salts concatenated into a single file - `--combine NAME`
writes that too.

    python -m mlpot.data.subsample data/raw/*.extxyz --n 120 --out data/processed \
        --combine toy_all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.io import read, write


def _pick(src: Path, n: int) -> list:
    frames = read(src, index=":")
    if n >= len(frames):
        idx = np.arange(len(frames))
    else:
        idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    return [frames[i] for i in idx], len(frames)


def subsample(src: Path, n: int, out_dir: Path) -> tuple[Path, list]:
    picked, total = _pick(src, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"toy_{src.stem}.extxyz"
    write(dst, picked, format="extxyz")
    print(f"{src.name}: {total} -> {len(picked)} frames -> {dst}")
    return dst, picked


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, nargs="+")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--combine", default=None,
                   help="also write all picked frames concatenated to <out>/<combine>.extxyz")
    args = p.parse_args()
    combined: list = []
    for s in args.src:
        _, picked = subsample(s, args.n, args.out)
        combined.extend(picked)
    if args.combine:
        dst = args.out / f"{args.combine}.extxyz"
        write(dst, combined, format="extxyz")
        print(f"combined: {len(combined)} frames -> {dst}")


if __name__ == "__main__":
    main()
