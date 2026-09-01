"""Plot a NequIP/Lightning CSVLogger metrics.csv (loss + val MAE vs epoch).

    python -m mlpot.analysis.plot_training runs/<run>/metrics/version_0/metrics.csv \
        --out docs/figures/toy_training.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot(csv: Path, out: Path) -> None:
    df = pd.read_csv(csv)

    def series(col):
        if col not in df:
            return None, None
        s = df[["epoch", col]].dropna()
        return s["epoch"].to_numpy(), s[col].to_numpy()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    e, y = series("train_loss_epoch/weighted_sum")
    if e is not None:
        ax[0].plot(e, y, "-o", ms=3, label="train")
    e, y = series("val0_epoch/weighted_sum")
    if e is not None:
        ax[0].plot(e, y, "-o", ms=3, label="val")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("weighted-sum loss")
    ax[0].set_title("loss")
    ax[0].legend()

    e, y = series("val0_epoch/forces_mae")
    if e is not None:
        ax[1].plot(e, y * 1000, "-o", ms=3, label="val forces MAE")
    e, y = series("val0_epoch/per_atom_energy_mae")
    if e is not None:
        ax[1].plot(e, y * 1000, "-o", ms=3, label="val E/atom MAE")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("MAE (meV/A or meV/atom)")
    ax[1].set_title("validation error")
    ax[1].legend()

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/figures/toy_training.png"))
    args = p.parse_args()
    plot(args.csv, args.out)


if __name__ == "__main__":
    main()
