"""Sanity checks / exploration for a generated dataset.

RDFs, energy and force distributions, temperature trace. Reads an extxyz
produced by ``mlpot.data.make_dataset`` and writes PNGs.

    python -m mlpot.analysis.explore data/raw/NaNO3_T630_np108.extxyz --out docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.io import read

# headless
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def rdf(frames, sym_a: str, sym_b: str, r_max: float = 8.0, nbins: int = 200):
    """Radial distribution function g_ab(r), averaged over frames.

    Orthorhombic minimum image. r_max must be < L/2.
    """
    edges = np.linspace(0.0, r_max, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    hist = np.zeros(nbins)
    n_used = 0

    for atoms in frames:
        L = atoms.get_cell().lengths()
        if r_max >= 0.5 * L.min():
            continue
        box = np.array(L)
        s = np.array(atoms.get_chemical_symbols())
        pos = atoms.get_positions()
        ia = np.where(s == sym_a)[0]
        ib = np.where(s == sym_b)[0]
        if len(ia) == 0 or len(ib) == 0:
            continue
        d = pos[ia][:, None, :] - pos[ib][None, :, :]
        d -= box * np.round(d / box)
        rr = np.linalg.norm(d, axis=-1)
        if sym_a == sym_b:
            rr = rr[np.triu_indices(len(ia), k=1)]
        else:
            rr = rr.ravel()
        rr = rr[(rr > 1e-6) & (rr < r_max)]
        h, _ = np.histogram(rr, bins=edges)
        vol = np.prod(box)
        n_pairs = (len(ia) * (len(ia) - 1) / 2) if sym_a == sym_b else len(ia) * len(ib)
        norm = shell_vol * n_pairs / vol
        hist += h / norm
        n_used += 1

    if n_used == 0:
        raise ValueError(f"no usable frames for g_{sym_a}{sym_b} (r_max vs box?)")
    return centers, hist / n_used


def explore(xyz_path: Path, out_dir: Path) -> None:
    frames = read(xyz_path, index=":")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = xyz_path.stem
    syms = sorted(set(frames[0].get_chemical_symbols()))
    cation = next(s for s in syms if s != "X")
    natoms = len(frames[0])

    energies = np.array([a.get_potential_energy() for a in frames]) / natoms
    forces = np.concatenate([a.get_forces().ravel() for a in frames])
    temps = np.array([a.get_temperature() for a in frames])

    print(f"{tag}: {len(frames)} frames, {natoms} atoms")
    print(f"  E/atom  {energies.mean():.4f} +/- {energies.std():.4f} eV")
    print(f"  |F|     mean {np.abs(forces).mean():.3f}  max {np.abs(forces).max():.2f} eV/A")
    print(f"  T       {temps.mean():.0f} +/- {temps.std():.0f} K")

    # --- RDFs ---
    fig, ax = plt.subplots(figsize=(6, 4))
    for pair in [(cation, "X"), (cation, cation), ("X", "X")]:
        try:
            r, g = rdf(frames, *pair)
            ax.plot(r, g, label=f"g$_{{{pair[0]}-{pair[1]}}}$".replace("X", "NO3"))
        except ValueError as e:
            print("  skip rdf", pair, e)
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlabel("r (Angstrom)")
    ax.set_ylabel("g(r)")
    ax.set_title(f"{tag} RDF")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_rdf.png", dpi=120)
    plt.close(fig)

    # --- energy / force / temperature diagnostics ---
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].plot(energies)
    axes[0].set_xlabel("frame")
    axes[0].set_ylabel("E/atom (eV)")
    axes[0].set_title("energy trace")
    axes[1].hist(forces, bins=120)
    axes[1].set_xlabel("force component (eV/A)")
    axes[1].set_title("force distribution")
    axes[2].plot(temps)
    axes[2].axhline(temps.mean(), color="r", lw=0.8)
    axes[2].set_xlabel("frame")
    axes[2].set_ylabel("T (K)")
    axes[2].set_title("temperature trace")
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}_diagnostics.png", dpi=120)
    plt.close(fig)
    print(f"  wrote {tag}_rdf.png, {tag}_diagnostics.png -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("xyz", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    for x in args.xyz:
        explore(x, args.out)


if __name__ == "__main__":
    main()
