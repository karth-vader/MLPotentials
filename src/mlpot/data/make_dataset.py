"""Generate a labelled dataset for one or more alkali-nitrate melts.

Runs Langevin NVT MD with the Tosi-Fumi surrogate potential, then dumps
snapshots (positions + box + energy + forces) to extxyz for NequIP.

    python -m mlpot.data.make_dataset --salts NaNO3 --n-pairs 108 \
        --equil 3000 --prod 12000 --stride 20 --out data/raw

Everything is small on purpose - this is the toy set for getting the pipeline
working (Day 3). The bigger set comes later.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from ase.io import write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator

from mlpot.data.build import SALTS, build_melt
from mlpot.potentials.tosifumi import TosiFumiCalculator, TosiFumiModel


def pre_relax(atoms, model, steps: int = 400, max_disp: float = 0.08) -> float:
    """Capped steepest-descent to kill the overlaps random insertion leaves behind.

    Plain FIRE/MD blows up here - the initial forces from two ions sitting ~2.2 A
    apart under Born-Mayer repulsion are enormous. Move each atom along its force
    by at most ``max_disp`` A/step; that drains the pathological energy without
    integrating anything. Returns the final max force (eV/A).
    """
    pos = atoms.get_positions()
    cell = np.array(atoms.get_cell())
    box = np.diag(cell)
    syms = list(atoms.get_chemical_symbols())
    fmax = np.inf
    for _ in range(steps):
        _, f = model.energy_forces(pos, syms, cell, pbc=True)
        fmax = float(np.linalg.norm(f, axis=1).max())
        if fmax < 20.0:  # "good enough to hand to Langevin"
            break
        fn = np.linalg.norm(f, axis=1, keepdims=True)
        step = np.where(fn > 0, np.minimum(max_disp, 0.01 * fn) * f / fn, 0.0)
        pos = (pos + step) % box
    atoms.set_positions(pos)
    return fmax


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def run_one(
    salt: str,
    n_pairs: int,
    equil_steps: int,
    prod_steps: int,
    stride: int,
    timestep_fs: float,
    friction_per_fs: float,
    seed: int,
    out_dir: Path,
    temperature: float | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    model = TosiFumiModel()
    atoms = build_melt(salt, n_pairs=n_pairs, rng=rng)
    # the rigid-ion model's melting points don't match experiment, so sometimes
    # the per-salt table T (which tracks the real Tm) sits too close to the
    # *model's* freezing point and the melt partially orders mid-run. Allow an
    # override. See docs/notes.md (NaNO3 froze at 630 K).
    T = temperature if temperature is not None else SALTS[salt].temperature

    fmax = pre_relax(atoms, model)
    print(f"[{salt}] pre-relax done, fmax = {fmax:.1f} eV/A")
    atoms.calc = TosiFumiCalculator(model)

    MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
    Stationary(atoms)

    t0 = time.time()
    # --- melt-in: heavily damped, half timestep, to settle the structure ---
    melt_in = Langevin(
        atoms,
        timestep=0.5 * units.fs,
        temperature_K=T,
        friction=0.1 / units.fs,
        rng=rng,
    )
    melt_in.run(max(500, equil_steps // 4))

    # --- equilibration at production settings ---
    dyn = Langevin(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=T,
        friction=friction_per_fs / units.fs,
        rng=rng,
    )
    dyn.run(equil_steps)
    equil_wall = time.time() - t0
    print(
        f"[{salt}] equilibrated in {equil_wall:.1f}s, "
        f"T = {atoms.get_temperature():.0f} K (target {T:.0f})"
    )

    # --- production, sampling every `stride` steps ---
    frames = []
    temps = []
    n_blocks = prod_steps // stride
    for b in range(n_blocks):
        dyn.run(stride)
        e = atoms.get_potential_energy()
        f = atoms.get_forces()
        temps.append(atoms.get_temperature())
        snap = atoms.copy()
        snap.calc = SinglePointCalculator(snap, energy=e, forces=f)
        snap.info["salt"] = salt
        frames.append(snap)
    prod_wall = time.time() - t0 - equil_wall
    print(
        f"[{salt}] {len(frames)} frames in {prod_wall:.1f}s "
        f"(<T> = {np.mean(temps):.0f} +/- {np.std(temps):.0f} K, target {T:.0f})"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    xyz_path = out_dir / f"{salt}_T{int(T)}_np{n_pairs}.extxyz"
    write(xyz_path, frames, format="extxyz")

    meta = {
        "salt": salt,
        "cation": SALTS[salt].cation,
        "temperature_K": T,
        "density_g_cm3": SALTS[salt].density,
        "n_pairs": n_pairs,
        "n_atoms": 2 * n_pairs,
        "n_frames": len(frames),
        "mean_temperature_K": float(np.mean(temps)),
        "std_temperature_K": float(np.std(temps)),
        "equil_steps": equil_steps,
        "prod_steps": prod_steps,
        "stride": stride,
        "timestep_fs": timestep_fs,
        "friction_per_fs": friction_per_fs,
        "seed": seed,
        "potential": "tosi-fumi-v1 united-atom nitrate",
        "alpha": model.alpha,
        "r_cut": model.r_cut,
        "git_sha": _git_sha(),
    }
    (xyz_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
    print(f"[{salt}] wrote {xyz_path}  (+ .json)")
    return xyz_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--salts", nargs="+", default=list(SALTS), choices=list(SALTS))
    p.add_argument("--n-pairs", type=int, default=108)
    p.add_argument("--equil", type=int, default=3000, help="equilibration steps")
    p.add_argument("--prod", type=int, default=12000, help="production steps")
    p.add_argument("--stride", type=int, default=20, help="sample every N steps")
    p.add_argument("--timestep", type=float, default=1.0, help="fs")
    p.add_argument("--friction", type=float, default=0.01, help="1/fs, Langevin")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--temperature", type=float, default=None,
                   help="override the per-salt table temperature (K), applied to all --salts")
    args = p.parse_args()

    for i, salt in enumerate(args.salts):
        run_one(
            salt,
            n_pairs=args.n_pairs,
            equil_steps=args.equil,
            prod_steps=args.prod,
            stride=args.stride,
            timestep_fs=args.timestep,
            friction_per_fs=args.friction,
            seed=args.seed + i,  # different seed per salt
            out_dir=args.out,
            temperature=args.temperature,
        )


if __name__ == "__main__":
    main()
