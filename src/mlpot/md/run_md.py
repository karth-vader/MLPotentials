"""Run MD with any ASE calculator and dump a trajectory.

Used for two things:
  1. reference transport runs with the Tosi-Fumi surrogate (fast, numpy)
  2. validation runs with the trained NequIP potential

Production leg is NVE (off a Langevin-equilibrated start) so the dynamics aren't
thermostat-distorted - transport coefficients need that.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet


def make_calc(kind: str, model_path: str | None = None):
    if kind == "tosifumi":
        from mlpot.potentials.tosifumi import TosiFumiCalculator, TosiFumiModel

        return TosiFumiCalculator(TosiFumiModel())
    if kind == "nequip":
        # compiled (torchscript) model loaded via the ASE calculator.
        # identity species map: our extxyz already uses the model type names.
        from nequip.ase import NequIPCalculator

        return NequIPCalculator.from_compiled_model(
            model_path, device="cpu", chemical_species_to_atom_type_map=True
        )
    raise ValueError(kind)


def run(
    start: Path,
    calc_kind: str,
    model_path: str | None,
    temperature_K: float,
    equil_fs: float,
    prod_fs: float,
    timestep_fs: float,
    sample_every_fs: float,
    out: Path,
    seed: int = 0,
) -> Path:
    atoms = read(start, index="-1")
    atoms.calc = make_calc(calc_kind, model_path)
    rng = np.random.default_rng(seed)

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms)

    dt = timestep_fs * units.fs
    n_equil = int(equil_fs / timestep_fs)
    n_prod = int(prod_fs / timestep_fs)
    stride = max(1, int(sample_every_fs / timestep_fs))

    # NVT equilibration (Langevin), then NVE production
    t0 = time.time()
    Langevin(atoms, timestep=dt, temperature_K=temperature_K,
             friction=0.01 / units.fs, rng=rng).run(n_equil)
    print(f"equilibrated {n_equil} steps ({time.time()-t0:.1f}s), T={atoms.get_temperature():.0f} K")

    out.parent.mkdir(parents=True, exist_ok=True)
    traj = Trajectory(out, "w", atoms)
    dyn = VelocityVerlet(atoms, timestep=dt)
    dyn.attach(traj.write, interval=stride)
    t1 = time.time()
    dyn.run(n_prod)
    traj.close()
    print(
        f"production {n_prod} steps ({time.time()-t1:.1f}s), "
        f"{n_prod // stride} frames, drift T={atoms.get_temperature():.0f} K -> {out}"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start", type=Path, help="extxyz/traj to take the last frame from")
    p.add_argument("--calc", choices=["tosifumi", "nequip"], default="tosifumi")
    p.add_argument("--model", default=None, help="compiled nequip model path (--calc nequip)")
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--equil-fs", type=float, default=20000.0)
    p.add_argument("--prod-fs", type=float, default=100000.0)
    p.add_argument("--timestep", type=float, default=1.0)
    p.add_argument("--sample-every-fs", type=float, default=20.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run(
        args.start, args.calc, args.model, args.temperature,
        args.equil_fs, args.prod_fs, args.timestep, args.sample_every_fs,
        args.out, args.seed,
    )


if __name__ == "__main__":
    main()
