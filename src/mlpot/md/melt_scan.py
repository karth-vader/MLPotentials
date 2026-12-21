"""Find the temperature at which each salt is actually molten in THIS model.

The rigid-ion Tosi-Fumi surrogate does not melt at the experimental melting
point, and the per-salt temperatures in the dataset table are experimental ones.
That is not a detail: a reference trajectory run below the model's own melting
point is a vibrating solid, its MSD saturates instead of growing, and the
diffusion coefficient fitted from it is meaningless. The LiNO3 reference
trajectory generated at 575 K turned out to be exactly that -- its cations moved
0.70 Angstrom in 100 ps, against 2.4 to 3.4 Angstrom for the other three salts.

So before any transport number is believed, each salt gets a short thermostatted
run at a ladder of temperatures and is asked how far its cations actually travel.
Molten here means both of two things: the cation mean-squared displacement is
still growing roughly linearly with time, measured as a log-log slope near 1
rather than near 0, and the cations have travelled more than one
nearest-neighbour spacing, so somebody has actually left their cage. Either test
alone is fooled on a run this short, in opposite directions.

Short runs on purpose. This answers "solid or liquid", not "what is D".

CAVEAT ON NEGATIVE RESULTS, 20 Dec 2026. A "MOLTEN" verdict is hard to fake: you
cannot diffuse without diffusing. A "solid" verdict from this scan is much weaker
evidence, and the first run of it showed why. It equilibrates for 3 ps under
Langevin friction of 0.01/fs, from whatever configuration the dataset left behind,
and 0.01/fs is heavy enough to damp the dynamics it is trying to measure. Starting
from an ordered configuration, 3 ps is also nowhere near long enough to melt a
lattice at any temperature.

The symptom to watch for: in that run NaNO3 came back solid at every temperature
from 700 to 1150 K with its cation displacement moving only from 0.24 to 0.32
neighbour spacings across 450 K of heating. Real systems, solid or not, get more
mobile than that when you heat them by 450 K. That flatness is the scan's own
settings showing through, not the salt's physics.

Before believing that a salt does not melt: equilibrate for tens of picoseconds,
drop the friction by about an order of magnitude, and start from a disordered
configuration (melt it well above the suspected point, then cool into place).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from mlpot.analysis.transport import (diffusion_from_msd, msd_by_species, msd_log_slope,
                                      unwrapped_positions)
from mlpot.potentials.tosifumi import TosiFumiCalculator, TosiFumiModel

_A2_PER_FS_TO_CM2_S = 0.1


def probe(start: Path, temperature_K: float, equil_fs: float, prod_fs: float,
          timestep_fs: float, sample_every_fs: float, seed: int = 0,
          friction_per_fs: float = 0.01, premelt_K: float | None = None,
          premelt_fs: float = 0.0) -> dict:
    atoms = read(start, index="-1")
    atoms.calc = TosiFumiCalculator(TosiFumiModel())
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms)

    dt = timestep_fs * units.fs
    stride = max(1, int(sample_every_fs / timestep_fs))

    # DO NOT TRUST THIS PATH YET, 21 Dec 2026. The intent below is sound, but
    # the one run of it so far produced physically impossible results: with
    # --premelt-K 2000, LiNO3 came back LESS mobile at 850 K than at 700 K,
    # D falling from 1.5e-6 to 9.1e-8 cm2/s while the slope fell from 0.49 to
    # 0.05. Heating a system cannot do that, so the protocol, not the salt, is
    # what the numbers describe.
    #
    # The likely cause: this cell is at FIXED VOLUME, built for a density near
    # the melting point. Holding it at 2000 K there is not "melt it" but "melt
    # it at enormous pressure", and cooling out of that may be freezing in a
    # pressurised, jammed configuration rather than relaxing to a liquid.
    #
    # Before using this again: premelt only modestly above the suspected
    # melting point (nearer 1400 K than 2000 K for these salts), or do the
    # premelt at constant pressure so the cell can expand, and check that D
    # rises monotonically with temperature before reading any verdict.
    #
    # Approach the target temperature from ABOVE when asked. A lattice heated
    # from below can sit superheated well past its own melting point for the
    # few picoseconds a short scan watches it, because melting has to nucleate
    # and nothing in a small periodic box of ordered ions offers a nucleation
    # site. Coming down from a liquid has no such barrier, so a salt that is
    # solid on the way up and liquid on the way down was never really solid at
    # that temperature -- it was a scan too short to let it melt.
    if premelt_K is not None and premelt_fs > 0:
        hot = Langevin(atoms, timestep=dt, temperature_K=premelt_K,
                       friction=friction_per_fs / units.fs, rng=rng)
        hot.run(int(premelt_fs / timestep_fs))

    # Thermostatted throughout, unlike the production driver. The question here
    # is only whether the system is liquid at a KNOWN temperature, so holding
    # the temperature matters more than leaving the dynamics undistorted.
    #
    # Friction is a knob because the default 0.01/fs is heavy enough to damp
    # the very motion being measured: it couples each ion to the bath on a
    # 100 fs timescale, comparable to the cage-escape time it is trying to
    # detect. Lower it by about an order of magnitude for a verdict you intend
    # to believe.
    dyn = Langevin(atoms, timestep=dt, temperature_K=temperature_K,
                   friction=friction_per_fs / units.fs, rng=rng)
    dyn.run(int(equil_fs / timestep_fs))

    frames, temps = [], []

    def collect():
        frames.append(atoms.copy())
        temps.append(atoms.get_temperature())

    dyn.attach(collect, interval=stride)
    dyn.run(int(prod_fs / timestep_fs))

    uw, numbers = unwrapped_positions(frames)
    times, msd = msd_by_species(uw, numbers, sample_every_fs)
    cation_z = next(z for z in msd if z != 0)

    cat = numbers == cation_z
    disp = np.linalg.norm(uw[-1, cat, :] - uw[0, cat, :], axis=-1)
    # nearest-neighbour spacing from the number density of all ions
    volume = frames[0].get_volume()
    spacing = (volume / len(numbers)) ** (1.0 / 3.0)

    d_cat = diffusion_from_msd(times, msd[cation_z]) * _A2_PER_FS_TO_CM2_S
    d_no3 = diffusion_from_msd(times, msd[0]) * _A2_PER_FS_TO_CM2_S
    slope = msd_log_slope(times, msd[cation_z])

    return {
        "temperature_K": temperature_K,
        "mean_realised_T_K": float(np.mean(temps)),
        "n_frames": len(frames),
        "prod_fs": prod_fs,
        "D_cation_cm2_s": float(d_cat),
        "D_NO3_cm2_s": float(d_no3),
        "mean_cation_displacement_A": float(disp.mean()),
        "neighbour_spacing_A": float(spacing),
        "displacement_in_spacings": float(disp.mean() / spacing),
        "msd_log_slope": slope,
        "equil_fs": equil_fs,
        "friction_per_fs": friction_per_fs,
        "premelt_K": premelt_K,
        "premelt_fs": premelt_fs,
        # Both tests, because on a run this short they fail in different ways:
        # the slope can look diffusive while nothing has actually left its cage,
        # and the distance can fall short simply because the run is brief.
        "molten": bool(slope > 0.8 and disp.mean() / spacing > 1.0),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start", type=Path)
    p.add_argument("--temperatures", type=float, nargs="+", required=True)
    p.add_argument("--equil-fs", type=float, default=10000.0)
    p.add_argument("--prod-fs", type=float, default=30000.0)
    p.add_argument("--timestep", type=float, default=1.0)
    p.add_argument("--sample-every-fs", type=float, default=30.0)
    p.add_argument("--friction", type=float, default=0.01,
                   help="Langevin friction in 1/fs. The 0.01 default damps the "
                        "motion being measured; use ~0.001 for a believable "
                        "negative verdict.")
    p.add_argument("--premelt-K", type=float, default=None,
                   help="EXPERIMENTAL, gives wrong answers at 2000 K in this "
                        "fixed-volume cell (see probe()). Disorder the start "
                        "configuration at this temperature before cooling to "
                        "each target, so the target is approached from the "
                        "liquid side. Check that D rises with T before "
                        "believing any verdict from it.")
    p.add_argument("--premelt-fs", type=float, default=0.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    results = []
    for T in args.temperatures:
        r = probe(args.start, T, args.equil_fs, args.prod_fs,
                  args.timestep, args.sample_every_fs,
                  friction_per_fs=args.friction,
                  premelt_K=args.premelt_K, premelt_fs=args.premelt_fs)
        results.append(r)
        print(f"  T={T:6.0f} K (realised {r['mean_realised_T_K']:6.0f})  "
              f"D_cation={r['D_cation_cm2_s']:.3e} cm2/s  "
              f"slope {r['msd_log_slope']:4.2f}  "
              f"moved {r['displacement_in_spacings']:5.2f} spacings  "
              f"{'MOLTEN' if r['molten'] else 'solid'}",
              flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"start": str(args.start), "scan": results}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
