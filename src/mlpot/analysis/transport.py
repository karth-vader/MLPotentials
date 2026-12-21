"""Transport properties from an MD trajectory.

Self-diffusion D per species from the Einstein relation (mean-squared
displacement, averaged over time origins), and a crude cation transference
number

    t+ = D+ / (D+ + D-)

which ignores ion-ion cross-correlations (Onsager off-diagonals) - fine for
checking the *trend*, not for a quantitative number. Error bars by splitting the
trajectory into blocks.

The "known trend" being checked: t+ rises Li -> Cs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read


def unwrapped_positions(frames) -> tuple[np.ndarray, np.ndarray]:
    """(n_frames, n_atoms, 3) positions with PBC jumps removed, + atomic numbers."""
    n = len(frames)
    pos = np.stack([f.get_positions() for f in frames])
    cell = np.array(frames[0].get_cell())
    box = np.diag(cell)
    # remove jumps: wherever a coord moves > L/2 between frames, subtract a box
    disp = np.diff(pos, axis=0)
    disp -= box * np.round(disp / box)
    unwrapped = np.empty_like(pos)
    unwrapped[0] = pos[0]
    unwrapped[1:] = pos[0] + np.cumsum(disp, axis=0)
    return unwrapped, frames[0].get_atomic_numbers()


def msd_by_species(unwrapped: np.ndarray, numbers: np.ndarray, dt_fs: float,
                   max_lag_frac: float = 0.5):
    """MSD(t) per atomic number, averaged over time origins (FFT-free, O(N*T^2))."""
    n_frames = unwrapped.shape[0]
    max_lag = int(n_frames * max_lag_frac)
    lags = np.arange(1, max_lag)
    out = {}
    for z in np.unique(numbers):
        sel = unwrapped[:, numbers == z, :]
        msd = np.empty(len(lags))
        for i, lag in enumerate(lags):
            d = sel[lag:] - sel[:-lag]
            msd[i] = np.mean(np.sum(d * d, axis=-1))
        out[int(z)] = msd
    times_fs = lags * dt_fs
    return times_fs, out


def diffusion_from_msd(times_fs: np.ndarray, msd: np.ndarray,
                       fit_lo: float = 0.2, fit_hi: float = 0.8) -> float:
    """D (Angstrom^2/fs) from the slope of MSD vs t in a middle window; D = slope/6."""
    n = len(times_fs)
    a, b = int(n * fit_lo), int(n * fit_hi)
    slope = np.polyfit(times_fs[a:b], msd[a:b], 1)[0]
    return slope / 6.0


def msd_log_slope(times_fs: np.ndarray, msd: np.ndarray,
                  fit_lo: float = 0.2, fit_hi: float = 0.8) -> float:
    """d log(MSD) / d log(t) over the same window D is fitted on.

    This is the test of whether fitting a diffusion coefficient means anything.
    Einstein diffusion gives MSD proportional to t, so the slope is 1. A solid
    gives an MSD that rises once and then flattens as every particle reaches the
    wall of its cage, so the slope falls towards 0 while a straight-line fit
    through the flat part still returns a confident, meaningless D.

    Unlike "how far did the cations get", this does not depend on how long the
    run is. A genuine melt at D = 1.6e-6 cm2/s covers only about 3 Angstrom net
    in 100 ps, less than one neighbour spacing, so a distance threshold calls
    real liquids solid on short runs. The slope does not have that problem.
    """
    n = len(times_fs)
    a, b = int(n * fit_lo), int(n * fit_hi)
    t, m = times_fs[a:b], msd[a:b]
    good = m > 0
    if good.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(t[good]), np.log(m[good]), 1)[0])


# atomic number -> label. 0 is our united-atom nitrate ("X").
_Z_LABEL = {0: "NO3", 3: "Li", 11: "Na", 19: "K", 55: "Cs"}
_A2_PER_FS_TO_CM2_S = 1e-16 / 1e-15  # (Angstrom^2 -> cm^2) / (fs -> s) = 0.1


def analyse(traj_path: Path, dt_fs: float, n_blocks: int = 4) -> dict:
    frames = read(traj_path, index=":")
    if len(frames) < 20:
        raise ValueError(f"{traj_path}: only {len(frames)} frames, need more for MSD")

    # whole-trajectory estimate
    unwrapped, numbers = unwrapped_positions(frames)
    times, msd = msd_by_species(unwrapped, numbers, dt_fs)
    D = {z: diffusion_from_msd(times, m) for z, m in msd.items()}

    # block error bars
    block_len = len(frames) // n_blocks
    block_D: dict[int, list[float]] = {z: [] for z in D}
    for k in range(n_blocks):
        chunk = frames[k * block_len:(k + 1) * block_len]
        if len(chunk) < 20:
            continue
        uw, num = unwrapped_positions(chunk)
        t_b, msd_b = msd_by_species(uw, num, dt_fs)
        for z, m in msd_b.items():
            block_D[z].append(diffusion_from_msd(t_b, m))

    cation_z = next((z for z in D if z != 0), None)

    # Is this trajectory diffusive at all? A fitted slope is returned whether or
    # not there is anything to fit: a vibrating solid has an MSD that rises and
    # then flattens, and a straight line through the middle of it comes back with
    # a confident, meaningless D. The LiNO3 reference run at 575 K read
    # 1.6e-9 cm2/s this way while its cations covered 0.70 Angstrom in 100 ps,
    # which is rattling inside a cage, not transport. Nothing in the pipeline
    # asked, so nothing said.
    #
    # The test is the log-log slope of MSD against t over the window D is fitted
    # on: 1 for Einstein diffusion, falling to 0 for a caged solid. Reported, not
    # enforced -- the caller is told, loudly, and decides.
    realised_T = float(np.mean([f.get_temperature() for f in frames[::max(1, len(frames)//50)]]))
    spacing = float((frames[0].get_volume() / len(numbers)) ** (1.0 / 3.0))
    net = np.linalg.norm(unwrapped[-1] - unwrapped[0], axis=-1)
    cat_disp = float(net[numbers == cation_z].mean()) if cation_z is not None else float("nan")
    log_slope = msd_log_slope(times, msd[cation_z]) if cation_z is not None else float("nan")

    result = {
        "trajectory": str(traj_path),
        "n_frames": len(frames),
        "dt_fs": dt_fs,
        "realised_temperature_K": realised_T,
        "neighbour_spacing_A": spacing,
        "mean_cation_displacement_A": cat_disp,
        "displacement_in_spacings": cat_disp / spacing,
        "msd_log_slope": log_slope,
        "diffusive": bool(log_slope > 0.8),
        "D_cm2_s": {},
        "D_stderr_cm2_s": {},
    }
    for z, d in D.items():
        result["D_cm2_s"][_Z_LABEL.get(z, str(z))] = d * _A2_PER_FS_TO_CM2_S
        bd = np.array(block_D[z]) * _A2_PER_FS_TO_CM2_S
        result["D_stderr_cm2_s"][_Z_LABEL.get(z, str(z))] = (
            float(bd.std(ddof=1) / np.sqrt(len(bd))) if len(bd) > 1 else float("nan")
        )

    if cation_z is not None and 0 in D:
        dp, dm = D[cation_z], D[0]
        result["t_cation"] = dp / (dp + dm)
        # propagate block spread
        tvals = []
        for kp, km in zip(block_D[cation_z], block_D[0]):
            if kp + km > 0:
                tvals.append(kp / (kp + km))
        result["t_cation_stderr"] = (
            float(np.std(tvals, ddof=1) / np.sqrt(len(tvals))) if len(tvals) > 1 else float("nan")
        )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traj", type=Path, nargs="+")
    p.add_argument("--dt-fs", type=float, required=True,
                   help="time between saved frames (timestep * sample stride)")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--out", type=Path, default=None, help="write combined json")
    args = p.parse_args()

    results = []
    for t in args.traj:
        r = analyse(t, args.dt_fs, args.blocks)
        results.append(r)
        tc = r.get("t_cation")
        tc_s = f"{tc:.3f} +/- {r.get('t_cation_stderr', float('nan')):.3f}" if tc else "n/a"
        d = {k: f"{v:.3e}" for k, v in r["D_cm2_s"].items()}
        print(f"{t.name}: T={r['realised_temperature_K']:.0f} K  D {d}  t+ = {tc_s}")
        print(f"  MSD log-log slope {r['msd_log_slope']:.2f} (1.0 = diffusive, 0 = caged); "
              f"cations moved {r['mean_cation_displacement_A']:.2f} A "
              f"= {r['displacement_in_spacings']:.2f} neighbour spacings")
        if not r["diffusive"]:
            print(f"  NOT DIFFUSIVE: treat D and t+ above as meaningless, this trajectory "
                  f"is not a liquid. Check the temperature against the MODEL's melting "
                  f"point (mlpot.md.melt_scan), not the experimental one.")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
