"""Build molten alkali-nitrate simulation cells (united-atom nitrate).

Cubic box sized from the experimental molten-salt density. Ions placed by
random insertion with a minimum-separation reject so the first MD steps don't
explode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from mlpot.potentials.tosifumi import DEFAULT_IONS

# formula mass of MNO3 in amu (cation + NO3)
_NO3_MASS = 62.004


@dataclass(frozen=True)
class Salt:
    cation: str
    formula_mass: float   # amu, MNO3
    density: float        # g/cm^3, molten, near the melting point
    temperature: float    # K, target for MD (~ Tm + 50)
    melting_point: float  # K, for reference


# Densities and melting points from CRC / Janz molten-salt tables (approximate;
# density is near Tm). TODO: double-check these against Janz 1988 before trusting
# any transport numbers - the density feeds straight into the cell volume.
SALTS: dict[str, Salt] = {
    "LiNO3": Salt("Li", 6.941 + _NO3_MASS, 1.78, 575.0, 525.0),
    "NaNO3": Salt("Na", 22.990 + _NO3_MASS, 1.90, 630.0, 581.0),
    "KNO3": Salt("K", 39.098 + _NO3_MASS, 1.87, 660.0, 607.0),
    "CsNO3": Salt("Cs", 132.905 + _NO3_MASS, 2.82, 740.0, 687.0),
}

_AMU_PER_CM3_TO_A3 = 1.66053906660  # (amu -> g) * (cm^3 -> A^3) = 1e24 * 1.66e-24


def box_length(salt: str, n_pairs: int) -> float:
    """Cubic box edge (Angstrom) for ``n_pairs`` formula units at table density."""
    s = SALTS[salt]
    vol_a3 = n_pairs * s.formula_mass * _AMU_PER_CM3_TO_A3 / s.density
    return float(vol_a3 ** (1.0 / 3.0))


def build_melt(
    salt: str,
    n_pairs: int = 108,
    rng: np.random.Generator | None = None,
    min_dist: float = 2.2,
    max_tries: int = 20000,
) -> Atoms:
    """Random-insertion melt cell. Symbols are ion labels (cation, and ``X`` for NO3)."""
    if rng is None:
        rng = np.random.default_rng()
    s = SALTS[salt]
    L = box_length(salt, n_pairs)
    n_sites = 2 * n_pairs

    pos = np.empty((n_sites, 3))
    placed = 0
    tries = 0
    while placed < n_sites and tries < max_tries:
        tries += 1
        cand = rng.uniform(0, L, 3)
        if placed:
            d = cand - pos[:placed]
            d -= L * np.round(d / L)
            if np.min(np.linalg.norm(d, axis=1)) < min_dist:
                continue
        pos[placed] = cand
        placed += 1
    if placed < n_sites:
        raise RuntimeError(
            f"only placed {placed}/{n_sites} ions for {salt} at L={L:.2f} A "
            f"(min_dist={min_dist}). Lower min_dist or n_pairs."
        )

    symbols = [s.cation] * n_pairs + ["X"] * n_pairs
    atoms = Atoms(symbols=symbols, positions=pos, cell=[L, L, L], pbc=True)

    masses = atoms.get_masses()
    masses[:n_pairs] = DEFAULT_IONS[s.cation].mass
    masses[n_pairs:] = DEFAULT_IONS["X"].mass
    atoms.set_masses(masses)

    atoms.info["salt"] = salt
    atoms.info["n_pairs"] = n_pairs
    atoms.info["target_temperature_K"] = s.temperature
    return atoms
