"""Tosi-Fumi / Born-Mayer-Huggins rigid-ion potential for molten alkali nitrates.

This is the classical *surrogate* used to label training data for the MLIP, and
later as the ground-truth reference the MLIP gets compared against. It is NOT
meant to be quantitative nitrate chemistry.

Model (v1, "united-atom nitrate"):
  - alkali cation  -> single point charge, +1 e
  - NO3-           -> single spherical site "X", -1 e, mass 62
    (deliberate simplification; drops the internal N-O modes and the planar
     geometry. See docs/notes.md for why and when to revisit.)

Pair energy between sites i, j (r = distance):

    U_ij(r) = b * F_ij * exp((sigma_i + sigma_j - r) / rho)      Born-Mayer repulsion
              - C_ij / r**6 - D_ij / r**8                        dispersion (off by default)
              + q_i q_j * k_e * DSF(r)                           damped-shifted-force Coulomb

    F_ij = 1 + |z_i|/n_i + |z_j|/n_j        Pauling factor (Tosi & Fumi 1964)
    b    = 0.211 eV  (the standard 0.338e-19 J)
    rho  = 0.317 Angstrom

Coulomb uses the damped shifted force scheme (Fennell & Gezelter, JCP 124, 234104
(2006)) so the whole thing is short-ranged and pairwise - no Ewald. alpha ~ 0.2/A,
r_cut ~ 8-10 A.

Refs: Tosi & Fumi, J. Phys. Chem. Solids 25, 45 (1964); Sangster & Dixon, Adv.
Phys. 25, 247 (1976); Fennell & Gezelter (2006). Nitrate radius: Jenkins &
Thakur thermochemical radius ~1.79 A.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Coulomb constant in eV * Angstrom / e**2
K_E = 14.399645

# Tosi-Fumi constants
B_REP = 0.211  # eV
RHO = 0.317    # Angstrom


@dataclass(frozen=True)
class IonParams:
    charge: float      # e
    sigma: float       # Born radius, Angstrom
    n_valence: float   # electrons in the outer shell, for the Pauling factor
    mass: float        # amu


# v1 parameters. sigma values are hand-set so the ionic-size ordering is right
# (Li << Na < K < Cs, X between K and Cs); they are close to Pauling/Shannon-ish
# radii but not fitted to anything yet. n_valence: 2 for Li (1s2), 8 for the rest.
# TODO: these need at least a rough calibration against experimental molten-salt
# densities / RDF first-peak positions before any results mean much.
DEFAULT_IONS: dict[str, IonParams] = {
    "Li": IonParams(+1.0, 0.82, 2.0, 6.941),
    "Na": IonParams(+1.0, 1.17, 8.0, 22.990),
    "K": IonParams(+1.0, 1.46, 8.0, 39.098),
    "Cs": IonParams(+1.0, 1.90, 8.0, 132.905),
    "X": IonParams(-1.0, 1.79, 8.0, 62.004),  # united-atom NO3-
}

# dispersion coefficients C_ij (eV*A^6), D_ij (eV*A^8): left at zero for v1.
# Kept in the signature so turning them on later doesn't churn the API.
DEFAULT_C: dict[tuple[str, str], float] = {}
DEFAULT_D: dict[tuple[str, str], float] = {}


@dataclass
class TosiFumiModel:
    ions: dict[str, IonParams] = field(default_factory=lambda: dict(DEFAULT_IONS))
    c6: dict[tuple[str, str], float] = field(default_factory=lambda: dict(DEFAULT_C))
    d8: dict[tuple[str, str], float] = field(default_factory=lambda: dict(DEFAULT_D))
    alpha: float = 0.2   # DSF damping, 1/Angstrom
    r_cut: float = 9.0   # Angstrom

    def species_list(self) -> list[str]:
        return list(self.ions)

    # -- per-pair lookups ---------------------------------------------------
    def _c6(self, a: str, b: str) -> float:
        return self.c6.get((a, b), self.c6.get((b, a), 0.0))

    def _d8(self, a: str, b: str) -> float:
        return self.d8.get((a, b), self.d8.get((b, a), 0.0))

    def energy_forces(
        self,
        positions: np.ndarray,   # (N, 3) Angstrom
        symbols: list[str],      # length N, each in self.ions
        cell: np.ndarray,        # (3, 3) Angstrom, assumed orthorhombic for min-image
        pbc: bool = True,
    ) -> tuple[float, np.ndarray]:
        """Total energy (eV) and forces (N, 3) (eV/Angstrom).

        Orthorhombic minimum-image convention. O(N^2) over all pairs with a
        distance cutoff mask - fine for the few-hundred-atom melt cells here.
        """
        pos = np.asarray(positions, dtype=float)
        n = len(pos)
        idx = np.array([self.species_list().index(s) for s in symbols])
        q = np.array([self.ions[s].charge for s in symbols])
        sig = np.array([self.ions[s].sigma for s in symbols])
        nval = np.array([self.ions[s].n_valence for s in symbols])

        box = np.diag(np.asarray(cell, dtype=float)) if pbc else None

        # pairwise displacement r_i - r_j
        disp = pos[:, None, :] - pos[None, :, :]  # (N, N, 3)
        if pbc:
            disp -= box * np.round(disp / box)
        dist = np.linalg.norm(disp, axis=-1)  # (N, N)

        iu = np.triu_indices(n, k=1)
        rij = dist[iu]
        dvec = disp[iu]  # (P, 3), points from j to i

        mask = rij < self.r_cut
        rij = rij[mask]
        dvec = dvec[mask]
        ia = iu[0][mask]
        jb = iu[1][mask]

        # --- Born-Mayer repulsion ---
        sig_sum = sig[ia] + sig[jb]
        pauling = 1.0 + np.abs(q[ia]) / nval[ia] + np.abs(q[jb]) / nval[jb]
        u_rep = B_REP * pauling * np.exp((sig_sum - rij) / RHO)
        # dU/dr = -u_rep / RHO  ->  f_scalar = -dU/dr = u_rep / RHO   (repulsive)
        f_rep = u_rep / RHO

        # --- dispersion (zero unless c6/d8 populated) ---
        sym_arr = np.array(symbols)
        c6 = np.array([self._c6(a, b) for a, b in zip(sym_arr[ia], sym_arr[jb])])
        d8 = np.array([self._d8(a, b) for a, b in zip(sym_arr[ia], sym_arr[jb])])
        r6 = rij**6
        r8 = rij**8
        u_disp = -c6 / r6 - d8 / r8
        # dU/dr = 6 c6 / r^7 + 8 d8 / r^9 ; f_scalar = -dU/dr
        f_disp = -(6.0 * c6 / (r6 * rij) + 8.0 * d8 / (r8 * rij))

        # --- DSF Coulomb ---
        a = self.alpha
        rc = self.r_cut
        qq = K_E * q[ia] * q[jb]
        erfc_r = _erfc(a * rij)
        erfc_rc = math.erfc(a * rc)
        # shift + force-shift terms evaluated at rc
        fc_rc = erfc_rc / rc**2 + (2.0 * a / math.sqrt(math.pi)) * math.exp(-(a**2) * rc**2) / rc
        u_coul = qq * (erfc_r / rij - erfc_rc / rc + fc_rc * (rij - rc))
        # dE/dr = qq * [ -(erfc(a r)/r^2 + 2a/sqrt(pi) e^{-a^2 r^2}/r) + fc_rc ]
        dcoul = qq * (
            -(erfc_r / rij**2 + (2.0 * a / math.sqrt(math.pi)) * np.exp(-(a**2) * rij**2) / rij)
            + fc_rc
        )
        f_coul = -dcoul

        energy = float(np.sum(u_rep + u_disp + u_coul))

        f_scalar = f_rep + f_disp + f_coul  # -dU/dr, along unit(r_i - r_j)
        rhat = dvec / rij[:, None]
        pair_f = f_scalar[:, None] * rhat  # force on i from j

        forces = np.zeros_like(pos)
        np.add.at(forces, ia, pair_f)
        np.add.at(forces, jb, -pair_f)

        return energy, forces


try:
    from scipy.special import erfc as _erfc  # fast, vectorized
except ImportError:  # pragma: no cover - scipy is in the env, this is just insurance
    def _erfc(x: np.ndarray) -> np.ndarray:
        return np.vectorize(math.erfc)(x)


# --------------------------------------------------------------------------
# ASE calculator wrapper
# --------------------------------------------------------------------------
try:
    from ase.calculators.calculator import Calculator, all_changes

    class TosiFumiCalculator(Calculator):
        """ASE calculator around :class:`TosiFumiModel`.

        Expects ``atoms`` whose chemical symbols are the *ion* labels used by the
        model: ``Li``/``Na``/``K``/``Cs`` for cations and ``X`` for the
        united-atom nitrate. (``X`` is a real ASE placeholder symbol, atomic
        number 0, so ASE won't choke on it - we override the mass ourselves.)
        """

        implemented_properties = ["energy", "free_energy", "forces"]

        def __init__(self, model: TosiFumiModel | None = None, **kw):
            super().__init__(**kw)
            self.model = model or TosiFumiModel()

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            symbols = list(self.atoms.get_chemical_symbols())
            e, f = self.model.energy_forces(
                self.atoms.get_positions(),
                symbols,
                np.array(self.atoms.get_cell()),
                pbc=bool(np.all(self.atoms.get_pbc())),
            )
            self.results["energy"] = e
            self.results["free_energy"] = e
            self.results["forces"] = f

except ImportError:  # ase not importable - fine for pure-numpy use
    TosiFumiCalculator = None  # type: ignore
