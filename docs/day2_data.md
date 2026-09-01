# Day 2 — training data

## What I did

No DFT / cluster access this week, so the training labels come from a **classical
surrogate**: a Tosi-Fumi / Born-Mayer-Huggins rigid-ion potential
([`src/mlpot/potentials/tosifumi.py`](../src/mlpot/potentials/tosifumi.py)).
That reframes the project's headline question to:

> does an E(3)-equivariant MLIP, trained only on Tosi-Fumi energies and forces,
> reproduce the **Li -> Cs transference-number trend** that the Tosi-Fumi model
> itself produces?

The classical model is known to give that trend (it's size/charge-driven and
rigid-ion models capture it), so it's a fair target. If I get DFT data later it
drops into the same pipeline — only the labels change.

## The model (v1)

- Cations Li/Na/K/Cs: point charge +1.
- **NO3- as a single spherical site** ("X"), charge -1, mass 62. This throws away
  the internal N-O modes and the planar geometry. Deliberate — gets the whole
  pipeline (data -> train -> MD -> transport) working on something cheap and
  stable first. 4-site flexible nitrate is the obvious next upgrade.
- Born-Mayer repulsion with the standard Pauling factor, `b = 0.211 eV`,
  `rho = 0.317 A`. Dispersion terms wired in but set to zero for v1.
- Coulomb via damped-shifted-force (Fennell & Gezelter 2006), `alpha = 0.2 /A`,
  `r_cut = 9 A` — pairwise, no Ewald.
- `sigma` (Born radii) hand-set so the size ordering is right (Li 0.82, Na 1.17,
  K 1.46, Cs 1.90, NO3 1.79 A). **Not fitted to anything yet** — see caveats.

Forces verified against finite difference (max abs error ~3e-10).

## The dataset

`python -m mlpot.data.make_dataset --salts LiNO3 NaNO3 KNO3 CsNO3 --n-pairs 108
--equil 3000 --prod 12000 --stride 20`

Per salt: 108 formula units (216 sites), cubic cell from the Janz molten-salt
density, `pre_relax` (capped steepest descent) -> 0.5 fs damped melt-in -> 1 fs
Langevin NVT equilibration -> 600 snapshots sampled every 20 fs. Output is
extxyz + a JSON sidecar (T, density, seed, git sha, potential params).

| salt  | T target (K) | <T> MD (K) | E/atom (eV)      | mean \|F\| (eV/A) |
|-------|-------------|-----------|------------------|-------------------|
| LiNO3 | 575         | 581 +/- 31 | -1.969 +/- 0.006 | 0.27              |
| NaNO3 | 630         | 629 +/- 37 | -1.641 +/- 0.007 | 0.28              |
| KNO3  | 660         | 659 +/- 39 | -1.321 +/- 0.009 | 0.28              |
| CsNO3 | 740         | 740 +/- 41 | -0.861 +/- 0.012 | 0.32              |

E/atom rises (less bound) Li -> Cs, as expected — bigger cation, longer
cation-anion contact, weaker Coulomb.

## Sanity checks (`mlpot.analysis.explore`, figures in `docs/figures/`)

- **RDFs look like a molten salt.** Sharp cation-anion first peak; like-ion peaks
  sit in the first-shell gap (charge ordering); g -> 1 by ~7-8 A.
- **Size trend is there.** Cation-NO3 first peak moves out ~2.7 A (Li) -> ~3.8 A
  (Cs). This is the structural signature behind the transport trend, so seeing it
  in the labels is the main go/no-go for Day 2. OK.
- Force components ~Gaussian, no fat tails.
- **Known issue: slow energy drift.** E/atom drifts down ~0.9% across the 600
  production frames (e.g. NaNO3 -1.635 -> -1.650). The random-insertion packing
  is still annealing — 3000 steps of equilibration isn't enough. Fine for a toy
  pipeline; for the Day 4 "real" dataset: longer equilibration, or a short NPT to
  relax density first, and discard more of the head of the trajectory.

## Caveats to carry forward

- `sigma`/charges not calibrated — first-peak positions and densities should be
  checked against experiment before any transport number is quoted.
- United-atom nitrate: no rotational/vibrational anion dynamics, which *could*
  matter for how the anion contributes to conductivity.
- Single cell size (216 sites). Transport is finite-size sensitive
  (Yeh-Hummer) — need at least one larger cell before trusting D.
- Langevin thermostat perturbs dynamics; for transport (Day 4) re-run the
  production leg in NVE off equilibrated Langevin configs, or use a gentler
  thermostat.
