# Where things stand

_Updated 20 December 2026. The previous version of this file was written mid-Day-4
on 1 September 2026 and had gone stale in both directions: jobs it listed as
"in flight" had finished, and results it treated as pending turned out to be
invalid rather than missing._

## The short version

The pipeline runs end to end. The science does not have an answer yet, and the
reason is not that the last step is unfinished: **not one of the four reference
trajectories is in the diffusive regime**, so there is no transport number for a
learned potential to be compared against. Every transference number this project
could have reported up to now rested on a question nobody asked.

Do not cite a diffusion coefficient, a transference number, or a Li-to-Cs trend
from this repository. There isn't one.

## What is actually done

- **The surrogate.** Tosi-Fumi / Born-Mayer-Huggins rigid-ion potential with a
  united-atom nitrate, damped-shifted-force Coulomb, finite-difference checked
  against its own analytic forces. Works. Its ionic radii are hand-set and
  uncalibrated, dispersion is switched off, and its own docstring says so.
- **Melt-cell builder and dataset generation.** Langevin datasets for all four
  salts in `data/full/`, 800 frames each, with RDF and energy-drift diagnostics.
- **NequIP training path.** A toy run trains end to end: 10 epochs, about 57 s on
  CPU, test force MAE around 36 meV/A. `configs/nequip_full.yaml` and
  `configs/nequip_prod.yaml` exist but have not been run.
- **MD driver** (`mlpot.md.run_md`): Langevin equilibration then NVE production,
  with either the surrogate or a compiled NequIP model.
- **Transport analysis** (`mlpot.analysis.transport`): MSD per species, diffusion
  from the Einstein relation, a crude transference number, block error bars, and
  as of today the diagnostics described below.

## What went wrong, and how it stayed hidden

`transport.analyse` fitted a straight line to MSD against t and divided the slope
by six. That returns a number for any input. A caged solid has an MSD that rises
once and then flattens, and a line through the flat part comes back with a
confident, meaningless diffusion coefficient. Nothing compared the result against
anything outside the fit, so nothing objected.

Measured today, with the realised temperature read back off each trajectory:

| reference run | nominal T | realised T | MSD log-log slope | cation displacement | verdict |
|---|---|---|---|---|---|
| `ref_LiNO3.traj` | 575 K | 566 K | 0.00 | 0.70 Å (0.22 spacings) | solid |
| `ref_NaNO3.traj` | 630 K | 829 K | 0.66 | 3.13 Å (0.94 spacings) | sub-diffusive |
| `ref_KNO3.traj` | 660 K | 851 K | 0.27 | 2.42 Å (0.68 spacings) | sub-diffusive |
| `ref_CsNO3.traj` | 740 K | 829 K | 0.64 | 3.37 Å (0.87 spacings) | sub-diffusive |

Two separate faults.

**LiNO3 was frozen.** At 575 K in this model the cations vibrate about lattice
sites and go nowhere: 0.70 Å of net displacement in 100 ps. The NaNO3 freezing at
630 K was caught back in September and fixed by regenerating at 700 K; the same
failure in LiNO3 at 575 K was never looked for. The cause is the one already
written down in September, applied to the wrong salt: **the temperatures in the
dataset table are experimental melting points, and this surrogate does not melt
where experiment does.** Its parameters were never calibrated, so its melting
point is somewhere else entirely, and nothing says it is near the real one for any
of the four salts.

**The other three never ran at their nominal temperatures.** Production is NVE off
a Langevin start, and the realised temperature was neither held nor recorded. All
three settled near 830-850 K instead of 630, 660 and 740 K. Comparing a
transference number across salts measured at 566 K, 829 K, 851 K and 829 K would
have been measuring temperature, not chemistry, and the apparent absence of a
Li-to-Cs trend in those numbers means nothing for the same reason.

The thing worth keeping from this: the run's own internal consistency said
nothing. The temperature log for a frozen LiNO3 reads a steady, believable 566 K,
the energy is conserved, the RDF has a first peak where a first peak belongs. What
caught it was a quantity compared against an external expectation, which is the
check nobody had written.

## What is new today

- `transport.analyse` now reports `realised_temperature_K`, `msd_log_slope`,
  `mean_cation_displacement_A`, `displacement_in_spacings` and a `diffusive` flag,
  and the CLI prints a loud warning when the slope says there is nothing to fit.
  The slope is what decides it: a distance threshold alone calls real liquids
  solid on short runs, since a melt at 1.6e-6 cm²/s covers only about 3 Å net in
  100 ps, less than one neighbour spacing.
- `mlpot.md.melt_scan` finds the temperature at which a salt is molten **in this
  model**, by running short thermostatted probes up a temperature ladder and
  asking both whether the MSD is still growing linearly and whether the cations
  have left their cages. Raw output in `docs/meltscan/`.

### First melt scan, 20 Dec 2026

16 probes, 3 ps equilibration and 15 ps production each, from the last frame of
each salt's dataset.

| salt | nominal T | 1st probe | 2nd | 3rd | 4th | verdict |
|---|---|---|---|---|---|---|
| LiNO3 | 575 K | 700 K, slope 0.72 | 850 K, 0.71 | 1000 K, 0.74 | **1150 K, 0.99** | molten at 1150 K |
| NaNO3 | 630 K | 700 K, slope 0.08 | 850 K, 0.20 | 1000 K, 0.25 | 1150 K, 0.10 | solid throughout |
| KNO3 | 660 K | 660 K, slope 0.45 | 800 K, 0.37 | 950 K, 0.56 | 1100 K, 0.64 | solid throughout |
| CsNO3 | 740 K | 740 K, slope 0.39 | 880 K, 0.36 | 1020 K, 0.34 | 1160 K, 0.52 | solid throughout |

**One result here is usable and three are not.** LiNO3 is genuinely molten at
1150 K: slope 0.99, 2.13 neighbour spacings, D = 6.5e-5 cm²/s. Diffusion cannot be
faked, so a positive verdict stands on its own. That alone settles the question the
dataset table got wrong, since 1150 K is twice the nominal 575 K.

The three "solid throughout" verdicts should not be believed, and the giveaway is
in the numbers. NaNO3's cation displacement moves from 0.24 to 0.32 neighbour
spacings across 450 K of heating, and CsNO3's from 0.28 to 0.39. Nothing real is
that indifferent to being heated by 450 K. The cause is the scan's own settings:
3 ps of equilibration under Langevin friction of 0.01/fs, started from whatever
configuration the dataset left behind. That friction is heavy enough to damp the
motion being measured, and 3 ps will not melt an ordered configuration at any
temperature. So those three are "this scan could not melt them", not "they do not
melt".

Re-running the negatives properly means tens of picoseconds of equilibration,
friction lower by about an order of magnitude, and a disordered starting
configuration obtained by melting well above the suspected point and cooling into
place. The caveat is recorded in `melt_scan`'s own docstring so the next reader
does not take a "solid" at face value.

## What has to happen next, in order

1. **Melt scan per salt.** Find where each of the four is molten in this model.
   First pass done, one of four usable; see the melt-scan section above.
2. **Re-run the reference trajectories** at verified-molten temperatures, long
   enough to reach the diffusive regime, with the realised temperature recorded.
   100 ps was not long enough even for the salts that were liquid. Every one of
   these must come back with `diffusive: true` before its numbers are used.
3. **Regenerate the training sets** at those temperatures. This matters more than
   it looks: the current `data/full/` sets were generated with Langevin at the
   nominal temperatures, so the LiNO3 training data is sampled from a solid. A
   potential trained on frozen configurations cannot describe a melt.
4. **Then** the full NequIP run, `nequip-compile`, MLIP MD per salt, and the
   comparison this project was built to make.

Step 4 is the point of the project and it is the last step, not the next one.

## Known issues still open

- `data/full/NaNO3_T630_np108.extxyz` is the contaminated set (energy drift
  -5.3%, partially frozen) superseded by the 700 K regeneration. It is still on
  disk. `data/full/` is gitignored, so this is a local-only cleanup.
- `runs_md/ref_*.traj` are all four invalid per the table above. Kept for now as
  the evidence behind it; they should not be fed to anything.
- The surrogate's ionic radii have never been calibrated against experimental
  molten-salt densities or RDF first-peak positions, which its own docstring
  flags as needed "before any results mean much". That is still true and is the
  root of the melting-point problem.
