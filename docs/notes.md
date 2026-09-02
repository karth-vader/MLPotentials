# Running notes / gotchas

Chronological. Dump debugging findings here so I don't rediscover them.

## Day 1

- Ran `phase0_env_check.py` against the miniforge **base** env (real env not built
  yet) and hit:
  `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
  initialized.` — two OpenMP runtimes linked in (numpy's + torch's), classic
  macOS conda thing. Crashes before printing anything.
  - Not going to chase it in base. The dedicated `mlpot` env from
    `environment.yml` should have a single consistent OpenMP. Re-test there.
  - If it still happens in `mlpot`: `export KMP_DUPLICATE_LIB_OK=TRUE` is the
    unsafe escape hatch, but better to fix the env (install torch + numpy from
    the same channel, don't mix pip/conda for those two).

- **Update:** it *does* still happen in the `mlpot` env. Tried to fix it
  properly by pulling torch from conda-forge instead of pip — but conda-forge
  (and the `pytorch` channel) only ship pytorch <= 1.13 for osx-arm64, and
  nequip needs torch >= 2. So the pip wheel is the only option on this laptop
  and the bundled libomp vs conda `llvm-openmp` clash is unavoidable here.
  - Resolution: set `KMP_DUPLICATE_LIB_OK=TRUE`. `src/mlpot/__init__.py` does
    this on import so anything going through the package is covered; scripts
    that don't import mlpot need it set in the shell.
  - Verified after the workaround: `torch 2.13.0`, `nequip 0.19.1`, MPS
    available. Good enough to proceed. The Linux GPU box won't have this issue.
  - Accepting the small "may produce wrong results" risk for local dev only —
    all quantitative runs get re-done on the GPU box.

## Day 2

- Random insertion + Born-Mayer repulsion -> first MD run heated to ~5500 K.
  Fix: `pre_relax` (capped steepest descent, move <= 0.08 A/step along F until
  fmax < 20 eV/A) then a 0.5 fs / friction=0.1 melt-in before the real NVT.
  NaNO3 toy run then held 624 +/- 43 K at 630 K. Good enough.
- `scipy.special.erfc` instead of `np.vectorize(math.erfc)` in the DSF Coulomb —
  the vectorize version was the whole cost of a step.
- Energy drift in the "production" frames (~0.9% over 600 frames, downward).
  System still annealing out of the random packing. Not fixing for the toy set;
  Day 4 real dataset needs longer equilibration or an NPT relax first, and to
  throw away more of the trajectory head. Noted in day2_data.md.
- extxyz is ~22 MB per 600-frame / 216-atom set. Fine (gitignored) but if the
  real set is 10x this, switch to the nequip lmdb path or ase .traj.

## Day 3

- `KMP_DUPLICATE_LIB_OK=TRUE` now set on the `mlpot` env itself via
  `conda env config vars set`, so `mamba run -n mlpot ...` picks it up without a
  prefix. The `os.environ.setdefault` in the code stays as belt-and-suspenders.
- NequIP 0.19 config gotchas, in order hit: deprecated `chemical_symbols`;
  Hydra chdir breaks relative data paths (anchor with `${hydra:runtime.cwd}`);
  `split_dataset` must cover the whole file; `EMALightningModule` = one train
  dataset only (concat salts). All four in day3_first_training.md.
- Toy run: 10 epochs, ~57 s CPU, test forces MAE 35.6 meV/A. Pipeline good.
- MPS: Lightning sees it but config forces CPU. Untested. TODO Day 4.

## Day 4

- Full dataset (equil 12000, 800 frames/salt): Li/K/Cs energy drift now
  <1.3%, good. But **NaNO3 at 630 K drifted -5.3%** (E/atom -1.652 -> -1.716),
  and it's in the *second half* of the run, T steady at 630 - i.e. the melt
  partially froze mid-trajectory. Na is only ~50 K above its experimental Tm and
  the rigid-ion model's melting point isn't the experimental one, so 630 K sits
  too close to the model's freezing point.
  - Fix: added `--temperature` override to make_dataset, regenerating NaNO3 at
    700 K. Same fix needed for the NaNO3 reference transport run.
  - General lesson: sampling T should be set relative to the *model's* phase
    behaviour, not experiment. Should RDF-check every salt for long-range order
    before trusting it as "liquid".
- NVE reference run: LiNO3 T drifted 575 -> 607 K over 100 ps (start config not
  perfectly equilibrated + 1 fs Verlet energy drift). Acceptable for a D trend;
  tighten with a longer NVT pre-leg / 0.5 fs on the prod box if it matters.
