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
