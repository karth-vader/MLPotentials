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
