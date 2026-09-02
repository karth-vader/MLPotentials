# Where things stand

_Updated mid-Day-4, 2026-09-01._

## Done and pushed

- **Day 1** — repo, env (`mlpot` conda env, macOS OpenMP workaround), project plan.
- **Day 2** — Tosi-Fumi surrogate potential (united-atom NO3, FD-checked), melt-cell
  builder, Langevin dataset generator, RDF/diagnostics. Toy set in `data/raw/`.
- **Day 3** — first NequIP config, toy training runs end to end (test forces MAE
  ~36 meV/A). Four config bugs found + fixed. `mlpot` is `pip install -e .`.
- **Day 4 (in progress)** — MD driver (`mlpot.md.run_md`), transport analysis
  (`mlpot.analysis.transport`), `configs/nequip_full.yaml` (reduced CPU run) and
  `configs/nequip_prod.yaml` (for a GPU box).

## In flight when we paused

Background jobs may still be running (or done) on the laptop:

1. **Reference transport MD** (`/tmp/ref_md.sh` -> `runs_md/ref_*.traj`) —
   Tosi-Fumi NVE, 100 ps/salt. LiNO3 done. NaNO3 was running **at 630 K but that
   run is contaminated** (see below) — discard `ref_NaNO3.traj`, redo at 700 K.
   KNO3, CsNO3 still to run.
2. **NaNO3 dataset regen at 700 K** -> `data/full/NaNO3_T700_np108.extxyz`.

Kill them if you want the CPU back:
```bash
pkill -f "mlpot.md.run_md"; pkill -f "mlpot.data.make_dataset"
```

## Known issue found on Day 4

`data/full/` was generated at the per-salt table temperatures. **NaNO3 at 630 K
partially froze mid-trajectory** (energy drift -5.3%, second half of the run,
T steady). The rigid-ion model's melting point != experiment and 630 K is too
close to the model's freezing point. Li/K/Cs drift < 1.3%, they're fine.

Fix in progress: `make_dataset.py --temperature 700` override for NaNO3, both for
the training set and the reference MD. Once `NaNO3_T700_np108.extxyz` exists,
`data/full/NaNO3_T630_np108.extxyz` should be deleted.

## Resume checklist (Day 4 continued)

1. Confirm/redo: `data/full/` has clean Li575, Na700, K660, Cs740 (each energy
   drift < ~1.5%, RDF shows no long-range order).
2. Redo reference MD for NaNO3 at 700 K; keep Li/K/Cs.
3. `python -m mlpot.data.subsample data/full/LiNO3_*.extxyz data/full/NaNO3_T700*.extxyz data/full/KNO3_*.extxyz data/full/CsNO3_*.extxyz --n 400 --out data/full --combine full_all`
4. Edit `configs/nequip_full.yaml` if the NaNO3 filename/T changed, then
   `nequip-train -cn nequip_full --config-dir configs` (from repo root, ~30 min CPU).
5. `nequip-compile runs/<run>/best.ckpt model_ase.nequip.pth --mode torchscript --device cpu --target ase`
6. `python -m mlpot.md.run_md <equilibrated start> --calc nequip --model model_ase.nequip.pth --temperature <T> --out runs_md/mlip_<salt>.traj` for each salt (shorter than the reference - CPU).
7. `python -m mlpot.analysis.transport runs_md/ref_*.traj --dt-fs 40 --out docs/figures/transport_ref.json`
   and same for `mlip_*`.
8. Compare t+ vs cation, ref vs MLIP. Write `docs/day4_results.md`.

## Then

- **Day 5** — `torch.compile` benchmarking (CPU Inductor is fine; GPU numbers on
  your box). Graph-break hunt, document the speedup mechanism.
- **Day 6** — cleanup, docstrings, tests, expand README with findings.
- **Day 7** — multi-GPU: design/next-steps doc unless you get a multi-GPU node.
