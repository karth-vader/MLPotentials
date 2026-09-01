# Day 3 — first NequIP config + toy training run

Goal: get the NequIP pipeline running end to end on a small subset and shake out
the config. Not chasing accuracy.

## Result

Runs clean. 10 epochs on the 4-salt toy set (~480 frames, 216 atoms), CPU,
**~57 s total**. Test metrics (best checkpoint):

| metric | value |
|---|---|
| forces MAE | **35.6 meV/Å** |
| forces RMSE | 45.8 meV/Å |
| energy MAE | 1.3 meV/atom |

Loss curve: [`docs/figures/toy_training.png`](figures/toy_training.png),
raw metrics: [`docs/figures/toy_metrics.csv`](figures/toy_metrics.csv).

35 meV/Å after a 10-epoch toy run (2 layers, 16 features, l_max=1) is already in
"probably OK for MD" range. There's a clear train/val gap (few hundred configs,
tiny model) — expected, not chasing it here. Real config on Day 4.

## Config

[`configs/nequip_toy.yaml`](../configs/nequip_toy.yaml). NequIP 0.19.1, Hydra +
Lightning. `NequIPGNNModel`, `r_max = 6.0 Å` (covers the melt first shell + into
the second), `EnergyForceLoss` with `forces` weighted 10x energy.

Run it:

```bash
python -m mlpot.data.subsample data/raw/*NO3_*.extxyz --n 120 \
    --out data/processed --combine toy_all
nequip-train -cn nequip_toy --config-dir configs   # from the repo root
```

## Bugs hit and fixed (the actual Day 3 work)

1. **`chemical_symbols` in `ChemicalSpeciesToAtomTypeMapper` is deprecated** and
   raises even though it's still in the signature. Switched to `model_type_names`
   + `chemical_species_to_atom_type_map: ${list_to_identity_dict:...}`.
2. **Relative data paths broke** — Hydra chdirs into the run output dir before the
   datamodule resolves paths, so `data/raw/...` -> FileNotFoundError. Fixed with
   `data_root: ${hydra:runtime.cwd}/data/processed` and running from the repo root.
3. **`split_dataset` splits the whole file** — train+val+test counts must sum to
   the dataset length (it's a `random_split`). Can't just ask for 60/20/20 of a
   600-frame file. Added `mlpot.data.subsample` to write small `toy_*.extxyz`
   slices, then split fractionally (0.7/0.15/0.15).
4. **`EMALightningModule` only accepts one training dataset.** Passing the 4 salt
   files as 4 `split_dataset` entries -> `AssertionError('currently only support
   one training dataset')`. Concatenated them into `toy_all.extxyz`
   (`subsample --combine`).

## Notes for Day 4

- Lightning logs `GPU available: True (mps)` but the config forces
  `accelerator: cpu`. Try MPS — e3nn ops may or may not be implemented there.
  The real run goes on the CUDA box regardless.
- Data stats look reasonable: `per_type_num_neighbors_mean` Li 27 -> Cs 15
  (bigger cation, fewer close neighbors — consistent with the RDF trend).
- No LR schedule, no early stopping, EMA on by default. Add a scheduler +
  `max_epochs` in the hundreds for the real run.
- `nequip-compile` the checkpoint to get an ASE-usable model for the MD step.
