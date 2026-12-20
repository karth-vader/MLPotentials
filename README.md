# MLPotentials — MLIP for ion transport in alkali nitrate melts

Training an E(3)-equivariant machine-learned interatomic potential (NequIP / Allegro,
[mir-group](https://github.com/mir-group)) for alkali nitrate electrolytes
(Li+, Na+, K+, Cs+ with NO3-), and checking whether it reproduces the known
transport trend where the cation transference number rises going Li -> Cs.

Status: **Day 4, in progress.** The toy pipeline runs end to end (dataset generation ->
NequIP training -> MD -> transport analysis). No production training run yet, and the
training labels still come from the classical surrogate described under [Data](#data)
rather than DFT, so what is being tested right now is whether the MLIP reproduces the
*surrogate's* Li -> Cs trend. Current state, including what is mid-run and a known NaNO3
freezing issue, is in [docs/STATUS.md](docs/STATUS.md).

## Why

Classical MD gets this trend but leans on hand-tuned force fields. Question I want to
answer: does an MLIP trained on DFT reference data recover the same trend without that
tuning, and what does it cost to run? After that, benchmark inference/training speed with
`torch.compile` on one GPU, then look at multi-GPU scaling.

See [docs/project_plan.md](docs/project_plan.md) for the full scoping.

## Layout

```
data/        raw + processed training data (gitignored, regen instructions in project_plan)
configs/     NequIP / Allegro training configs
src/         dataset prep, analysis, transport-property calculations
notebooks/   exploration, sanity checks, plots
docs/        project plan, notes, results writeups
```

## Setup

Draft conda env in [`environment.yml`](environment.yml) — not pinned yet, expect churn.

```bash
mamba env create -f environment.yml
mamba activate mlpot
```

TODO: pin versions once a training run actually goes end to end.

## Data

No DFT/cluster this week, so training labels come from a **classical Tosi-Fumi /
BMH surrogate** ([`src/mlpot/potentials/tosifumi.py`](src/mlpot/potentials/tosifumi.py)).
The question becomes "does the MLIP reproduce the *surrogate's* Li->Cs trend",
with the surrogate swappable for DFT later. Details + caveats in
[docs/day2_data.md](docs/day2_data.md).

Regenerate the toy set:

```bash
python -m mlpot.data.make_dataset --salts LiNO3 NaNO3 KNO3 CsNO3 \
    --n-pairs 108 --equil 3000 --prod 12000 --stride 20 --out data/raw
```

## Progress log

- **Day 1** — repo scaffold, `.gitignore`, environment draft, project plan doc.
- **Day 2** — Tosi-Fumi surrogate potential (united-atom nitrate, FD-checked),
  melt-cell builder, Langevin dataset generation. Toy set: 4 salts x 600 frames.
  RDFs show the cation-NO3 first-peak size trend; slow energy drift noted as a
  known issue for the real run. `mlpot` env built (macOS OpenMP workaround).
- **Day 3** — first NequIP config ([`configs/nequip_toy.yaml`](configs/nequip_toy.yaml)),
  toy training run works end to end (10 epochs, ~57 s CPU, test forces MAE
  ~36 meV/Å). Four config bugs found and fixed — see
  [docs/day3_first_training.md](docs/day3_first_training.md). `mlpot` now
  `pip install -e .`; added `mlpot.data.subsample` and `mlpot.analysis.plot_training`.
- **Day 4 (in progress)** — MD driver (`mlpot.md.run_md`), transport analysis
  (`mlpot.analysis.transport`: MSD per species, diffusion from the MSD slope),
  `configs/nequip_full.yaml` (reduced CPU run) and `configs/nequip_prod.yaml` (GPU box).
  Found that the `data/full/` NaNO3 set generated at 630 K partially froze mid-trajectory
  (energy drift -5.3%): the rigid-ion model's freezing point is not the experimental one, so
  that salt is being regenerated at 700 K. Li, K and Cs drift under 1.3% and are fine.
