# MLPotentials — MLIP for ion transport in alkali nitrate melts

Training an E(3)-equivariant machine-learned interatomic potential (NequIP / Allegro,
[mir-group](https://github.com/mir-group)) for alkali nitrate electrolytes
(Li+, Na+, K+, Cs+ with NO3-), and checking whether it reproduces the known
transport trend where the cation transference number rises going Li -> Cs.

Status, 20 Dec 2026: **the pipeline runs end to end and the question is still open.**
Dataset generation, NequIP training, MD and transport analysis all work, and a toy
training run completes. There is no production training run, and the labels come from
the classical surrogate described under [Data](#data) rather than DFT, so the question
on the table is the weaker one of whether the MLIP reproduces the *surrogate's* trend.

**There is no transport result here, and nothing should be cited as one.** Checked on
20 Dec 2026, none of the four reference trajectories is in the diffusive regime: LiNO3
at 575 K is a frozen solid (MSD log-log slope 0.00, cations moving 0.70 Å in 100 ps),
and the other three are sub-diffusive and ran at 829 to 851 K rather than the 630 to
740 K in the table below, because production is NVE and the realised temperature was
never recorded. The surrogate's parameters were never calibrated, so it does not melt
where experiment does and the per-salt temperatures taken from experiment are the wrong
ones. Until the reference leg is re-run at verified-molten temperatures there is nothing
for a learned potential to be compared against. Full account, and the order the remaining
work has to happen in, in [docs/STATUS.md](docs/STATUS.md).

## Why

Classical MD gets this trend but leans on hand-tuned force fields. Question I want to
answer: does an MLIP trained on DFT reference data recover the same trend without that
tuning, and what does it cost to run? After that, benchmark inference/training speed with
`torch.compile` on one GPU, then look at multi-GPU scaling.

See [docs/project_plan.md](docs/project_plan.md) for the full scoping.

## Where this came from

This is the personal-project version of what I do at PNNL, where I compute potentials of mean
force for ion pairing in water with a machine learning potential, using umbrella sampling and
WHAM on a supercomputer. That work is about two ions in water. I wanted the version where the
ions are the solvent, because a molten salt has no spectator and everything is interacting with
everything.

**Graduate Machine Learning for Materials Science (CHEM 541/441)** is where the equivariant
model side comes from, and it is also where I learned to ask what a model costs rather than only
what it scores, which is why speed benchmarking is in the plan at all rather than bolted on at
the end.

**Physical Chemistry** is the reason the target is a transference number and not an energy.
Energies and forces are what a potential is trained on, and transport is what you actually want
from an electrolyte. Those are separated by an enormous amount of sampling, and whether a model
that is accurate on the first is usable for the second is the open question in this whole area.
I ran into the same gap on one molecule in
[ethanol-forcefield-comparison](https://github.com/karth-vader/ethanol-forcefield-comparison),
where force error ranked three models in a different order than the geometry they sampled. This
project is that question asked somewhere the answer would matter.

## What went wrong

Everything above the fold, and it is worth reading in order, because the failures here were all
of the same kind: the code ran, reported plausible numbers, and was measuring nothing.

1. **The README said Day 1 for three days** while the work was at Day 4. Trivial, and it is the
   reason I now treat the status line as part of the code.
2. **A NaNO3 dataset partially froze mid-trajectory**, with energy drifting -5.3%, because the
   rigid-ion model's freezing point is not the experimental one and I had taken the temperature
   from experiment.
3. **None of the four reference trajectories was ever liquid.** This is the real one. LiNO3 at a
   nominal 575 K is a frozen solid, with an MSD log-log slope of 0.00 and cations moving 0.70 Å
   in 100 ps, and the other three are sub-diffusive. Production was NVE and the realised
   temperature was never recorded, so three of them had drifted to 829 to 851 K and nothing said
   so. A diffusion coefficient was being fitted to all four regardless, because a straight line
   can be fitted to anything.
4. **The premelt path gives wrong answers** and now says so where someone would reach for it.

The common cause is that I was calibrating against experiment while simulating a model that does
not melt where experiment does. `mlpot.md.melt_scan` exists because of this, and it says LiNO3 is
molten at 1150 K in this model against a nominal 575 K. The analysis now reports the realised
temperature, the MSD slope and the net displacement, and refuses a diffusion coefficient that has
nothing behind it. All four reference runs fail that check.

## What I think comes out of this

If it works, the answer is a cost sheet rather than a discovery: here is what an equivariant
potential costs to train and run for a molten electrolyte, and here is whether it recovers a
transport trend that classical MD gets by hand-tuning. That is useful to someone deciding whether
to spend the compute, and it is a question I have not seen answered for nitrates specifically.

The honest state is that it cannot answer that yet, for a reason worth being blunt about. The
training labels come from a classical surrogate rather than DFT, so the strongest claim available
even on a good day is that the MLIP reproduces the surrogate's trend, which is a claim about
curve-fitting rather than about chemistry. Replacing the surrogate with DFT reference data is the
step that makes this a real project, and it needs cluster time I have not had.

Order of work: re-run the reference leg at verified-molten temperatures, then DFT labels, then
training, then transport, then speed. Nothing downstream means anything until the first one is
done, which is the lesson of the four failures above.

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
- **20 Dec 2026** — found that no reference trajectory is diffusive (table and
  explanation in [docs/STATUS.md](docs/STATUS.md)). `mlpot.analysis.transport` now
  reports the realised temperature, the MSD log-log slope and the net cation
  displacement, and warns when a fitted diffusion coefficient has nothing behind it;
  the reference runs all four fail that check. Added `mlpot.md.melt_scan` to find
  where each salt melts in *this* model rather than in experiment: LiNO3 is molten at
  1150 K against a nominal 575 K.
- **Day 4** — MD driver (`mlpot.md.run_md`), transport analysis
  (`mlpot.analysis.transport`: MSD per species, diffusion from the MSD slope),
  `configs/nequip_full.yaml` (reduced CPU run) and `configs/nequip_prod.yaml` (GPU box).
  Found that the `data/full/` NaNO3 set generated at 630 K partially froze mid-trajectory
  (energy drift -5.3%): the rigid-ion model's freezing point is not the experimental one, so
  that salt is being regenerated at 700 K. Li, K and Cs drift under 1.3% and are fine.
