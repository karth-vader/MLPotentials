# Project plan — MLIP for alkali nitrate ion transport

Written Day 1. This is my working scope doc, expect it to change as I go.

## The question

Alkali nitrate melts (LiNO3, NaNO3, KNO3, CsNO3, and mixed cation versions) are a
clean-ish model electrolyte. Classical MD studies report that the cation transference
number goes *up* as you go from Li+ to Cs+ — the small, strongly-coordinated Li+ ends up
carrying less of the current than you'd naively expect, and the big weakly-coordinated
Cs+ carries more. The usual hand-wave is that Li+ drags its nitrate solvation shell
around (vehicular / strongly correlated motion) while Cs+ hops more freely.

What I want to check: if I train an E(3)-equivariant MLIP on DFT reference data for these
systems, does MD with that potential reproduce the same Li -> Cs trend, *without* anyone
tuning a force field to make it happen? If yes, that's a decent demonstration that the
MLIP is capturing the right physics. If no, that's also interesting and I need to
understand why (bad sampling, too-small cells, DFT functional, cutoff too short...).

Then the second half of the project is performance engineering, which is honestly the
part I care about most for interviews: `torch.compile` on a single GPU (understand the
TorchDynamo/TorchInductor speedup, hunt graph breaks), then multi-GPU scaling.

## Success criteria

Rough, will tighten later:

1. Trained potential with force MAE in a "usable for MD" range (target ~tens of meV/Å,
   need to look up what's actually reported for molten salts).
2. Stable NVT MD run for each single-cation system, long enough to get a diffusion
   coefficient with error bars.
3. Transference numbers (or at least self-diffusion ratios / Onsager coefficients)
   computed for Li/Na/K/Cs and the trend compared against the classical-MD literature
   values.
4. Documented `torch.compile` benchmark: baseline vs compiled, where the time goes,
   what broke the graph and what I did about it.
5. (stretch) multi-GPU scaling numbers, or a written plan if I don't get cluster time.

## Phases

- **Phase 0** — PyTorch sanity check. I'm comfortable with PyTorch so this is light:
  confirm torch works, check MPS on the laptop, confirm CUDA on whatever GPU box I get.
  Mostly a placeholder so Day 1 has something concrete.
- **Phase 1** — Learn NequIP on a toy dataset. Follow the mir-group Colab tutorial as a
  reference but implement it *in this repo* (config in `configs/`, a small script or
  notebook that runs train + evaluate). Goal is to understand the config schema, the
  data format, and the train loop before pointing it at my real system.
- **Phase 2** — Real system. Get/generate alkali nitrate training data, train, run MD,
  compute transport properties, compare to the known trend. This is the bulk of the work.
- **Phase 3** — `torch.compile` benchmarking. Baseline the compiled model, read the
  Dynamo/Inductor logs, document graph breaks and speedups.
- **Phase 4** — Multi-GPU scaling. Only when I actually have multi-GPU access. Do not
  fake numbers here — if no cluster, this becomes a "how I would do it" doc.

## Open questions / decisions not made yet

- **NequIP vs Allegro.** NequIP is message-passing (non-local, fewer params, can be
  slower to scale). Allegro is strictly local (better parallelism, the multi-GPU story is
  nicer). Leaning Allegro for the perf half of the project, but might do Phase 1 with
  plain NequIP because the tutorial is NequIP. Decide by end of Phase 1.
- **Where does training data come from?** Options:
  1. Generate from scratch with AIMD (VASP/QE/CP2K) on small melt cells. Most correct,
     most expensive, need HPC allocation and it eats most of the week.
  2. Find a published dataset. There's molten-salt MLIP work out there (chloride melts
     especially); need to check if anyone published nitrate melt DFT data I can reuse.
  3. Bootstrap: classical MD to generate configs, single-point DFT on a subset for
     labels, active learning to fill gaps. Middle cost.
  Realistically for a one-week project I probably do (2) if it exists, else a small (1)
  with aggressive cell-size / trajectory-length compromises and I'm upfront about that
  being a limitation.
- **NO3- is molecular.** Rigid-ish planar anion with internal modes. Need enough DFT
  data covering the intramolecular N-O stretch/bend or MD will go unstable. Watch this.
- **Cell sizes.** Transport properties are finite-size sensitive (Yeh-Hummer
  correction for diffusion). Note this now so I don't forget when interpreting results.
- **Hardware.** Laptop is Apple Silicon, no CUDA. Local = data prep + tiny debug runs
  (CPU/MPS). Real training + all benchmarking needs a Linux CUDA box. Lining that up is
  a blocker for Phase 2 onward. torch.compile inductor GPU path also only meaningful on
  CUDA.
- Units: NequIP is unit-agnostic, I need to pick eV / Å / and be consistent everywhere,
  including the transport post-processing.

## Rough weekly schedule

- Day 1 — repo, env, this doc. (done)
- Day 2 — data: source or generate, explore, sanity-check.
- Day 3 — first NequIP config, toy training run, debug the pipeline.
- Day 4 — full training run, evaluate vs transport trend, write up results.
- Day 5 — `torch.compile` benchmarking + graph-break investigation.
- Day 6 — cleanup, docstrings, tests, expand README with real findings.
- Day 7 (stretch) — multi-GPU scaling notes, or a "next steps" doc.

Not committing hard to this. If data generation blows up on Day 2 the whole thing shifts.

## References to pull in later

- mir-group NequIP paper + repo, Allegro paper
- molten salt MLIP papers (chloride melts as the closest precedent)
- classical MD transference-number results for alkali nitrates (need to find the specific
  papers with the Li->Cs trend and cite them)
- Yeh-Hummer finite-size diffusion correction
- PyTorch `torch.compile` / TorchDynamo / TorchInductor docs

TODO: turn this list into an actual annotated bibliography in docs/ once I've read them.
