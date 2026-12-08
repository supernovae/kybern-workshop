# Learning Collider: statistical ensembles of learning dynamics

**Status:** Methodology candidate. No new run is scheduled by this proposal, and it does not replace the active work in [STATUS.md](../STATUS.md). The experiment belongs to the [Mathematics of Learning program](../README.md); use its [experiment card](../EXPERIMENT-CARD.md) before execution.

## Question

Can populations of independently trained small networks reveal reproducible acquisition regimes or internal signatures that single trajectories obscure? The strongest result would predict **when a new model acquires a specific capability**, or identify a training intervention that moves that distribution at matched cost. A null result can favor the simpler explanation: exposure, ordinary training loss, or conventional scaling already predicts as well.

Borrow the experimental discipline, not the physical mechanism, from particle physics: define the conditions, repeat independent events, calibrate the detectors on known outcomes, compare distributions to competing explanations, and confirm on independently generated events. Here one complete independently initialized and trained model is one event. A checkpoint is a repeated observation of that event, not another independent model.

## First candidate experiment

1. **Qualify one controlled task natively.** Start with held-out modular addition, using an exact modular arithmetic oracle and a known learnable small-transformer regime. Pin the modulus, split, representation, optimizer, budget and reference recipe. Use the oracle, untrained model, and a frequency-matched shortcut or shuffled-label negative control to calibrate the scoring. The positive control must reach a prespecified held-out threshold while preserving seen-task accuracy; otherwise repair or replace the assay before collecting a population. The earlier Workshop assays that only fit seen inputs are not qualified positives.
2. **Run a small native population first.** After qualification, start with roughly eight independent initializations at one fixed setting. Keep data and batches fixed to isolate initialization; use separately addressed random streams for initialization, data order and model stochasticity. Pin harvest times, a fixed early prediction cutoff, the exact acquisition threshold and sustained-pass rule. Report failures to acquire within budget as right-censored and crossings between saves as interval-censored. Eight runs calibrate variance and feasibility; they do not identify a universal law. Scale only after estimating how many independent trajectories can resolve a decision-relevant effect.
3. **Predeclare a single candidate prediction and test it prospectively.** For modular addition, one candidate is whether early task-aligned Fourier energy in the model's output function predicts targets to sustained held-out accuracy better than step, exposure, training loss and simple norm baselines. Measure the diagnostic on training-side or separate calibration inputs, not the endpoint's held-out answers. Freeze the feature, prediction rule and cutoff after discovery; test once on fresh whole trajectories, with no seed or checkpoint shared between discovery and confirmation. In a later phase, confirm on an independent task split or a controlled architecture/data change before transferring to DarkMatter. A plot or prediction from within-run interpolation is not confirmation.

Only after the assay and readout qualify should the program vary architecture, information structure or exposure one factor at a time. Pair seeds across treatments where useful, report paired effects, and retain the true number of independent seeds and task instances. If a signature predicts a held-out outcome but a targeted intervention and its matched sham behave alike, treat it as predictive, not causal.

## Calibrate the detectors

| Readout | What to distinguish |
| --- | --- |
| Acquisition | Targets and wall time to a sustained pass; show both the fraction acquired by budget and variation over seeds. |
| Memorization | Exact known-fact recall and retention after interference; compare with frequency-matched arbitrary labels. |
| Binding | Same values reassigned to new keys; change the relevant binding and retain the distractor under a sham edit. |
| Abstraction | One rule on held-out values, wording or domains; isolate each shift before crossing them. |
| Composition | Each atomic decision alone and in shared context, then the whole held-out joint truth table. |
| Expression | Exact unconstrained output separately from choosing or ranking a displayed answer. |

The first pilot need not exercise all rows. At fixed checkpoints, prefer compact behavioral and intervention scores, train/holdout exposure and overlap counts, task-conditioned spectra or effective rank, gradient norms/alignment, realized update norms and optimizer moment summaries, and memory occupancy/interference only where applicable. Keep run and recipe identities, runtime and seeds, checkpoint hashes, time and memory costs, and a small predeclared set of checkpoint tensors needed for verification or intervention. Do not retain every full state by default.

Analyze repeated measures at the trajectory level. Bootstrap or randomize at the level of independent seeds or task instances, preserve matched pairs, and report uncertainty and censored runs. Adjust for the prespecified family of tests (for example, Holm for a small confirmatory family); label wider search exploratory. Check function-preserving neuron permutations, applicable basis rotations or scalings, and shuffled-label/seed nulls before interpreting geometry. Prefer function-space or appropriately invariant measures, and verify that a geometric feature adds out-of-sample predictive value beyond step, loss and norm. A failed or underpowered result does not establish absence of structure.

## Vectorization is an engineering hypothesis

Native individual Model Lab runs are the reference. On the same host and identical inputs, a small prototype can stack homogeneous model parameters and buffers on a leading model dimension and use existing [PyTorch functional transforms](https://docs.pytorch.org/docs/stable/func.html): `stack_module_state`, `functional_call`, `grad` and `vmap`. Do not average gradients across members or share updated parameters, buffers, optimizer moments, step counters, clipping or stopping decisions. Keep all random streams distinct unless explicitly matching them for parity or an intervention. If the transform cannot express the required random streams, supply independently generated random inputs explicitly, or keep native execution.

Verify fixed-seed member-by-member parity against native initialization, logits and loss, per-member gradients, optimizer moments, realized updates and held-out scores. Predeclare tolerances per precision; test single-step and short trajectory parity, and change only one member's inputs or gradient to check that other lanes are unaffected. Benchmark sequential and feasible native concurrent execution against the prototype at equal completed trajectories and eval cadence. Report cold and warm wall time, peak host/device memory, storage, and time to a verified receipt, including compilation, transfers and eval. No generic ensemble executor without a measured end-to-end bottleneck and a practical win with parity.

Workshop owns task generators, protocols and conclusions. Reuse Model Lab run records and evals; add reusable execution or instrumentation only when evidence justifies it. A million trajectories or observed states is a possible long-term scale, not a budget or deliverable; report the two counts separately. Promote only signals that change a concrete DarkMatter training choice, and record when conventional scaling is the better use of compute.

## Prior work and what it does not establish

- [Model Zoos (2209.14764)](https://arxiv.org/abs/2209.14764) provides model populations and many more checkpoint states than unique models. It motivates controlled populations, not counting states as independent.
- [Hyper-Representations (2410.05107)](https://arxiv.org/abs/2410.05107) learns representations of model weights. It motivates asking what population structure predicts, not assuming weight-space clusters reveal causes.
- [Saxe et al. (1312.6120)](https://arxiv.org/abs/1312.6120) analyzes deep linear learning dynamics and gives exact results under specific assumptions. Use them as a theory and detector sanity check, not a law for transformers.
- [Nanda et al. (2301.05217)](https://arxiv.org/abs/2301.05217) traces a Fourier-based mechanism and progress measures in modular-addition grokking. It gives a concrete early signature to test, not evidence that the signature survives independent populations or other tasks.
