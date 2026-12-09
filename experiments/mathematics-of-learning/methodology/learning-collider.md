# Learning Collider: statistical ensembles of learning dynamics

**Status:** The [crossed lookup confirmation](../../lookup-order-confirmation/RESULT.md)
reproduced large order effects, not the sign reversal. Its single-B70
bridge also reduced the size of the effect. The [positive-anchor replay](../../lookup-order-confirmation/POSITIVE-ANCHOR.md)
recreated both endpoints exactly. The [reciprocal schedule
test](../../lookup-order-confirmation/SCHEDULE-BRIDGE.md) found a local
reversal on the same 113→127 swap with both familiar controls intact.
The [whole-batch chronology
test](../../lookup-order-confirmation/CHRONOLOGY-RESULT.md) moved novel
scores in opposite directions without changing batch membership.
The [flat-rate control](../../lookup-order-confirmation/FLAT-LR-RESULT.md)
preserved the effect and reversed its sign at the same start. Different
scheduled rates for moved batches are not necessary. The [reciprocal halfway switch](../../lookup-order-confirmation/MIDPOINT-RESULT.md)
finished near each first-half control. The [prospective early-choice
screen](../../lookup-order-confirmation/EARLY-CHOICE-RESULT.md) reproduced
opposite effects on new starts under the same flat-rate contrast. The
full-grammar margin missed its gate: lower checkpoint displacement
had zero regret versus seven novel pairs for margin on the three
informative starts. The [independent-shuffle confirmation](../../lookup-order-confirmation/DISPLACEMENT-RESULT.md)
reversed that promise: the cheapest comparator lost 63 pairs on
both exact panels and picked just one of four winners. Close this
early-selection branch, not the demonstrated chronology effect.
Do not promote whichever norm looks best after scoring. Prefer
an independently specified training intervention over another
proxy search. These results do not promote the original population
screen or justify an architecture change. The modular-addition
recipe remains closed in its tested regime.

The [local A→B/B→A control](../../lookup-local-order/README.md)
held both batches fixed and reproduced score differences beyond exact
repeat noise in two histories from one start. Its fixed-gradient
AdamW approximation got the direction of one behavioral change wrong
despite high weight-space cosine. This qualifies a local detector,
not a predictor of acquisition. The native children used fresh moments;
historical moment carry-over was not tested.

The [four retained stable-key trajectories](../../lookup-stable-key/REFERENCE-SPECIMENS.md) provide matched starts, exposure-aligned snapshots, and partial versus reliable transfer for future sensor checks. They are a reference set, not independent validation of a predictor.

## Question

Can populations of independently trained small networks reveal reproducible acquisition regimes or internal signatures that single trajectories obscure? The strongest result would predict **when a new model acquires a specific capability**, or identify a training intervention that moves that distribution at matched cost. A null result can favor the simpler explanation: exposure, ordinary training loss, or conventional scaling already predicts as well.

Borrow the experimental discipline, not the physical mechanism, from particle physics: define the conditions, repeat independent events, calibrate the detectors on known outcomes, compare distributions to competing explanations, and confirm on independently generated events. Here one complete independently initialized and trained model is one event. A checkpoint is a repeated observation of that event, not another independent model.

## First candidate: learning path dependence in lookup

1. **Confirm the crossed pilot.** The ROCm pilot showed the order effect
   going in opposite directions across two starts at equal corpus and
   budgets. Fresh prompts checked the readout, not independent training
   replication. The confirmation crosses four new initializations and two
   new orders, with exact public inputs, audited optimizer batches, fixed
   save intervals and same-cell runtime replay. Apply the
   [frozen gate](../../lookup-order-confirmation/README.md#frozen-decision-rule).
2. **Separate membership from chronology.** If the reversal reproduces,
   permute identical audited batches without changing their contents,
   multiplicity or internal row order. Keep warmup batches fixed. Hold
   learning rates constant for a local mechanism probe and report the
   scheduled-LR chronology effect separately. Match start weights,
   moments, state counters, applied targets and holdouts. If chronology
   suffices, that does not make membership irrelevant; a negative
   chronology result does not establish that membership is causal.
3. **Measure before scaling the population.** Start with one candidate:
   early alignment of the capability gradient and actual optimizer
   displacement, averaged over a fixed window on a separate calibration
   pool. Test incremental prediction beyond step, applied targets,
   ordinary loss, gradient and update norms, and calibration-probe loss
   or margin. Predict later strict-pair score or sustained generalization;
   reserve whole starts and schedules, not checkpoints within a run.
   Use separate discovery and confirmation populations. A bounded 32–64
   native trajectories may be worthwhile if the assay repeats. If using
   B70 and ROCm, bridge with duplicate cells and block by backend. Never
   assign treatments by backend.

The first eligible mechanism probe is same-state native AB/BA: clone
weights, moments, step counters and random state, and apply the same two
batches in opposite order. Measure signed change in a prespecified
correct-versus-foil margin, not only weight distance. For smooth plain
SGD with common small step size η, the parameter difference AB minus BA
starts at η²(H_B g_A − H_A g_B), with g and H evaluated at the common
start. This is not an AdamW explanation. Even with frozen gradients,
Adam's first moments differ by (1−β₁)²(g_B−g_A), and second moments
have the analogous identity for squared gradients. Native recomputation,
frozen-gradient AdamW, equal-step SGD and shams help distinguish local
curvature, optimizer history and timing. Call a signal causal only after
a matched intervention changes behavior and the result repeats.

Separate free emission from ranking among displayed answers.
[MOL-02](../mol-02/reciprocal-query-coverage/README.md#can-the-novel-answer-beat-familiar-completions)
showed that adding familiar out-of-context candidates reduced strict
ranking from 93/96 to 3/96 (repeat) and 95/96 to 0/96 (second query).
Greedy decoding alone is insufficient to explain this gap. Keep wording,
operand-tag, capacity and modular addition closed in their tested
regimes; failed controls are not universal capacity limits.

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
