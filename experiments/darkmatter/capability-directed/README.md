# Capability-directed training for DarkMatter 1.0

DarkMatter 1.0 should follow instructions in chat, carry state across turns,
and use tools reliably. This program uses small local runs to decide what
data, objectives, memory, and tool interfaces earn a place in the proposed
30–60 day training run.

Start with the [findings tables](results/README.md). They cover the completed
runs, their controls, and the limits of each result. The [typed-decision
recipe](typed-decision-rocm/README.md) reproduces the most developed simulator
pilot through Model Lab. The [10M base-mix pilot](base-mix-10m/README.md)
compares fixed to checkpoint-directed sampling using plain next-token
training, with [held-out curves](base-mix-10m/RESULTS.md) and no RL.
The [Python semantics study](python-semantics/README.md) asks whether
teacher-free Corpus enrichment improves executable transfer in base training.

Use the [scale decisions](scale-decisions.md) to see which ideas are ready to keep, need a bounded test, or should stay out of the larger recipe.

## What we need to learn before the full run

| Decision | What the pilots have covered | What still needs a matched test |
| --- | --- | --- |
| **How to select training data** | In the [10M pilot](base-mix-10m/RESULTS.md), adaptive reweighting did not improve meaningful held-out transfer. The sampler emphasized eligibility even though the parent already fit seen examples. | At the same budget and parent, compare repeating eligible examples with fresh coverage of the same rule. Separate fit, new forms, and new compositions. Revisit adaptive selection when a probe distinguishes these failure modes. |
| **What to feed the model** | The source-access and feedback pilots measured teacher execution and output errors. They yielded no paired revised student traces from the local teacher. | Compare raw prose, compiled observations, compiled mechanisms, and mechanisms with verified execution feedback on the same source worlds. Evaluate combinations, interventions, and counterfactuals in unseen families. |
| **What the objective teaches** | Whole-transcript, assistant-only, and label-only pilots exposed failures to learn actions or generalize. The small two-choice control learned under a lower learning rate with focused state. | Compare ordinary next-token learning and assistant-only supervision on matched conversations. Compare verified action labels with whole-policy generation, and test learning gain, retention, and generation or action cost at matched budgets. |
| **Where Engram helps** | A dense versus lexical Engram ROCm pilot measured recall, retrieval, and override with the hybrid enabled and bypassed. The capability panel stayed near floor. | Use a panel the controls can learn. Separate frequent and rare recall, novel associations, composition, and context overrides. Add a parameter-matched dense arm and distinguish training-time benefit from same-checkpoint inference contribution. |
| **How to represent state and choose tools** | All three capacity-only seeds passed with warmup. The [reserve diagnostics](results/archive/reserve-diagnostics.md) are closed; they tested one weights-only setup, not base-training efficiency. | Compare fixed structured interfaces, tool-assisted, and readable-world conditions where relevant. Use deterministic controls and measure actual execution, schema validity, abstention, and recovery. |
| **When to increase scale** | CPU and ROCm smoke checks validated the workflow. The first capability screens used single seeds; selected capacity comparisons have paired results. | Confirm a useful effect over paired seeds and a second domain and scale. Measure throughput, learning per token and GPU-hour, peak memory, and data and teacher costs before sizing a longer run. |

Reusable capability panels should cover language and context, knowledge,
reasoning, math and computation, causality, planning, uncertainty, chat, and
tool use. Use those labels to describe what a panel measures. Attribute
changes to the backbone, Engram, or an external tool through matched
interventions.

For raw and compiled data, use the [Corpus work area](https://github.com/supernovae/model-lab/issues/459)
and [relational knowledge recipe](../../../examples/relational-knowledge-microlab/README.md).
Pin source and compiler revisions, view and mixture digests, tokenizer,
prepared manifests, and target masks. Keep final-task scores outside the
[adaptive controller](https://github.com/supernovae/model-lab/issues/810).

Use the [Engram dashboard](https://github.com/supernovae/model-lab/blob/main/docs/engram.md)
to record supported coverage, use, gating, footprint, and latency. Record
missing metrics explicitly, including occupancy, collisions, cache events,
and reads or writes when unavailable. Measure cache reuse and fact recall
separately. [Expanded telemetry and evidence export](https://github.com/supernovae/model-lab/issues/811)

## Run the experiments

- **Check a fresh install.** Copy the [synthetic CPU declarations](../../../examples/synthetic-cpu)
  into a work directory and set `KLAB_WORK_DIR` to its state directory.
  Run `klab tokenizer train tokenizer-config.json` and derive the baseline with
  `klab config derive run.json --set model.max_seq_len=256 --output baseline.yaml`.
  Run `klab try "$RECIPE/engram-smoke.yaml" --vs baseline.yaml --config no-probes`,
  where `RECIPE` points to this directory. Score both named generations with
  `klab eval RUN_ID --runs-dir "$KLAB_WORK_DIR/lab/runs" --checkpoint GENERATION --backend cpu --answers "$RECIPE/development-smoke.json"`.
  Add `--engram-off` to score the same hybrid generation with lexical Engram
  bypassed. The Evaluation tab groups observations by panel digest.
- **Rehearse teacher collection and student tuning.** Use the
  [small Model Lab policy recipe](https://github.com/supernovae/model-lab/tree/main/examples/policy-synthesis)
  and the [Workshop source-access protocol](../post-training/policy-synthesis/README.md).
  Pin the teacher, decoding format, layouts, parent, and budgets. Confirm that
  both arms have usable traces before training. Score policy validity and
  executable behavior separately.
- **Train action choices.** Use the [typed-decision ROCm recipe](typed-decision-rocm/README.md)
  for the scripted-policy bootstrap and continuations. Keep choice scores
  separate from successful closed-loop episodes. The findings table identifies
  the next controls for widening the action set.

On a local ROCm host, run `klab runtime env doctor "$ROCM_RUNTIME" --json`
and pass `--backend rocm --runtime "$ROCM_RUNTIME"` to accelerator commands.
Use `klab inspect` and measured throughput to size the run.

## Two budgets, two comparisons

- **Base training:** Use a shared initialization, architecture, tokenizer and
  compute allocation. Compare ordinary text with mechanism-derived examples
  and counterexamples from the same worlds, keeping a common language replay
  mix. Score transfer to unseen rule families, retention on the shared
  language panel, and capability per training token and GPU-hour. A small
  learnable domain is a control, not a substitute for a larger-scale check.
  At larger checkpoints, score against a frozen external reference such as
  OLMicro on exactly the same panels. Report the remaining capability gap at
  each affordable budget, not whether DarkMatter matches the reference's
  training recipe or inherits its capabilities. Start the adaptive-data pilot
  with two branches sharing the same candidate pool and budget: fixed mix
  versus a mix adjusted using development-only failure rates. Give both the
  same replay allocation. Measure whether the adaptive branch reaches a
  transfer threshold earlier on families that never guide sampling.
- **Post-training:** Start from the same instruction checkpoint. Compare
  ordinary supervised examples with verified policy and revision traces at
  matched supervised exposure, then apply the same RL recipe to both.
  Measure before RL and along both learning curves on fresh workflows.
  Compare interactions and total cost (including teacher and verification)
  at the same held-out reliability. Keep executable-policy performance
  separate from student behavior. See the
  [policy-synthesis track](../post-training/policy-synthesis/README.md).

Advance each promising intervention independently. A failed weights-only
microtask does not block testing a better data source or an executable tool,
and a post-training saving does not establish a shorter base-training run.

## When a result earns more compute

1. Start near 1M parameters for workflow and fit checks. Confirm promising
   effects near 10M on one local accelerator. Use up to 2 GPU-hours per arm
   and seed as a planning allocation for these pilots. Consider 50M and
   then 100–150M only after that evidence. Use up to 8 GPU-hours per arm and
   seed as a planning allocation at 50M. Size larger allocations from
   measured throughput and memory.
2. Match initialization, seed, tokenizer, split, optimizer, decoding,
   supervised targets, and compute where practical. Record any differences.
   Keep consumed tokens and supervised targets separate. Record updates,
   estimated FLOPs and method, elapsed time, GPU-hours, memory, joules where
   measured, and teacher tokens and cost.
3. Verify and pin initialization, mid-training and base endpoints,
   post-training parents and endpoints, and the generation selected for
   final evaluation. Keep run IDs, parent and snapshot digests, Lab and
   Workshop revisions, data and panel digests, and costs with each score.
4. Use disjoint development and final families. Before confirmation,
   declare the minimum useful gain, tolerable retention loss, and cost
   ceiling. Confirm over at least three paired seeds, report confidence
   intervals, and repeat in a second domain and at a second scale. Open
   the final suite once for the selected checkpoint and matched controls.

Update the [findings tables](results/README.md) after each iteration. Preserve
failures and inconclusive results alongside the measurements that drive the
next choice. Keep simulation results, weights-only transfer, and outcomes
with external tools as separate entries.
