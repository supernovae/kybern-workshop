# Capability-directed training for DarkMatter 1.0

DarkMatter 1.0 should follow instructions in chat, track state across turns,
and use tools reliably. Start with small matched controls before choosing the
data, objectives, and memory configuration for a 30–60 day run. Recover and
pin DevMind 340M as a frozen historical comparison if its original checkpoint,
tokenizer and evaluation settings are available. The current [DevMind recipe](../../devmind/README.md)
does not supply that older checkpoint. Record it as unavailable until verified.
Use same-size, same-seed DarkMatter controls for treatment effects.

The [results index](results/README.md) follows the ROCm experiments from
policy rehearsal and Engram through typed decisions and action widening.
It links each run to its checkpoint scores or collection receipts.

## First run

Copy the Workshop synthetic recipe to a fresh work directory. Use an activated
Model Lab checkout with capability answer reporting from [Lab #809](https://github.com/supernovae/model-lab/pull/809).
Set `WORKSHOP` to the
Workshop checkout and run from a writable location outside both checkouts.

```sh
RECIPE="$WORKSHOP/experiments/darkmatter/capability-directed"
WORK="$KLAB_WORK_DIR/darkmatter-capability-smoke"
mkdir -p "$WORK"
cp "$WORKSHOP/examples/synthetic-cpu/"*.json "$WORK/"
cd "$WORK"
klab tokenizer train tokenizer-config.json
klab config derive run.json --set model.max_seq_len=256 --output baseline.yaml
klab inspect baseline.yaml
klab try "$RECIPE/engram-smoke.yaml" --vs baseline.yaml --config no-probes
klab report TRY_ID --json
```

Read each arm's run ID and explicit checkpoint generation from the try
report. Evaluate the same panel on both arms and on their step-zero
generations when retained. Run the dashboard against the same store.

```sh
klab eval RUN_ID --runs-dir "$KLAB_WORK_DIR/lab/runs" --checkpoint GENERATION \
  --backend cpu --answers "$RECIPE/development-smoke.json"
klab eval HYBRID_RUN_ID --runs-dir "$KLAB_WORK_DIR/lab/runs" --checkpoint GENERATION \
  --backend cpu --answers "$RECIPE/development-smoke.json" --engram-off
klab dashboard --runs-dir "$KLAB_WORK_DIR/lab/runs"
```

The Evaluation tab groups observations by panel digest. This tiny synthetic
run checks wiring. A single item per skill offers no basis for a capability
claim. The architecture contrast adds memory and changes parameter count.
Use a separately trained matched backbone and a same-checkpoint Engram
bypass to distinguish training adaptation from inference-time contribution.
See the [CPU smoke record](results/2026-11-30-cpu-smoke.md) and the
[WSL2 ROCm smoke record](results/2026-11-30-rocm-smoke.md) for the workflow
observations.

For the first evidence-bearing pilot, reuse the [small Model Lab policy
recipe](https://github.com/supernovae/model-lab/tree/main/examples/policy-synthesis)
and the [Workshop source-access protocol](../post-training/policy-synthesis/README.md).
Use the scripted teacher only for rehearsal. Pin a local teacher, an
instruction parent and independent task families for the substantive run.
Run the linked matched sweep at three seeds before attempting a larger model.
The [paper](https://arxiv.org/abs/2611.34656) studies agents synthesizing
executable policies from readable environments. The student-transfer
comparison tests a separate question about supervised learning.

On a local Ubuntu or WSL2 ROCm host, rehearse the small policy recipe with a
registered interpreter. From a working copy of that recipe, derive and
inspect the shared ~1M instruction parent before composing its matched
continuations. Keep the recipe's tokenizer and chat format.

```sh
klab runtime env doctor "$ROCM_RUNTIME" --json
klab architecture derive dense --params 1M --vocab-size 512 --max-seq-len 4096 \
  --base parent.yaml --output parent-1m.yaml
klab inspect parent-1m.yaml
```

Use `--backend rocm --runtime "$ROCM_RUNTIME"` on the linked training, sweep,
and evaluation commands. Budget the larger pilot from observed local
throughput and keep the CPU fixture for repeatable workflow checks.

## Comparisons to run

| Study | Matched arms | Primary endpoint and falsifier |
| --- | --- | --- |
| Data selection | Static stratified mixture, seeded random ordering as placebo, development-gap-directed selection, gradient-directed selection | Improvement per million supervised targets on new task families. A gain that disappears at matched cost or comes with a retention drop fails promotion. |
| Supervision | Raw prose, compiled observations, compiled mechanisms, and mechanism plus verified execution feedback. First compare observation and mechanism with the same worlds and target count. | Joint accuracy on held-out interventions and counterfactuals. Seen-item recall without joint transfer fails. |
| Objective | Ordinary next-token loss, assistant-only loss on the same chat examples, then verified policy traces under assistant-only loss. Match supervised targets and report forward-token differences. | End-to-end success on fresh simulator families with stable instruction following and general text loss. |
| Memory | Dense backbone and same-backbone Engram training. Within the hybrid checkpoint pair ordinary inference with Engram bypass when supported. Run a capacity-matched dense arm separately. | Frequent and rare fact retention, unseen associations, compositional reasoning and explicit context override. Report trade-offs against latency and bytes. |
| Tool and world access | Weights only, tools with public interface, and tools with a readable simulator. Use the same student, tool caps, layouts and generation budget. Cross source access with feedback for teacher collection. | Completion verified from resulting state, alongside selection, schema validity, no-tool restraint, error recovery, uncertainty, and multi-step state tracking. |

Use the [Corpus work-area implementation](https://github.com/supernovae/model-lab/issues/459)
and the [relational knowledge recipe](../../../examples/relational-knowledge-microlab/README.md)
for raw and compiled comparisons. Pin source and compiler revisions, view and
mixture digests, prepared token manifests, target masks and tokenizer. Begin
with matched whole-pass counts and controls. Use the existing fixed-panel
gradient comparison to check whether gradients predict the next interval's
learning or interference. Positive alignment alone does not establish
retention. The adaptive arms need a [controller](https://github.com/supernovae/model-lab/issues/810)
that persists each interval's
eligible inputs, selection probabilities, seed and chosen schedule. Reserve
replay and exploration quotas across all arms, and replay the recorded
decisions before interpreting gains. Development data can inform selection.
Keep final task families and their scores outside that path.

For Engram, record table capacity, occupied rows when measurable, duplicate
addresses and measured collision definition, read/write/update counts,
cache hits/misses and evictions where supported, gating or residual
contribution, host/device/storage bytes and latency. Keep cache reuse separate
from fact recall. Use the ordinary [Engram dashboard](https://github.com/supernovae/model-lab/blob/main/docs/engram.md)
for supported telemetry and record unavailable fields as missing. Treat a
capability label as a measurement target. Attribute a change to a subsystem
only after a matched intervention.
Expanded [telemetry and evidence export](https://github.com/supernovae/model-lab/issues/811)
build on the first checkpoint comparison.

## Budget, checkpoints and promotion

- Use the CPU fixture for wiring. Pilot around 1M parameters, then 10M for
  confirmation, using one local accelerator and up to 2 GPU-hours per arm and
  seed as a planning allocation. Size the dataset and step limit from measured
  throughput. Try 50M, then 100–150M only if paired runs support the same
  conclusion. Plan up to 8 GPU-hours per arm and seed for a promoted 50M
  comparison and re-estimate later tiers from measured costs.
- Match initialization, seed, tokenizer, train/validation families, run
  schedule, backbone, optimizer, target budget, decoding and evaluation across
  pairs except for the declared treatment. Measure consumed and supervised
  tokens, updates, estimated FLOPs with method, elapsed and accelerator
  hours, measured joules and meter coverage, peak memory and teacher input,
  output, wall time and costs. Report missing measurements explicitly.
  Include collection, synthesis and evaluation as distinct cost lines.
- Pin initialization, mid-training, base endpoint, post-training parent and
  endpoint, and the generation selected for final evaluation. For each retain
  the run ID, Lab and Workshop revisions, generation digest, parent and
  snapshot digests, phase, cumulative tokens and optimizer updates. Rehearse
  resume and verify the checkpoint before building curves or comparing runs.
- Use family-disjoint development and held-back final data with source,
  template and near-duplicate checks. Before confirmation, declare a minimum
  meaningful gain, maximum tolerable retention loss and evaluation cost cap
  for that study. Confirm the primary effect on at least three paired seeds
  and report the paired differences and interval. Escalate only if the lower
  bound clears the declared minimum and the retention bound stays within the
  declared tolerance. Check a second domain and a second scale before
  committing the long run. Open the final evaluation once for the selected
  checkpoint and controls, and retain failures and inconclusive outcomes.

For a paper table, use one row per study, arm, seed, phase, checkpoint, panel,
capability and evaluation mode. Include the numerator, denominator, missing
reason, interval method, cost counters, checkpoint and data pins, and artifact
digest. Summarize paired differences and learning gain per million targets and
GPU-hour beside absolute scores. Keep simulation-specific effectiveness,
weights-only transfer and system-assisted success as separate outcomes. These
studies cannot establish broad competence, a general substitute for RL, or
parity with models trained at trillion-token scale.
