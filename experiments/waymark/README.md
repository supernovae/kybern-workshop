# Waymark

Waymark is a small typed decision model for deciding which evidence to trust,
where a request should go, and which action moves a workflow forward. The
caller supplies the state, question and options. The model returns a
distribution over a choice, a yes/no proposition, or an ordered rubric in
one forward pass per question. Software can use that distribution to route
confident cases and defer uncertain ones.

TypeSafe describes a purpose-built architecture and a method it calls
Reinforcement Learning for Calibrated Decisions. Its launch announcement
does not identify a Qwen base. Together AI's Tev1 documents a different route
using a dense Qwen checkpoint and answer-letter supervision. The first Waymark
run starts with random weights and a tokenizer fitted on public examples.
[TypeSafe's Jev announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
· [Together AI's Tev1 recipe](https://github.com/togethercomputer/tev1)

## Completed runs

- **CPU pilot.** The 951K dense decoder started from random weights and ran
  through answer-only fine-tuning and simulator policy fine-tuning. The scratch
  checkpoint led retrieval validation at 36.26% and got 45 of 231 public
  JevBench items right. [CPU results and checkpoint IDs](results/2026-11-30.md#cpu-pilot)
- **Intel XPU canary.** The 302M dense decoder trained from scratch in BF16 on
  **one Intel Arc Pro B70**, configured as device 1 on the four-card host.
  It completed 64 updates and 1,048,576 FineWeb-Edu targets in 184 seconds.
  Its verified final checkpoint had a held-out text loss of 7.425 nats per target.
  [Intel run settings and checkpoint](results/2026-11-30.md#300m-dense-training-canary)
- **Intel quad-B70 run.** The 1.49B dense decoder pretrained from scratch for
  16.78M targets in 23 minutes, then fine-tuned on 12,000 supervised retrieval
  targets. Both stages ran in BF16 with four-card ZeRO-2.
  [Quad-B70 run record](results/2026-11-30-quad-b70.md)
- **Mixed decision fine-tune.** A second four-B70 run added citation choices,
  entity grades and option rotations. Held-out retrieval accuracy reached
  49.62%. It answered all 231 public JevBench items and got 77 right.
  [Mixed training and evaluation record](results/2026-11-30-rotations.md)
- **Binary evidence fine-tune.** A third four-B70 run balanced yes/no labels
  and added context retention and failure detection. The evaluation tracks
  both labels and the effect of FP32 option scoring.
  [Binary evidence results](results/2026-11-30-binary.md)
- **Paired evidence continuation.** A fourth four-B70 run added minimally
  edited passages and procedural evidence, event and arithmetic decisions.
  It improved retrieval score ranking, and public JevBench fell to 74 of 231.
  [Paired evidence results](results/2026-11-30-pairs.md)
- **Capability-directed 400M hybrid (Waymark v2).** A pure from-scratch
  400.36M-parameter (`257.74M` active per token) Hybrid Engram-GQA-MTP model
  trained on a 7-stratum operational/world/procedural foundation (`157.3M`
  targets across 4K + 8K WSD stages) followed by isolated soft-target
  `decision_kl` + Brier SFT across 30 task families (`74,496` rotated views).
  At `3.7x` fewer total parameters (`5.8x` fewer active) and `3.2x` lower
  median latency (`18.0 ms` vs `56.8–63.1 ms`), it set new Waymark records on
  986-item retrieval test (`51.96%` acc, `0.547` Brier, `0.037` ECE),
  552-item citation + entity donor test (`38.59%` acc, `42.86%` entity
  alignment), 642-item binary donor test (`65.58%` acc, `65.82%` balanced),
  160 Counterfactual HotpotQA pairs (`12/160` both right vs `0/160`), and
  public JevBench calibration (`0.689` Brier, `0.057` ECE, `35/36` paraphrase
  agreement, `75/231` uncalibrated / `74/231` calibrated accuracy).
  [Waymark v2 recipe](v2/README.md) · [Waymark v2 results](results/2026-11-30-v2-hybrid.md)

## Train the CPU pilot

Use a Model Lab checkout with the typed decision changes in
[Model Lab PR #805](https://github.com/supernovae/model-lab/pull/805) and its
activated environment. Set `LAB` and `WORK` to the Lab checkout and a fresh work
directory outside Git. Run these commands from the Workshop root.

```sh
mkdir -p "$WORK"
cp experiments/waymark/*.yaml "$WORK/"
export KLAB_WORK_DIR="$WORK/state"

klab data import-decisions "$WORK/retrieval.yaml" --output "$WORK/retrieval"
klab tokenizer train "$WORK/tokenizer.yaml"
klab train "$WORK/pilot.yaml" --run-id waymark-scratch-41
klab runtime status "$WORK/runs/waymark-scratch-41" --json

klab data prepare-decisions --train "$WORK/retrieval/train.decisions.jsonl" \\
  --validation "$WORK/retrieval/validation.decisions.jsonl" \\
  --output "$WORK/retrieval-sft" --seed 41
klab config compose "$WORK/pilot.yaml" "$WORK/retrieval-sft.overlay.yaml" \\
  --output "$WORK/retrieval-sft.yaml"
klab train "$WORK/retrieval-sft.yaml" --run-id waymark-retrieval-sft-41 \\
  --promote "$WORK/runs/waymark-scratch-41/checkpoints/latest.json"
```

The pinned Open-Jev retrieval control is original CC0 synthetic data. It
covers relevance, applicability, and passage selection in fictional technical
systems. Lab checks that states grouped by system family stay within a split.
The scratch stage learns the complete typed transcript. The next stage
freezes the vocabulary and supervises the answer token and reply ending using
the same training families. Both use one reproducible draw per reference
distribution, with randomized option positions. The original reference
distributions remain available for scoring. [Dataset card and source terms](https://huggingface.co/datasets/ZefanCai/Open-Jev)

Set `RUN` to each run name and `GENERATION` to a retained checkpoint path.
Score validation on both stages. Fit temperature on the calibration split
before scoring the selected checkpoint on test or out-of-domain families.
Keep selection on validation and retain the full report with the run. The
[first pilot record](results/2026-11-30.md) lists the selected checkpoint
and its measured outcomes.

```sh
klab eval "$RUN" --runs-dir "$WORK/runs" --checkpoint "$GENERATION" \\
  --decisions "$WORK/retrieval/validation.decisions.jsonl" \\
  --decision-calibration "$WORK/retrieval/calibration.decisions.jsonl"
```

## Learn actions from readable world models

The Lab example ships two deterministic simulators. Their readable source shows
how build dependencies, cached tests, transient failures and repairs change
the world. Policy synthesis asks a fixed teacher to write and revise a small
rule program from simulator feedback. Lab checks that program on development
and held-out layouts. The exported training rows show the observation and
the action chosen by the successful program on a fresh layout.

To reproduce the wiring check, start the [Lab fixture teacher](https://github.com/supernovae/model-lab/tree/main/examples/policy-synthesis)
in a second terminal using the Lab environment.

```sh
python "$LAB/examples/policy-synthesis/fixture_teacher.py"
```

For a capability run, copy the example collection declaration outside Git
with its replay files, set the teacher to a served local coding model, and
record the revision or weight digest. Keep the teacher fixed for the source
and interface-only conditions. Use a fresh collection ID for each experiment.
The CPU pilot uses the original fixture declaration.

```sh
klab data synthesize-policies "$LAB/examples/policy-synthesis/collection.yaml" \\
  --id waymark-source
klab data synthesize-policies --verify "$KLAB_WORK_DIR/policy-synthesis/waymark-source"
klab data policy-decisions "$WORK/policy-decisions.yaml" --output "$WORK/policy"
klab config compose "$WORK/pilot.yaml" "$WORK/policy.overlay.yaml" --output "$WORK/policy.yaml"
klab train "$WORK/policy.yaml" --run-id waymark-policy-sft-41 \\
  --promote "$WORK/runs/waymark-retrieval-sft-41/checkpoints/latest.json"
```

Score teacher agreement on `policy/validation.decisions.jsonl`. Then evaluate
the retrieval parent and the new checkpoint on the same fresh workflow layouts.
Keep the retrieval validation check to measure forgetting.

```sh
klab eval "$RUN" --runs-dir "$WORK/runs" --checkpoint "$GENERATION" \\
  --decision-rollouts "$WORK/policy-rollout.yaml"
```

For a source-access or revision comparison, keep the teacher, simulator
layouts, optimizer budget and three student seeds fixed across arms. Advance
an arm only if its receipt covers the same layout set with comparable targets.
Report teacher failures and student completion together. Figure out where a
decision policy fails before adding reinforcement learning. For verifiable,
single-step decisions, supervised distributions and held-out calibration give
a strong baseline. For coupled decisions, a finite-action RL arm should sample
directly from legal options, give credit for verified episode completion,
penalize excess simulator steps and compare against the same SFT parent at a
matched environment-step budget. Lab's text GRPO serves generated continuations. The finite-action objective
and its supervised control are tracked in
[Model Lab #806](https://github.com/supernovae/model-lab/issues/806).

## Scale and compare dense with micro-MoE

Start with dense grouped-query attention. At a fixed total size, the four-expert
model spends fewer parameters on each token, while the dense model uses shared
capacity on every decision. The micro-MoE routes to one expert and always runs
a shared expert. Both presets use the same attention family. Run comparisons
at matched total parameters first, then measure an active-parameter or
accelerator-time match. Record total and active counts, executed tokens,
GPU memory and p50/p95 latency on the same device and input lengths.
Keep random initialization, corpus, tokenizer, update targets, held-out
cases and checkpoint intervals fixed in the parameter-matched comparison.
Use paired seeds 41, 43 and 47 to confirm a candidate. One seed screens options.

The scale declarations fit a shared 16K ChatML-capable tokenizer from a pinned
FineWeb-Edu sample and screen the first 51.2M targets of pretraining, retaining
a checkpoint roughly every 10.24M targets. This short budget is a comparison
point. Competitive broad-domain claims need a larger, deduplicated corpus and
decision supervision across many unrelated task families. FineWeb-Edu is a
web corpus. Screen the pretraining and post-training data against the chosen
benchmark before using scores to claim generalization. Hold the 8192-token
inference window fixed and measure a longer training-context arm separately.
[FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

Set `RUNTIME` to the registered XPU runtime for the host. The range is open
ended. Change `SIZE` to `600M`, `900M`, `1.2B`, `1.5B` or another target.
Repeat the inspection and warmup for each shape. Lab records the exact sizes.

```sh
klab tokenizer train "$WORK/scale-tokenizer.yaml"
SIZE=300M
FAMILY=dense
klab architecture derive "$WORK/$FAMILY.preset.yaml" --params "$SIZE" \\
  --base "$WORK/scale-base.yaml" --name "waymark-$FAMILY-$SIZE" \\
  --output "$WORK/$FAMILY-$SIZE.yaml"
klab inspect "$WORK/$FAMILY-$SIZE.yaml" --explain
klab runtime attention "$WORK/$FAMILY-$SIZE.yaml" --runtime "$RUNTIME" --json
klab runtime tune "$WORK/$FAMILY-$SIZE.yaml" --runtime "$RUNTIME"
klab stage "$WORK/$FAMILY-$SIZE.yaml" --through warmup --runtime "$RUNTIME" \\
  --resource-envelope "$WORK/resource-envelope.yaml" --output "$WORK/staged-$FAMILY-$SIZE"
klab train "$WORK/$FAMILY-$SIZE.yaml" --runtime "$RUNTIME" --require-prepared \\
  --stage-bundle "$WORK/staged-$FAMILY-$SIZE" --run-id "waymark-$FAMILY-$SIZE-s41" \\
  --resource-envelope "$WORK/resource-envelope.yaml"
```

Use `scale-canary.overlay.yaml` to rehearse the same shape for 64 updates
and 1,048,576 targets. Compose it before preparing data or running warmup.
The sized text cap keeps this first throughput and checkpoint exercise small.
Set `FAMILY=micro-moe` for the routed arm. Use `klab runtime status` during
training. Fine-tune each retained checkpoint with `scale-retrieval.overlay.yaml`
using the promotion commands above, followed by `scale-policy.overlay.yaml`
for the simulator arm. Set unique run IDs and keep the same evaluation files
and target budgets for every checkpoint. Prepare a larger mixed decision
bundle for confirmation, using the shared finite decision schema and
preserving upstream license and task-family identifiers. The
[DecisionBank](https://huggingface.co/datasets/jgeuter/DecisionBank) research
mix and [Tev1's GitHub dataset builders](https://github.com/togethercomputer/tev1)
are candidates for breadth. Keep separately licensed components distinct.
Use the synthetic teacher only for task families with verifiable outcomes.

### Run the 1.5B model on four Arc Pro B70s

`scale-quad-b70.overlay.yaml` sets four XPU ranks with ZeRO-2, compiled
FlexAttention, and 32,768 training targets per update. The first run starts
from random weights and retains checkpoints at 8.39M and 16.78M targets.
Use the shared scale tokenizer and pinned FineWeb-Edu source.

```sh
klab architecture derive "$WORK/dense.preset.yaml" --params 1.5B \
  --base "$WORK/scale-base.yaml" --name waymark-dense-1.5b-quad \
  --output "$WORK/dense-1.5b.yaml"
klab config compose "$WORK/dense-1.5b.yaml" "$WORK/scale-quad-b70.overlay.yaml" \
  --output "$WORK/quad.yaml"
klab inspect "$WORK/quad.yaml" --explain
klab runtime attention "$WORK/quad.yaml" --runtime "$RUNTIME" --json
klab stage "$WORK/quad.yaml" --through warmup --runtime "$RUNTIME" \
  --resource-envelope "$WORK/scale-quad-b70-resources.yaml" --output "$WORK/quad-stage"
klab train "$WORK/quad.yaml" --runtime "$RUNTIME" --require-prepared \
  --stage-bundle "$WORK/quad-stage" --resource-envelope "$WORK/scale-quad-b70-resources.yaml" \
  --run-id waymark-dense-1p5b-quad-pretrain-41
```

Use the assistant-only retrieval bundle from the CPU recipe. Promote the final
pretraining checkpoint so Lab checks the fine-tune's tokenizer against the
parent and prepares the chat data during startup.

```sh
klab config compose "$WORK/quad.yaml" "$WORK/scale-retrieval.overlay.yaml" \
  --output "$WORK/quad-retrieval-base.yaml"
klab config derive "$WORK/quad-retrieval-base.yaml" \
  --set 'name="waymark-dense-1.5b-quad-retrieval"' --output "$WORK/quad-retrieval.yaml"
klab train "$WORK/quad-retrieval.yaml" --runtime "$RUNTIME" \
  --resource-envelope "$WORK/scale-quad-b70-resources.yaml" \
  --promote "$WORK/scale-runs/waymark-dense-1p5b-quad-pretrain-41/checkpoints/latest.json" \
  --run-id waymark-dense-1p5b-quad-retrieval-41
```

### Fine-tune on citation, entity grades and option rotations

The first quad run improved yes/no answers and struggled with ordinal grades
and option order. This variant starts from the same final pretrained
checkpoint. It adds citation-support choices and entity-alignment grades
from the pinned Open-Jev configs. Lab renders each training decision with
its answer under every legal option letter, then shuffles the rendered views
before training. The retrieval validation set keeps its original rendering.

Set `RECIPE` to this directory, `QUAD` to the completed quad work directory,
and `IR` to the original retrieval import directory. Use a new work directory
`MIX` and Model Lab with `--rotate-train-options`.

```sh
mkdir -p "$MIX"
export KLAB_WORK_DIR="$MIX/state"
klab data import-decisions "$RECIPE/citation.yaml" --output "$MIX/citation"
klab data import-decisions "$RECIPE/entity-grade.yaml" --output "$MIX/entity-grade"
klab data prepare-decisions \
  --train "$IR/train.decisions.jsonl" \
  --train "$MIX/citation/train.decisions.jsonl" \
  --train "$MIX/entity-grade/train.decisions.jsonl" \
  --validation "$IR/validation.decisions.jsonl" --rotate-train-options \
  --seed 41 --output "$MIX/mixed-sft"
cp "$RECIPE/scale-rotations.overlay.yaml" "$MIX/"
klab config compose "$QUAD/quad-retrieval.yaml" "$MIX/scale-rotations.overlay.yaml" \
  --output "$MIX/quad-rotations.yaml"
klab inspect "$MIX/quad-rotations.yaml" --explain
klab train "$MIX/quad-rotations.yaml" --runtime "$RUNTIME" \
  --resource-envelope "$RECIPE/scale-quad-b70-resources.yaml" \
  --promote "$QUAD/scale-runs/waymark-dense-1p5b-quad-pretrain-41/checkpoints/step_00000512_gen_000003" \
  --run-id waymark-dense-1p5b-quad-rotations-41
```

The variant keeps the four-card training layout. It caps supervised targets
at 48,000 and uses a peak learning rate of 0.00005 with 12 warmup updates.
During training, use `klab runtime status "$MIX/scale-runs/waymark-dense-1p5b-quad-rotations-41" --json`.
For retrieval, compare the final checkpoints at unit temperature and
score the same 986 test decisions from `$IR`. The donor test sets measure
transfer within the newly added families.

```sh
klab eval waymark-dense-1p5b-quad-retrieval-41 --runs-dir "$QUAD/scale-runs" \
  --checkpoint step_00000047_gen_000002 --backend xpu --runtime "$RUNTIME" \
  --decisions "$IR/test.decisions.jsonl"
klab eval waymark-dense-1p5b-quad-rotations-41 --runs-dir "$MIX/scale-runs" \
  --checkpoint step_00000251_gen_000004 --backend xpu --runtime "$RUNTIME" \
  --decisions "$IR/test.decisions.jsonl"
```

For the donor test, concatenate `$MIX/citation/test.decisions.jsonl` and
`$MIX/entity-grade/test.decisions.jsonl` outside Git. Pass that file in place
of the retrieval test file and read the category slices in each report.

### Train on balanced binary evidence

Both prior 1.49B fine-tunes answered “no” on every retrieval yes/no test
item. This variant keeps the pretrained parent, 48,000 supervised targets,
learning rate and hardware from the mixed experiment. It makes “yes” and
“no” equally frequent among hard labels within each training category.
It also adds two rule-labeled Open-Jev sources. Context retention asks what
past records a workflow still needs. Silent failure asks whether an operation
actually delivered the requested result, including bodies whose visible
content disagrees with the transport status.

Set `RECIPE`, `IR`, `QUAD` and `MIX` as above, and `BINARY` to a new work
directory. Use a Lab build with `--balance-train-truth`.

```sh
mkdir -p "$BINARY"
export KLAB_WORK_DIR="$BINARY/state"
for family in context-retention silent-failure; do
  klab data import-decisions "$RECIPE/$family-truth.yaml" --output "$BINARY/$family"
done
klab data prepare-decisions \
  --train "$IR/train.decisions.jsonl" \
  --train "$MIX/citation/train.decisions.jsonl" \
  --train "$MIX/entity-grade/train.decisions.jsonl" \
  --train "$BINARY/context-retention/train.decisions.jsonl" \
  --train "$BINARY/silent-failure/train.decisions.jsonl" \
  --validation "$IR/validation.decisions.jsonl" --seed 41 \
  --balance-train-truth --rotate-train-options --output "$BINARY/binary-sft"
cp "$RECIPE/scale-binary.overlay.yaml" "$BINARY/"
klab config compose "$MIX/quad-rotations.yaml" "$BINARY/scale-binary.overlay.yaml" \
  --output "$BINARY/quad-binary.yaml"
klab inspect "$BINARY/quad-binary.yaml" --explain
klab train "$BINARY/quad-binary.yaml" --runtime "$RUNTIME" \
  --resource-envelope "$RECIPE/scale-quad-b70-resources.yaml" \
  --promote "$QUAD/scale-runs/waymark-dense-1p5b-quad-pretrain-41/checkpoints/step_00000512_gen_000003" \
  --run-id waymark-dense-1p5b-quad-binary-41
```

Poll the run with `klab runtime status "$BINARY/scale-runs/waymark-dense-1p5b-quad-binary-41" --json`.
Compare the final checkpoint to the mixed run at unit temperature on the
640 retrieval OOD yes/no items. Use both per-label recalls and their mean.
Score the full retrieval test again to measure the effect on choice and
ordinal answers. Keep both added sources' test rows out of training.

```sh
jq -c 'select(.kind=="truth")' "$IR/ood.decisions.jsonl" > "$BINARY/retrieval-ood-truth.decisions.jsonl"
klab eval waymark-dense-1p5b-quad-rotations-41 --runs-dir "$MIX/scale-runs" \
  --checkpoint step_00000251_gen_000004 --backend xpu --runtime "$RUNTIME" \
  --decisions "$BINARY/retrieval-ood-truth.decisions.jsonl"
klab eval waymark-dense-1p5b-quad-binary-41 --runs-dir "$BINARY/scale-runs" \
  --checkpoint step_00000255_gen_000004 --backend xpu --runtime "$RUNTIME" \
  --decisions "$BINARY/retrieval-ood-truth.decisions.jsonl"
```

### Continue the mixed checkpoint on paired evidence

The binary run changed which label Waymark favored. This continuation starts
from the earlier mixed checkpoint and replays its source decisions. Add a
set of original and edited passages with opposite labels, plus rule-generated
shared-state decisions for evidence support, temporal replay and arithmetic.
Both passages in a pair use the same question and holdout group. Keep all
option rotations and the 48,000-target budget. Use a peak learning rate of
0.00002 for this continuation.

Set `PAIRS` to a new working directory. Use a Lab build with the paired
truth and System One decision layouts.

```sh
mkdir -p "$PAIRS"
export KLAB_WORK_DIR="$PAIRS/state"
for source in counterfactual-hotpotqa procedural-evidence procedural-events procedural-arithmetic; do
  klab data import-decisions "$RECIPE/$source.yaml" --output "$PAIRS/$source"
done
klab data prepare-decisions \
  --train "$MIX/mixed-sft/train.decisions.jsonl" \
  --train "$PAIRS/counterfactual-hotpotqa/train.decisions.jsonl" \
  --train "$PAIRS/procedural-evidence/train.decisions.jsonl" \
  --train "$PAIRS/procedural-events/train.decisions.jsonl" \
  --train "$PAIRS/procedural-arithmetic/train.decisions.jsonl" \
  --validation "$IR/validation.decisions.jsonl" --rotate-train-options \
  --seed 41 --output "$PAIRS/pair-sft"
cp "$RECIPE/scale-pairs.overlay.yaml" "$PAIRS/"
klab config compose "$MIX/quad-rotations.yaml" "$PAIRS/scale-pairs.overlay.yaml" \
  --output "$PAIRS/quad-pairs.yaml"
klab inspect "$PAIRS/quad-pairs.yaml" --explain
klab train "$PAIRS/quad-pairs.yaml" --runtime "$RUNTIME" \
  --resource-envelope "$RECIPE/scale-quad-b70-resources.yaml" \
  --promote "$MIX/scale-runs/waymark-dense-1p5b-quad-rotations-41/checkpoints/step_00000251_gen_000004" \
  --run-id waymark-dense-1p5b-quad-evidence-pairs-41
```

Use `klab runtime status "$PAIRS/scale-runs/waymark-dense-1p5b-quad-evidence-pairs-41" --json`.
Use the FP32 option projection for both checkpoints. Score the paired
HotpotQA holdout at unit temperature using `klab eval` with
`--decisions "$PAIRS/counterfactual-hotpotqa/validation.decisions.jsonl"`.
Report each label's recall and the fraction of evidence pairs where both
answers are right. Keep this holdout out of training and cutoff fitting.

## JevBench and complexity

Use the upstream evaluator on a pinned checkout. This recipe pins
`609a664e81f46e03731600bd7bd9f1b7a61257c5`. Set `BENCH` to the checkout.
Start the Waymark server in its own terminal and let it load before timing.
Use the selected checkpoint's measured temperature when available.

```sh
klab serve "$RUN" --runs-dir "$WORK/runs" --checkpoint "$GENERATION" \
  --backend cpu --port 8327 --model-id waymark --decisions
```

For a B70 run, set `--runs-dir` to the relevant `scale-runs` directory and use
`--backend xpu --runtime "$RUNTIME"`. Score both checkpoints at the same
temperature for the comparison in the mixed run record.

```sh
cat "$BENCH/datasets/public/"{easy,original,hard}.jsonl > "$WORK/jevbench-public.jsonl"
PYTHONPATH="$BENCH" python -m jevbench.cli run --adapter typesafe \
  --endpoint http://127.0.0.1:8327 --model waymark --key-env '' \
  --tasks "$WORK/jevbench-public.jsonl" --results "$WORK/jevbench-results.jsonl" \
  --raw-dir "$WORK/jevbench-raw" --ledger "$WORK/jevbench-ledger.jsonl" \
  --cap-usd 0 --reserve-usd 0 --price-in-per-m 0 --price-out-per-m 0 \
  --cost-basis local_no_provider_fee_compute_excluded
PYTHONPATH="$BENCH" python -m jevbench.cli summarize \
  --tasks "$WORK/jevbench-public.jsonl" --results "$WORK/jevbench-results.jsonl"
```

The public harness result measures transfer and local performance. Keep it
marked public and report failures on the full denominator. To claim
competitiveness, compare with deployed open checkpoints such as the 0.8B Tev1
and a strong 2B–4B decision model on the same pinned protocol. A working
study target is a paired capability difference within two percentage points
of that open reference on untouched tasks, plus comparable Brier score and
equal or lower median latency. Report uncertainty over task groups and training
seeds, and compare full official ranks only on the same official benchmark
edition and input coverage.
[JevBench protocol and public data](https://github.com/fstandhartinger/jevbench)

Complexity is useful when it lets an operator decide when to defer. Start with
observable task structure. The policy action report groups decisions by
unfinished items, and the rollout report records minimum legal steps and
excess actions. For policy and retrieval cases, annotate independent measures
such as rule depth, number of evidence items, distractor count and the number
of plausible options. Report accuracy, calibration and coverage across these
slices, with controlled swaps that change the answer. Compare a deferral
policy that uses the complexity measures plus confidence against confidence
alone at matched coverage. A single complexity score earns a place only if it
predicts errors or improves deferral on new families.
