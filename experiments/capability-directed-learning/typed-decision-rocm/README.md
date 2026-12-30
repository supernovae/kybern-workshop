# Typed-decision ROCm pilot

Can a small dense model learn verified simulator actions, and does showing
each answer under every option letter improve transfer? The two continuations
share one bootstrap checkpoint, verifier-derived actions, and a 4,096-target
budget. The rotated recipe gives cases with more choices more views. The
completed runs used 74 updates for the single-view arm and 79 for the rotated
arm. [Results](../results/2026-11-30-typed-decisions.json)

Use an activated Model Lab checkout and registered ROCm runtime. Copy this
directory's YAML declarations to an empty work directory and run from there.
Set `LAB` to the Lab checkout and `ROCM_RUNTIME` to the registered runtime.
Start the fixture teacher in another terminal.

```sh
python "$LAB/examples/policy-synthesis/fixture_teacher.py" --port 8719
```

```sh
export KLAB_WORK_DIR="$PWD/state"
klab config validate .
klab data synthesize-policies collection.yaml --id typed-oracle
klab data synthesize-policies --verify state/policy-synthesis/typed-oracle
klab data policy-decisions actions.yaml --output actions
klab data prepare-decisions --train actions/train.decisions.jsonl --validation actions/validation.decisions.jsonl --output single-view --seed 41
klab data prepare-decisions --train actions/train.decisions.jsonl --validation actions/validation.decisions.jsonl --output rotated --seed 41 --rotate-train-options
klab tokenizer train tokenizer.yaml
klab train bootstrap.yaml --run-id typed-bootstrap --backend rocm --runtime "$ROCM_RUNTIME"
klab config compose bootstrap.yaml single-view.overlay.yaml --output single-view.yaml
klab config compose bootstrap.yaml rotated.overlay.yaml --output rotated.yaml
klab train single-view.yaml --run-id typed-single-view --backend rocm --runtime "$ROCM_RUNTIME" --promote runs/typed-bootstrap/checkpoints/latest.json
klab train rotated.yaml --run-id typed-rotated --backend rocm --runtime "$ROCM_RUNTIME" --promote runs/typed-bootstrap/checkpoints/latest.json
```

Set `RUN_ID` and `GENERATION` to each exact saved generation, including the
initial and endpoint bootstrap checkpoints. Score the same 479 held-out
decisions and 48 rollout layouts at every checkpoint. Stop the fixture teacher
after collection.

```sh
klab eval "$RUN_ID" --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decisions actions/validation.decisions.jsonl
klab eval "$RUN_ID" --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decision-rollouts rollout.yaml
```

## Inventory capacity pairs

This continuation uses the same bootstrap and a separate simulator dataset.
Each pair holds the named item, the other item, and the question fixed while
changing free capacity. Reserve-eligible items must flip from no to yes.
An existing reservation and a blocked item supply the two stability controls.

Set `PANEL_DIR` to the extracted evidence bundle with the four decision JSONL
files. Use a clean work directory with the pinned `rotated.yaml` and the
`inventory-capacity.overlay.yaml` from this directory. Set `BOOTSTRAP_RUNS`
to the directory containing `typed-bootstrap`. The parent generation and its
manifest digest are recorded with the scores. The scoring files include both
option orders as separate views.

```sh
klab data prepare-decisions --train "$PANEL_DIR/train.decisions.jsonl" --validation "$PANEL_DIR/heldout.decisions.jsonl" --seed 41 --rotate-train-options --output prepared
klab config compose rotated.yaml inventory-capacity.overlay.yaml --output capacity.yaml
klab train capacity.yaml --run-id inventory-capacity-41 --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP_RUNS/typed-bootstrap/checkpoints/latest.json"
klab eval typed-bootstrap --runs-dir "$BOOTSTRAP_RUNS" --checkpoint step_00000256_gen_000003 --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$PANEL_DIR/heldout-scoring.decisions.jsonl"
klab eval inventory-capacity-41 --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$PANEL_DIR/heldout-scoring.decisions.jsonl"
```

Use each saved generation in turn, and repeat evaluation with
`train-scoring.decisions.jsonl` to measure training-set fit. A pair earns
credit when both capacities are correct in both answer orders. Report
capacity 0→1 separately from capacity 0→3 because capacity three was
absent from training.

### Compare contiguous and isolated training

Build `capacity.yaml` as above using the same rendered train and validation
files and the same bootstrap. Copy `chat-isolation-exposure.overlay.yaml`
into that work directory and use the Model Lab revision in the run record.
Both arms use a constant learning rate and 32,768 supervised targets.
Isolation masks padding and starts each conversation at the first position
of its own row. The target count is matched and the number of updates varies.

```sh
klab config compose capacity.yaml chat-isolation-exposure.overlay.yaml --output matched.yaml
for arm in contiguous isolated; do
  cat > "$arm.overlay.yaml" <<YAML
name: darkmatter-inventory-$arm
dataset:
  chat_packing: $arm
  cache_dir: prepared/$arm
YAML
  klab config compose matched.yaml "$arm.overlay.yaml" --output "$arm.yaml"
  klab train "$arm.yaml" --run-id "inventory-$arm-41" --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP_RUNS/typed-bootstrap/checkpoints/step_00000256_gen_000003"
done
```

Score each saved checkpoint on `train.decisions.jsonl` and
`heldout.decisions.jsonl`. Model Lab returns each decision's probabilities
under both answer orders. Use those probabilities to score the full pairs
and to measure changes under option rotation.

### Capacity-only fit check

This pilot shows only the number of unreserved slots. Twelve training
wordings pair zero with one or two. Eight new wordings pair zero with
counts one, two, three, and seven. A separate check puts the unseen counts
three and seven into the training wordings and uses their zero-count
questions as the paired control.

Use the same bootstrap and the recorded Model Lab revision. Copy
`capacity.yaml` and the two overlay files into a clean work directory.
Set `PANEL_DIR` to the extracted evidence bundle and keep the tokenizer
and parent paths valid when copying the bootstrap configuration.

```sh
klab data prepare-decisions --train "$PANEL_DIR/train.decisions.jsonl" --validation "$PANEL_DIR/heldout.decisions.jsonl" --seed 41 --rotate-train-options --output prepared
klab config compose capacity.yaml chat-isolation-exposure.overlay.yaml capacity-only.overlay.yaml --output capacity-only.yaml
for seed in 41 43 47; do
  klab config derive capacity-only.yaml --set "seed=$seed" --output "seed-$seed.yaml"
  klab train "seed-$seed.yaml" --run-id "inventory-capacity-only-$seed" --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP_RUNS/typed-bootstrap/checkpoints/step_00000256_gen_000003"
done
klab eval "$RUN_ID" --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$PANEL_DIR/scoring.decisions.jsonl"
```

Use the combined scoring file only for evaluation. Count a pair as correct
when zero and the specified positive count are both correct in both answer
orders. Keep the training-wording and held-out-wording results separate.

### Warm up the seed-43 capacity-only run

From the capacity-only work directory, compose the saved `seed-43.yaml`
with this overlay. It ramps the learning rate over the first 32 optimizer
updates, then uses the same 0.0003 rate as the zero-warmup control. Use the
same parent, prepared data, seed, and 32,768-target budget.

```sh
klab config compose seed-43.yaml capacity-only-warmup32.overlay.yaml --output warmup32.yaml
klab train warmup32.yaml --run-id inventory-capacity-only-warmup32-43 --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP_RUNS/typed-bootstrap/checkpoints/step_00000256_gen_000003"
klab eval inventory-capacity-only-warmup32-43 --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$PANEL_DIR/scoring.decisions.jsonl"
```

Compare corresponding checkpoints by committed supervised targets. Use the
same full-pair rule for the control and warmup run.

### Replicate warmup on seeds 41 and 47

Use the same overlay with the saved seed-41 and seed-47 configs. Both seeds
had passed the capacity-only endpoint with zero warmup. This checks their
endpoint scores and the timing of transfer under the warmup that recovered
seed 43. Use the five fixed checkpoints at 0, 8,192, 16,384, 24,576, and
32,768 supervised targets.

```sh
for seed in 41 47; do
  klab config compose "seed-$seed.yaml" capacity-only-warmup32.overlay.yaml --output "seed-$seed-warmup32.yaml"
  klab train "seed-$seed-warmup32.yaml" --run-id "inventory-capacity-only-warmup32-$seed" --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP_RUNS/typed-bootstrap/checkpoints/step_00000256_gen_000003"
done
klab eval "$RUN_ID" --runs-dir runs --checkpoint "$GENERATION" --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$PANEL_DIR/scoring.decisions.jsonl"
```

Record the first saved checkpoint that passes every pair and the first
saved checkpoint from which every later measurement also passes. Use the
same rule for both arms, with no checkpoint selection for the endpoint.

### Reserve preconditions at fixed capacity

**Archived diagnostic.** Historical reproduction only. See the
[archive summary](../results/archive/reserve-diagnostics.md) for the scope
and limits; this is not an active training recommendation.

Use the same 910,464-parameter bootstrap, tokenizer, and isolated packing
as the capacity-only warmup. Give the model one named item and one free
slot. Ask whether the simulator would accept `reserve`. Test whether it
learns all three item preconditions, and whether changing `scanned` leaves
the answer alone.

[Panel specification](inventory-reserve-fixed-capacity.panel-spec.json)
gives the exact field values, question sets, and checkpoint schedule.
Materialize typed decision JSONL from it outside Git. Enumerate the four
flags as binary tuples in the listed order, with false before true, and
put the named item inside `items` with `unreserved_slots: 1`. Store this
state as a compact, key-sorted JSON string. For each group of questions,
iterate in the listed order and label a row yes only if the simulator's
reserve transition changes the state. It must require approved, unstored,
unreserved, and positive capacity; it does not test scanned. Use the
question index (zero-based, two decimal digits) and flag bits for row IDs
(`train-00-1000` or `fresh-00-1000`), and omit the bits for the group ID.
Set category to `reserve_fit` for training, `fresh_wording` for zero or
one blocker in development, and `unseen_flag_combinations` otherwise.
Use kind `truth` and leave complexity null. Keep the original orders as `[no, yes]` with one-hot targets.

The six training wordings cover eligible and single-blocked states with
both scan settings. The eight development wordings cover the full table.
Of 16 visible flag states, eight overlap with training by design, and eight
have combinations of blockers absent from training. Keep these slices
separate. Check the rendered token IDs in both answer orders before
training; no view should collide or exceed the 128-token row. Keep the
capacity-only scoring panel separate, including its bootstrap baseline.

Use the pinned Model Lab revision from the result record, a verified
`BOOTSTRAP` generation, and the prior capacity-only `seed-41.yaml` as
`CAPACITY_BASE`. Set `PANEL_DIR`, `RECIPE`, and `ROCM_RUNTIME` before
running these commands from a new work directory:

```sh
export KLAB_WORK_DIR="$PWD/state"
klab runtime env doctor "$ROCM_RUNTIME" --json
klab checkpoint verify "$BOOTSTRAP" --json
klab data prepare-decisions --train "$PANEL_DIR/train.decisions.jsonl" \
  --validation "$PANEL_DIR/heldout.decisions.jsonl" --seed 41 \
  --rotate-train-options --balance-train-truth --output prepared
klab config compose "$CAPACITY_BASE" \
  "$RECIPE/inventory-reserve-fixed-capacity.overlay.yaml" --output reserve.yaml
cat > local-bindings.yaml <<YAML
dataset:
  train_path: $PWD/prepared/train.jsonl
  validation_path: $PWD/prepared/validation.jsonl
  cache_dir: $PWD/prepared/tokenized
logging:
  root_dir: $PWD/runs
YAML
klab config compose reserve.yaml local-bindings.yaml --output reserve-local.yaml
for seed in 41 43 47; do
  klab config derive reserve-local.yaml --set "seed=$seed" --output "seed-$seed.yaml"
  klab train "seed-$seed.yaml" --run-id "inventory-reserve-fixed-$seed" \
    --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP"
done
klab eval "$RUN_ID" --runs-dir "$RUNS_DIR" --checkpoint "$GENERATION" \
  --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$SCORING_PANEL"
```

Score the bootstrap and all five saved checkpoints on the combined reserve
scoring file (training rows followed by development rows) and independently
on the capacity-only file. For both-order correctness require a strict
correct-label preference in both option orders. For a flip pair compare
eligible to one blocked state at fixed wording and scan value. For a
stability pair compare both scan values at fixed wording and other flags.
For the unseen blocker combination slice, pair each negative with the
eligible state at the same wording and scan setting.

#### Flat-state follow-up

For the matched seed-41 screen, make a copy of the decision fixtures and
flatten only the content of the state string: move the four booleans from
the sole item object to the top level with `unreserved_slots`. The question
still names item 1. Use the same compact key-sorted JSON serialization,
questions, row IDs, labels, split, ordering, preparation seed, parent,
training seed, and resolved settings. Point the local bindings at new
prepared and run directories, name the run `inventory-reserve-compact-41`,
and repeat the five checkpoint evaluations on that representation.
Evaluate the unchanged capacity-only panel as before. This changes prompt
length and nesting together, so it screens the representation change, not
an isolated property of JSON depth.

### Matched reserve objective comparison

**Archived diagnostic.** Historical reproduction only. See the
[archive summary](../results/archive/reserve-diagnostics.md) for the scope
and limits; this is not an active training recommendation.

Test whether changing the training objective helps the small model learn
the reserve rule. Keep the nested state, the 910,464-parameter bootstrap,
the tokenizer, the three seeds (41, 43, 47), and the reserve fixtures from
[the fixed-capacity study](#reserve-preconditions-at-fixed-capacity).
Pin Model Lab to
[24a27304](https://github.com/supernovae/model-lab/commit/24a273040abd3f3d011b185f53e4c0717e6c548b)
for **both** arms. Input JSONL digests and rendered bundle digests are in
the result record.

In a fresh work directory, set the paths to the prior nested reserve
config and fixtures, the verified bootstrap generation, this recipe
directory, and the registered ROCm runtime. The base config supplies
isolated 128-position rows, batch size four, and 32 updates of learning-rate
warmup to 0.0003. All 144 rendered training prompts and labels, including
their row order, must match across arms. The one-hot target follows the
rotation of the answer choices. Do not add rotation weights or a Brier
term in the decision-only arm.

```sh
export KLAB_WORK_DIR="$PWD/state"
klab checkpoint verify "$BOOTSTRAP" --json
for mode in assistant_only decision_kl; do
  klab data prepare-decisions --train "$PANELS/train.decisions.jsonl" \
    --validation "$PANELS/heldout.decisions.jsonl" --seed 41 \
    --rotate-train-options --balance-train-truth --loss-mode "$mode" \
    --output "$PWD/$mode"
  cat > "$mode-bindings.yaml" <<YAML
dataset:
  train_path: $PWD/$mode/train.jsonl
  validation_path: $PWD/$mode/validation.jsonl
  cache_dir: $PWD/$mode/tokenized
logging:
  root_dir: $PWD/runs
YAML
  klab config compose "$RESERVE_BASE" \
    "$RECIPE/reserve-matched-decision-loss.overlay.yaml" \
    "$mode-bindings.yaml" --output "$mode.yaml"
done
for seed in 41 43 47; do
  for mode in assistant_only decision_kl; do
    klab config derive "$mode.yaml" --set "seed=$seed" \
      --output "$mode-$seed.yaml"
    klab train "$mode-$seed.yaml" --run-id "reserve-loss-$mode-$seed" \
      --backend rocm --runtime "$ROCM_RUNTIME" --promote "$BOOTSTRAP"
  done
done
klab eval "$RUN_ID" --runs-dir runs --checkpoint "$GENERATION" \
  --backend rocm --runtime "$ROCM_RUNTIME" --decisions "$SCORING_PANEL"
```

Score bootstrap and all five saved checkpoints using the combined reserve
panel and the original capacity-only panel separately. Verify the endpoint
is 2,048 updates / 8,192 decision presentations in either arm. The ordinary
loss supervises 32,768 targets (four per row); decision-only supervises
8,192. The YAML token ceiling is non-binding for both. Do not compare
their internal validation losses as if they had the same denominator or
probability space. Compare external option-projected NLL instead.
Report fixed canonical order, swapped order, both-order accuracy, and the
three relevant-flag flip checks separately.
