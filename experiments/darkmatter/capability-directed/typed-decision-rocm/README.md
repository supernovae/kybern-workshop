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
