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
