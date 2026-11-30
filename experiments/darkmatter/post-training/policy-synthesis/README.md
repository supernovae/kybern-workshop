# Policy synthesis for developer workflows

Can a coding teacher use readable simulator source and execution feedback to
write better build and test controllers? Can DarkMatter learn that skill from
the verified outputs? The first experiment holds teacher weights fixed and
compares source access to the public interface alone. The second tests an
extension to DarkMatter's supervised post-training. The two experiments adapt
[Zhang et al., §3](https://arxiv.org/pdf/2611.34656#page=4) to developer tasks.

Use the [Model Lab small-model recipe](https://github.com/supernovae/model-lab/tree/main/examples/policy-synthesis)
to check the same path on CPU or ROCm before committing DarkMatter compute.

## Collect the teacher comparison

Use a pinned local coding model served through a loopback chat completions
endpoint. Set `WORK` to an NVMe work directory outside Git and export it as
`KLAB_WORK_DIR`. Copy `collection.yaml.example` to
`$WORK/policy-collection.yaml` and fill in the teacher model and revision.
For the DarkMatter training bundle, also bind `replay_train` and
`replay_validation` to a small, pinned assistant-only subset of Stage 3A
instruction data. The collection uses the same replay bytes in both arms.

```sh
klab config validate "$WORK/policy-collection.yaml" --kind policy-collection
klab data synthesize-policies "$WORK/policy-collection.yaml" --id darkmatter-developer-v1
klab data synthesize-policies --verify "$WORK/policy-synthesis/darkmatter-developer-v1"
```

Use `receipt.json` to compare both conditions at each attempt and after
development-based selection. Read success and invalid-program rates alongside
development steps, model tokens and time. Report `trace_pairs`,
`changed_program_pairs`, and the excluded tasks. A teacher-only pilot can run
before Stage 3A. If it runs without the replay inputs, use its own bundle ID
and collect the training bundle with replay once Stage 3A data is available.

## Start from the Stage 3A instruction checkpoint

Bind the chosen Stage 3A checkpoint generation in `paths.yaml.example` and
save the bound file as `$WORK/policy-paths.yaml`. Set the train and validation
caps from the actual bundle and use the same caps for both arms. Keep every
policy trace and use the same replay rows in both arms. Validate the matching
before training. The shared stage config freezes Engram values, and the PKM
overlay freezes its value shards while leaving routing and projections trainable.
Use the `model.yaml` (2.25B core) instruction checkpoint with this overlay.

```sh
klab config compose "$WORK/instruct-think-tool.yaml" \
  "$R/post-training/model-memory-frozen.yaml" \
  "$R/post-training/policy-synthesis/sft.yaml" "$WORK/policy-paths.yaml" \
  --output "$WORK/policy-one-shot.yaml"
klab inspect "$WORK/policy-one-shot.yaml" --explain
klab stage "$WORK/policy-one-shot.yaml" --through warmup --runtime intel-arc \
  --output "$WORK/staging/policy-one-shot"
```

Copy `revised.yaml` and `sweep.yaml` to `$WORK`. Run serially on the
rehearsed layout. Check that each arm reaches the same supervised-target
budget and that the try's data and held-out comparability checks pass.
The step ceiling is a resource bound, so a run that hits it before reaching
65,536 targets needs a new, matched budget declaration before confirmation.

```sh
klab try "$WORK/revised.yaml" --vs "$WORK/policy-one-shot.yaml" --runtime intel-arc
klab sweep "$WORK/sweep.yaml" --runtime intel-arc
```

## Evaluate transfer before selecting a checkpoint

Copy `development.yaml` to `$WORK/policy-development.yaml`. Evaluate the
instruction parent and both arms on this suite, with each run's explicit
checkpoint generation and store. Lab's native generation loader places the
model on one device. The full recipe's four-card training rehearsal does not
establish that its checkpoint fits on one card for inference. Check host
memory and scratch space before loading it on CPU. Point scratch at the work
NVMe and run one evaluation at a time.

```sh
klab eval "$RUN_ID" --runs-dir "$RUNS" --checkpoint "$GENERATION" \
  --backend cpu --policy-synthesis "$WORK/policy-development.yaml"
```

Use the selected program's completion rate. For the three paired training
seeds, compute revised minus one-shot completion rate within each pair. Use
the three differences as the observations for the two-sided 95% paired
Student's t interval. Advance when its lower bound is above zero and the
coding, tool-use and short-context checks show no hard regression against
the instruction parent. Consult the ordinary Lab probe verdicts alongside
this score.

Record the exact candidate, paired controls and parent before opening
`final.yaml`. Copy it to `$WORK/policy-final.yaml`, evaluate those checkpoints
once, and retain all outcomes in Workshop. The final suite uses fresh layouts.
Its scores are for the selected candidate and controls.

Share the comparison on Kybern's research tracker and DarkMatter model card
after the runs exist. Include the paper link, checkpoint and receipt IDs,
success and cost metrics, and failures. Keep the task-specific result separate
from claims about general coding or replacing reinforcement learning.
