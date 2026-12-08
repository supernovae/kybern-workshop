# Do starting weights or example order change when lookup is learned?

[Mathematics of Learning](../mathematics-of-learning/README.md) |
[Previous exact-generation baseline](../darkmatter/capability-directed/iterator-state/README.md#repeated-practice-model-width-and-identifier-diversity)

The [modular-addition screen](../modular-addition-qualification/RESULT.md)
never cleared the held-out gate. For this pilot, reuse the 4.52M Python
copy and binding recipe that already produces correct answers to fresh
programs. Hold the corpus fixed. Cross two saved initial weight sets
(73, 79) with two native batch orders (83, 89) on a single RX 7900 XTX,
BF16. The seed numbers denote independently chosen settings, not
an ordering or a claim about neighboring seeds.

Each cell uses 65,536 isolated 64-position rows, two full passes,
4,096 optimizer updates, and 786,432 assistant-side targets,
including end markers. The [input anchors](results/inputs.json)
record the exact train, validation, tokenizer, and answer-panel hashes.
The 192 answer prompts had no exact prompt match in the training
source. This is a fixed, previously used development panel, not an
untouched external replication or a broad test of Python.

**Primary:** two consecutive verified checkpoints with at least
20/24 full exact-output pairs on fresh programs using familiar names and
label forms. A pair is correct only if the greedy first-line answer is
right on both sides of the value swap. Start weights come from native
step-zero checkpoints, not the smoke run's single updated weights.
Promotion starts a fresh optimizer; the four child checkpoints at
step zero must match the corresponding original tensor bytes.

**Secondary:** recombined labels and renamed variables, scored separately.
The actual retained snapshot cadence differs across arms: the older
trainer counts the 512-step periodic interval from the last save, and
an early best-validation save at 256 shifts the subsequent grid. Score
every retained point and report the threshold crossing as an interval,
not as a claim of learning on the exact checkpoint step. A final lone
pass would be unconfirmed. No pointwise comparison on unmatched grids.

## Native replay

[Run declaration](run.yaml) and [input hashes](results/inputs.json) bind
the existing `dose-small-wide-43` source, tokenizer and exact-output panel.
The runs used study commit `f268047b10de2b367104e5b65bea006d3365592d`
on Model Lab public base `fa7dd2eee06b2172e95992503d14940229e62cda`.
The local diff from that base changes corpus authoring tools and docs,
not the trainer, model, evaluator, packing or optimizer for these prebuilt
inputs. A clean public replay has not yet been verified. The archived
source, tokenizer fit artifacts and panels are not in this PR: the
declaration and commands require the same local input bytes and are not
a from-clone reproduction. Do not substitute a new tokenizer or a
newly sampled panel and call it a replay.

With the bound files in `work/inputs/`, the matching tokenizer manifest
alongside the tokenizer, and an Intel-independent ROCm BF16 runtime
profile in `STUDY_RUNTIME_PROFILE`:

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab data prepare run.yaml
for INIT in 73 79; do
  klab config derive run.yaml --set "seed=$INIT" --output "init-$INIT.yaml"
  klab train "init-$INIT.yaml" --require-prepared --run-id "mol-lookup-init-$INIT" \
    --runtime-profile "$STUDY_RUNTIME_PROFILE" --stop-after-step 1
done
for CELL in 73-83 73-89 79-89 79-83; do
  INIT=${CELL%-*}; ORDER=${CELL#*-}
  CP=$(find "work/runs/mol-lookup-init-$INIT/checkpoints" -maxdepth 1 -type d -name 'step_00000000_gen_*' -print -quit)
  test -n "$CP"
  klab checkpoint verify "$CP" --json
  klab config derive run.yaml --set "seed=$ORDER" --output "order-$ORDER.yaml"
  klab train "order-$ORDER.yaml" --require-prepared --run-id "mol-lookup-$CELL" \
    --runtime-profile "$STUDY_RUNTIME_PROFILE" --promote "$CP"
done
```

For each run and every actual retained generation, `klab checkpoint verify
"$CHECKPOINT" --json`, then run the native scorer:

```sh
klab eval "$RUN" --runs-dir "$PWD/work/runs" --checkpoint "$CHECKPOINT" \
  --backend cpu --answers work/inputs/panel.json
```

Check the exact-generation receipt against the archived pair map. No
ranking, choice reveal, or score interpolation. See [results](RESULT.md).
