# Capacity rule acquisition from scratch

Can a native decoder learn to accept a one-slot request when and only when a
nonnegative free-slot count is positive? The old capacity weights were not
recovered; this is a new B70 baseline, not a reproduction of the old ROCm
bootstrap/continuation or of the frozen inequality probe.

The generator fixes training to 12 wordings with counts 0, 1 and 2. Eight held-out
wordings and different object names are crossed with counts 1, 2, 3 and 7,
each with its matched zero-count prompt. The zero prompts repeat by design
for the different contrasts, so the pair totals are not independent samples.
Train only on the training split, rendering both answer orders. A scored
pair needs the zero and positive decisions right in both answer orders;
ties fail. The cutoff is at least 7/8 pairs in each count slice at update
1,024. Saving update zero and the intermediate points allows us to separate
acquisition from a favorable endpoint. The choice scorable here is not
free generation, and two-operand composition is not trained or scored here.

## Native replay

The measured B70 runtime source is recorded in [model-lab-commit.txt](model-lab-commit.txt).
The public [Model Lab revision](https://github.com/supernovae/model-lab/tree/6b488cbdbc7796ed57d0d386e35608e60de0acbe)
rebuilt the declarations, rendered input and tokenizer byte for byte,
and passed native data preparation. The repetition arm of the [matched wording study](WORDING.md) reran
the baseline on that public revision. Its weight shards were byte-identical
at updates 0, 256, 512 and 1,024, and all three nonzero checkpoints had
identical per-item development scores. [Replay receipt](results/public-b70-replay.json).
A B70 replay requires a local XPU runtime alias. First open a separate
[frozen replay worktree](REPLAY.md), then run the commands from its
capacity-acquisition directory:

```bash
python3 generate.py
export KLAB_WORK_DIR="$PWD/work/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab data prepare-decisions --train work/panels/train.decisions.jsonl \
  --validation work/panels/development.decisions.jsonl --seed 17 \
  --rotate-train-options --output work/decision-chat
klab tokenizer train tokenizer.yaml
klab data prepare capacity-b70.yaml
klab train capacity-b70.yaml --require-prepared --run-id capacity-control-43 \
  --runtime "$XPU_RUNTIME"
for step in 00000000 00000256 00000512 00001024; do
  CHECKPOINT=$(find "$PWD/work/runs/capacity-control-43/checkpoints" \
    -name "step_${step}_*" -type d -print -quit)
  klab checkpoint verify "$CHECKPOINT" --json
  klab eval capacity-control-43 --runs-dir "$PWD/work/runs" \
    --checkpoint "$CHECKPOINT" --backend cpu \
    --decisions work/panels/development.decisions.jsonl > "work/eval-$step.json"
done
python3 summarize.py work/panels/development.decisions.jsonl work/eval-*.json
```

## Read the capability curves separately

Record observed supervised targets and wall time to the first passing saved
checkpoint that stays above threshold at subsequent saves. A result
that never qualifies is unobserved at this budget, not an estimate of the
minimum parameter count. Keep separate scores for:

- **Memory:** seen facts and their retention.
- **Binding:** familiar values with a held-out reassignment.
- **Abstraction:** a single rule on held-out wording, identities or inputs.
- **Composition:** each atom in shared context, then the joint truth table.
- **Expression:** exact unconstrained output rather than ranking legal options.

Those curves may cross. A new width, depth or memory arm needs a matched,
qualified comparison on the specific capability it claims to improve.

## Seed 43, one B70 (screen complete)

| Supervised targets | Count 1 | Count 2 | Unseen count 3 | Unseen count 7 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0/8 | 0/8 | 0/8 | 0/8 |
| 32,768 | 0/8 | 0/8 | 0/8 | 0/8 |
| 65,536 | 0/8 | 0/8 | 0/8 | 0/8 |
| 131,072 | 1/8 | 1/8 | 1/8 | 0/8 |

The endpoint scored 24/24 same-wording and same-count fit pairs
across both answer orders. The held-out gate did not pass; no
composition result or minimum parameter count follows. Separate
changes in wording from changes in positive count with this frozen
model before considering another training run.

[Seed 43 trajectory](results/seed43-result.json) |
[Training-fit score](results/seed43-train-fit.json) |
[Rebuilt input digests](results/public-replay-sha256.txt).

### Frozen count-versus-wording check

With training names and wording held fixed, unseen counts 3 and 7 each
got **6/12** strict pairs on the same endpoint. This recovers some of the
signal lost on new wording and names, but **does not qualify the rule
even within the familiar wording**. Conversely even the seen counts
got only 1/8 each on fresh wording and names. Both axes matter in this
screen; neither is an identified architectural bottleneck. Skip joint
scoring and do not scale this configuration on fit alone.

Using the verified step-1,024 checkpoint:

```bash
python3 generate-diagnostic.py
klab eval capacity-control-43 --runs-dir "$PWD/work/runs" \
  --checkpoint "$CHECKPOINT" --backend cpu \
  --decisions work/panels/known-wording-new-counts.decisions.jsonl \
  > work/known-wording-new-counts.json
python3 summarize.py --known-wording-diagnostic \
  work/panels/known-wording-new-counts.decisions.jsonl \
  work/known-wording-new-counts.json
```

[Diagnostic counts](results/known-wording-result.json).

See [the completed matched wording comparison](WORDING.md#measured-result) for the qualification decision.
