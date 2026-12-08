# Value binding: choose a value without inventing its spelling

[Mathematics of Learning](../../README.md) | [Motivating lookup study](https://github.com/supernovae/kybern-workshop/pull/196)

Can a model select a value from scoped state, and can it emit that
value exactly? These questions need separate readouts. The earlier
lookup study found that familiar off-list names could outrank the
correct novel value even when a four-choice list score was high.

## What the fixture establishes

The same four keys can map to different opaque strings in each world.
A group has a base, a decisive edit that swaps the queried value, and
a sham edit that swaps only two other values. Each variant shows the
same four values. The 32 calibration and 32 development worlds share
key names and label prefixes, but neither whole values nor suffixes
cross the split. Every world has four different suffixes. The base
query-key/prefix marginal is balanced in each split. A JSON dictionary
lookup resolves **96/96** development cases and all **32/32** groups:
the decisive edit changes the answer and the sham does not.

- [Typed decisions](eval/development.decisions.jsonl) test value
  selection by choice letter. Rendering all rotations in calibration
  produced 96 examples of each target letter, and decoding each letter
  through its row's option map returned the exact reference value.
- [Free emission](eval/answers.json) asks for the literal string.
  [Visible ranking](eval/visible-ranking.json) compares those same
  prompts against all four in-state options.
- [Foil ranking](eval/foil-ranking.json) also allows two familiar
  calibration values for each of the four prefixes, without selecting
  by the expected answer. All panels share development IDs.

The literal panels are for a **literal-trained** compatible checkpoint;
the letter-trained smoke model below does not qualify as a control for
literal output. The deterministic option-map result is a reference,
not a prediction made by a language model.

## Rebuild and run the recorded CPU smoke

Install public [Model Lab at this pinned revision](https://github.com/supernovae/model-lab/tree/6b488cbdbc7796ed57d0d386e35608e60de0acbe)
with its CPU dependencies, activate it, and run these commands from
this recipe directory in a fresh Workshop clone:

```bash
mkdir -p work
export KLAB_WORK_DIR="$PWD/work/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab data prepare-decisions --train eval/calibration.decisions.jsonl \
  --validation eval/development.decisions.jsonl --seed 17 \
  --rotate-train-options --output work/decision-chat
klab tokenizer train tokenizer.yaml
klab data prepare calibration-cpu.yaml
klab train calibration-cpu.yaml --require-prepared --run-id binding-smoke
CHECKPOINT=$(find "$PWD/work/runs/binding-smoke/checkpoints" \
  -name 'step_00000032_*' -type d -print -quit)
klab checkpoint verify "$CHECKPOINT" --json
klab eval binding-smoke --runs-dir "$PWD/work/runs" --checkpoint "$CHECKPOINT" \
  --backend cpu --decisions eval/development.decisions.jsonl > work/decisions.json
```

A fresh CPU replay used only these declarations, regenerated the
same rendered data and tokenizer bytes, trained 32 updates (1,024
applied targets), verified the checkpoint, and scored all 96 items:
**20/96** correct, versus 24/96 chance expectation. This qualifies the
procedure, **not learned binding**. No GPU, checkpoint download,
training corpus download, or Workshop-specific runner was needed.
[CPU rebuild and oracle receipt](results/cpu-rebuild.json).

For a literal-trained run, use the same three literal panels via
`klab eval --answers` or `klab eval --ranking` with its own run and
checkpoint. Require a changed answer on the decisive edit and the
unchanged correct answer on the sham, not just a high average.

## Can the larger control learn the binding rule?

One B70, seed 43, 384-wide five-layer decoder and the same data and
tokenizer. The pre-result gate required at least 77/96 development
items and 24/32 complete groups correct in **both** option orders.

| Applied targets | Canonical calibration, both orders /96 | Held-out worlds, both orders /96 | Held-out complete groups /32 |
| ---: | ---: | ---: | ---: |
| 32,768 | 19 | 3 | 0 |
| 65,536 | 41 | 10 | 0 |
| 131,072 | 37 | 13 | 0 |

At the endpoint the model was wrong on 65/96 development items in
the original order, with mean confidence 98.3% on those errors.
That confidence normalizes over the four legal choices. It is not
evidence of knowing the rule.

The low calibration score mixes two kinds of inputs. Only 21 of
96 canonical calibration option orders were actually used in training.
With the [exact trained option orders](eval/exact-seen-order.decisions.jsonl),
the model got **96/96** in both cyclic orders. When the same familiar
values and option orders were kept but reassigned among
[the same keys](eval/known-values-novel-map.decisions.jsonl), it got **3/32**
in both orders. That isolates failure on fresh bindings without
requiring any novel value spelling. The assay did not qualify;
additional steps or model size are not justified by this result.

See [trajectory](results/positive-control-43.json),
[frozen-checkpoint diagnosis](results/frozen-prompt-diagnosis.json) and
[the training declaration](positive-b70.yaml). Build the same data and
tokenizer as above, then use `klab data prepare positive-b70.yaml`
and `klab train positive-b70.yaml --require-prepared --run-id binding-positive-43 --runtime "$XPU_RUNTIME"`.
Run the same native decision eval on each diagnostic declaration and
checkpoint. This is a letter-selection result, not free-emission evidence.

## Does seeing four times as many worlds help at fixed exposure?

The expanded arm used the original 32 worlds plus 96 new ones (384
versus 1,536 rendered training rows). It shared byte-identical
initial weights and validation inputs with the 32-world arm, the
same tokenizer, seed, 9.79M-parameter model, GPU and optimizer
schedule, and 128 supervised targets per update. This trades repeat
exposure for coverage; it does not estimate the effect of more
distinct worlds at an unchanged repeat count.

| Applied targets | 32 worlds: held-out items /96 | 128 worlds: held-out items /96 | Complete held-out groups /32 (32 vs. 128 worlds) |
| ---: | ---: | ---: | ---: |
| 32,768 | 3 | 0 | 0 vs. 0 |
| 65,536 | 10 | 0 | 0 vs. 0 |
| 131,072 | 13 | 8 | 0 vs. 0 |

All entries require correctness in both tested option orders.
At the endpoint the expanded arm got 50/96 on exact trained forms,
versus 96/96 for the smaller pool; all 96 forms were present in both
training sets. On the 32 familiar-value rebindings it got 0/32
versus 3/32. Wider coverage at this fixed budget did not qualify the
assay or accelerate held-out acquisition for this seed. It also
weakened recall of the original forms. This does not establish that
diversity hurts learning generally, or a capacity floor.

**Decision:** Close this calibration branch. Do not sweep size,
duration or diversity on this assay without a new basis for a
learnable control. Keep exact lookup and novel binding separate
when assessing a model; a successful typed lookup can also be
implemented without training.

[Exact expanded training cases](eval/calibration-128.decisions.jsonl) |
[Matched trajectory and checkpoint receipt](results/world-coverage-43.json)

After training the tokenizer from the original calibration stream
as above, run from this directory:

```bash
klab data prepare-decisions --train eval/calibration-128.decisions.jsonl \
  --validation eval/development.decisions.jsonl --seed 17 \
  --rotate-train-options --output work/decision-chat-128
klab data prepare positive-128-b70.yaml
klab train positive-128-b70.yaml --require-prepared \
  --run-id binding-128-worlds-43 --runtime "$XPU_RUNTIME"
for step in 00000256 00000512 00001024; do
  CHECKPOINT=$(find "$PWD/work/runs/binding-128-worlds-43/checkpoints" \
    -name "step_${step}_*" -type d -print -quit)
  klab checkpoint verify "$CHECKPOINT" --json
  klab eval binding-128-worlds-43 --runs-dir "$PWD/work/runs" \
    --checkpoint "$CHECKPOINT" --backend cpu \
    --decisions eval/development.decisions.jsonl > "work/development-$step.json"
done
```

To reproduce both-order scores, compare the unique maximum in each
of the two probability maps against the declared option. Near-ties
(relative tolerance 1e-8, absolute tolerance 1e-10) fail. A complete
group requires its base, decisive and sham rows to all pass. The CPU
smoke above verifies the pipeline; these results are measured on the
B70 training runtime, not claimed as a bitwise CPU replay.
