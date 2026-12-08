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
values and option orders were kept but assigned to
[new keys](eval/known-values-novel-map.decisions.jsonl), it got **3/32**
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
