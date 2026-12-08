# Reusing a learned inequality predicate

The historical single-capacity warmup comparison reported qualified
checkpoints, but its exact endpoint payloads could not be located in the
configured and retained research stores. This probe uses two available
fixed-inequality checkpoints instead. The
[prior binding check](../../../darkmatter/capability-directed/results/rocm-synthetic-recall.md#exact-binding-before-a-fixed-state-decision)
qualified their standalone XOR prompt on its own development panel.

For 12 fresh ticket wrappers, cross the 16 possible four-bit inputs. Ask
whether the two bits differ in each pair alone; ask about each pair with
both pairs in view; and ask for the conjunction of the two answers in one
response. The output is free generation of 0 or 1, with no answer-option
order to vary. The grid crosses operand order and side. Compare with the
exact AND of the two atomic model answers and with the exact AND after
projecting each pair into the familiar standalone prompt. The exact
bitwise oracle passes every cell; always-zero, first-only and second-only
each get 75% on the balanced joint rows. Equal total ones distinguish
0101 (both differ) from 0011 and 1100 (neither differs).

## Results

| Seed | Standalone /48 | Both atomics correct in context, 00 / 01 / 10 / 11 (each /48) | Direct joint correct by cell (each /48) | Project then AND /192 | Whole joint truth tables /12 |
| --- | ---: | --- | --- | ---: | ---: |
| 43 | 48 | 48 / 0 / 0 / 0 | 48 / 48 / 48 / 0 | 192 | 0 |
| 47 | 38 | 48 / 0 / 0 / 0 | 24 / 4 / 25 / 43 | 142 | 0 |

Seed 43's 75% joint score is the always-zero rule. Seed 47 fails the
fresh standalone gate. Neither can reliably select the named atomic
predicate when both pairs are visible, so this does not isolate a
composition bottleneck. Exact projection plus AND recovers all 192 on
seed 43 because its standalone answers are correct; a deterministic
solver remains the reference for this finite task.

### Keep the trained atomic prompt format

The [format control](eval/format-control.json) keeps both pairs visible but
places the requested pair in the learned `Bits: ...` line and puts the
other pair in an explicitly irrelevant earlier line. It restores seed 43
from 48/192 to 192/192 with both atomic answers correct, while seed 47
gets 114/192 and still fails standalone qualification. For seed 43, the
mere presence of a second pair is not enough to explain the failure:
the failure depends on how the desired operands are identified. This
abstracts over prompt format and position together, so it does not
isolate which of those changes matters. No new learned conjunction was
tested by calculating exact AND. See [format-result.json](format-result.json).

## Replay

The [exact development panel](eval/answers.json), [frozen gate](decision.txt)
and [mapped receipts](result.json) are checked in. Run from Model Lab
revision 645cff5ce8a5b795430e7b5d257288d6a08ca187 with the retained
step-768 value endpoints from the linked study. Verify the checkpoint,
then score the exact panel, without updating weights:

```bash
klab checkpoint verify "$CHECKPOINT" --json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --answers "$RECIPE/eval/answers.json"
```

For the format-preserving comparison, use the same run and verified
generation with the exact alternate panel:

```bash
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --answers "$RECIPE/eval/format-control.json" > format-control-replay.json
```

This frozen predicate probe used no new training, GPU allocation,
checkpoint selection or final-split access. It is not a replay of the
historical capacity experiment. The missing capacity weights are a
historical reproducibility gap, not a reason to substitute other tasks
for confirmation. See [the handoff](../../STATUS.md#reproduction-debt).
