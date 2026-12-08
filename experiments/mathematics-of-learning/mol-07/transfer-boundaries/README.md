# Do the two transfer rules work independently?

A transfer can fail because its sender would fall below a minimum, its receiver
would exceed a maximum, or both. We trained a 10M decoder on the two
questions separately. Can it answer each question reliably with both rules'
inputs visible? Until it can, the untrained joint question does not isolate
composition.

## What ran

One seed (43), one Arc Pro B70, BF16, 384 wide, five layers, 12 attention heads,
1,152 FFN width, tied 320-token vocabulary, 64-token blocks, and batch size 64.
AdamW peaked at 0.001 with a 0.0001 floor and 32 warmup updates. The run
`mol-bounds-baseline-43` completed 1,024 updates. The checkpoint receipts
count applied supervised targets, not padded input positions. Training was
on local Model Lab commit `648d88e1f893768510be7447eee5361b525c04b5`.
The public CPU replay version is listed below; it matched all 1,904 XPU
ranking credits at the endpoint (not necessarily the raw log-probabilities).

The fixture enumerated the Microlab bounded-transfer oracle over initial
holdings A=7..10 and B=11..14, with each minimum 1..5 below and each
maximum 1..5 above its own initial holding. Request limit was 6; only
native actual observations were used. The oracle's source label is
`amount <= hold[source] - min[source]` and the destination label is
`amount <= max[destination] - hold[destination]`; 1 means the constraint
passes. The model saw both columns and answered only one named question at
a time. Training used 10 initial-holding families and development used
three other families. The remaining three were not materialized. The
native oracle audit checked 64 samples; the trainer consumed 6,544 examples
and validation had 1,840. See the [input receipts](results/inputs.json).

## Result

Cells below are the oracle outcomes in (source, destination) order. Each
balanced cell has 230 worlds per question. Ties do not count as correct.

| Applied targets | Source 00 / 01 / 10 / 11 | Destination 00 / 01 / 10 / 11 | Entire matched grids | Equal-total, opposite-outcome pairs |
| ---: | --- | --- | ---: | ---: |
| 65,536 | 207 / 144 / 135 / 197 | 211 / 172 / 161 / 209 | 0/13 | 0/21 |
| 131,072 | 215 / 178 / 176 / 208 | 195 / 210 / 178 / 223 | 4/13 | 8/21 |

The endpoint missed the preset gate: at least 207/230 for each primitive in
each cell and 11/13 full grids. Ranking improved, but both rules were less
reliable when their answers differed. In the 01 cell the model produced
two equal non-tied answers on 58/230 worlds; in 10 it did so on 84/230.
Those error patterns are compatible with mixing the two constraints; they
do not establish what the model represents. We did not run joint scoring
or increase model size. Checkpoint and cell counts are in
[the result](results/qualification.json).

### What changed on the matched edits?

At the endpoint, the models gave both correct answers on 16/26 source
and 21/26 destination decisive edits. The predictions also changed on
5/26 and 4/26 irrelevant edits respectively (an additional destination edge
was tied). The source rule is both less sensitive to some changes that
matter and too sensitive to some changes that should not. These counts
separate two failure modes; they do not identify the internal cause.
[Per-checkpoint edge counts](results/matched-edges.json).

## Inspect, challenge or replay

- [Atomic panel](eval/atomic.ranking.json): exact prompts, candidates and
  oracle labels for both independent questions. The answer field is
  scorer metadata, never model input.
- [World groups](eval/groups.json): the balanced IDs, matched four-cell
  grids and equal-total contrasts. A grid holds initial holdings, sender,
  amount and the two irrelevant bounds fixed while varying both relevant
  bounds. The equal-total pairs also hold the sum of the two relevant
  slacks fixed while changing the joint oracle outcome.
- [Joint panel](eval/joint.ranking.json): the declared but unscored test.
  The unseen `Check: both` also changes the query format, so a miss by
  itself would not identify a composition limit.

For each world ID in the groups file, join the `<id>/source` and
`<id>/destination` evaluation items by ID. An item passes only with
`credit == 1`; a group passes only if both items pass on every member
world. Count the balanced items by category. These are development
panels and should not be used as independent confirmation after tuning.

With Model Lab installed, run from the Workshop checkout. Supply a
Model Lab run store with the desired run, its checkpoint, and referenced
tokenizer. Use the pinned public Model Lab revision
`6b488cbdbc7796ed57d0d386e35608e60de0acbe` for the CPU replay:

```bash
R=experiments/mathematics-of-learning/mol-07/transfer-boundaries
klab checkpoint verify "$CHECKPOINT" --json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/atomic.ranking.json" > atomic-replay.json
```

A clone contains the full evaluation specification for auditing the labels
or scoring a compatible checkpoint. It does not contain the original
weights, tokenizer bundle, or a verified from-scratch recipe for the
historical run. Matching those artifacts is required to reproduce the
historical training scores, rather than run a new comparison.
