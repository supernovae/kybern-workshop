# Swapping the choices recovered some answers, short of the gate

[Stable-key study](README.md) · [Paired margin evidence](PAIRED-NATIVE-READOUT.md) · [Results](position-swap-result.json)

The weaker balanced checkpoint often moved its scores toward the right
answer without choosing it. Some of the competing preference could be
attached to a candidate's identity rather than its position. We tested
whether a fixed inference rule can remove that preference without
knowing the key-to-side map.

## Same key and hint, other choice order

For a prompt with candidates A and B, compute the native mean score of
the displayed left minus the displayed right candidate. Swap only the
two candidates, preserving the query's key and hint; measure left minus
right again. Average the two margins and act on its sign in the
**original** order. A fixed preference for one candidate identity
contributes opposite signs and cancels. A fixed preference for the left
position does not cancel, but it fails the strict groups that require
opposite decisions for different keys. The rule never uses the source
mapping or the other tag. It costs two model calls for one query and
ranks two visible answers; it does not do free generation.

Compare against the original native score and a matched two-forward
control that preserves order and flips only the irrelevant hint.
Report correct decisions jointly in both orders for all eight keys and
both hints. Reuse the 61 previously analyzed shared-prefix worlds as a
diagnostic. These are not independent confirmation worlds.

The fixed bar before scoring was 31/61 complete worlds for balanced
281, at least ten worlds better than both controls, while preserving
all 61 worlds in balanced 283. No thresholds were fitted. Ties within
0.000001 nats fail.

## Results across matching budgets

Each entry is complete worlds out of 61, shown as native / swap / hint
control. Both variants at each seed share the same initialization, so
there are two independent initializations, not sixteen.

| Specimen | Step 0 | Step 512 | Step 1,024 | Step 1,536 |
| --- | --- | --- | --- | --- |
| 281 structured | 0 / 0 / 0 | 0 / 15 / 0 | 0 / 24 / 0 | 2 / 20 / 2 |
| 281 balanced | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 15 / 0 | 4 / 26 / 5 |
| 283 structured | 0 / 0 / 0 | 0 / 6 / 0 | 0 / 19 / 0 | 0 / 0 / 0 |
| 283 balanced | 0 / 0 / 0 | 61 / 61 / 61 | 61 / 61 / 61 | 61 / 61 / 61 |

Balanced 281 improved from 4 to 26 worlds, versus five under the
hint-only control, but missed the 31-world gate. The recovery is
consistent with a removable preference on some cases. It does not
identify a circuit, and changing the second prompt does not rescue the
rest. The structured checkpoints show that the improvement need not
persist during training. The source-mapped oracle passed all worlds;
the two shortcut controls (always left, fixed lexical choice) passed
none. Batched FP32 ranking matched native singleton scores within
0.0002 nats and with identical signs. Sixteen frozen checkpoint
readouts completed in 25 seconds of local CPU wall time.

No weights changed. The only strict native acquisition transition in
these matched saves was balanced 283, already at ceiling at the first
post-start snapshot (512). Balanced 281 never met the strict native bar.
Those saves do not isolate a window in which to intervene on the
optimizer. Do not promote the decoder, tune it on these worlds, or
add more GPU runs on the basis of these outcomes.

[Replay the diagnostic](POSITION-SWAP-REPLAY.md).
