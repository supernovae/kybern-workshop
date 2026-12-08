# The same order switch helps one start and hurts the other

The [positive-anchor replay](POSITIVE-ANCHOR.md) and
[eight-cell confirmation](RESULT.md) used different starts and orders.
The reciprocal test fills the four missing cells, so both starts see
both pairs of orders on the same ROCm card, corpus and budget. Within a
start every run has the same verified initial weights. For any fixed
order, both starts consumed the same independently audited sequence of
4,096 batches and 786,432 supervised targets.

| Start | Order | Source | Novel at 512 → 1,024 → 2,048 → 4,096 (/64) | Familiar at 4,096 (/64) |
| ---: | ---: | --- | --- | ---: |
| 79 | 83 | Reused replay | 10 → 16 → 30 → 35 | 64 |
| 79 | 89 | Reused replay | 17 → 56 → 61 → 64 | 64 |
| 79 | 113 | New reciprocal | 3 → 4 → 22 → 19 | 64 |
| 79 | 127 | New reciprocal | 3 → 35 → 32 → 44 | 64 |
| 103 | 83 | New reciprocal | 3 → 6 → 15 → 27 | 64 |
| 103 | 89 | New reciprocal | 0 → 14 → 34 → 54 | 64 |
| 103 | 113 | Reused confirmation | 0 → 41 → 64 → 64 | 64 |
| 103 | 127 | Reused confirmation | 11 → 8 → 17 → 23 | 64 |

- **83 → 89 helped both:** +29 at start 79 and +27 at start 103.
- **113 → 127 crossed:** +25 at start 79 and −41 at start 103.
  The signed effects differ by 66 pairs on this panel.

All eight cells scored 64/64 on familiar pairs. This meets the locked
crossing threshold of at least seven novel pairs in each direction
under the **same order switch**. These are two chosen starts, not a
random sample. This result does not change the original four-start
confirmation's failed gate or estimate how often to expect a reversal.
The corpus and actual target budget are equal; they do not by themselves
determine this lookup outcome. Membership and chronology still differ
between schedules 113 and 127.

[Verified score and trace receipts](results/reciprocal-schedules.json).

## Next: permute complete batches without changing their contents

[Intact-batch chronology results](CHRONOLOGY-RESULT.md) ·
[Exact reproduction commands](CHRONOLOGY-REPRODUCE.md).

Schedule 113 is a common reference because 113→127 was the swap that
crossed. Materialize all 4,096 applied batches in order 113, with each
batch's examples, masks and row order fixed. Repack them into one stream
through the native loader. Reproduce each reference run's checkpoint
weight bytes before interpreting its treatment.

The intervention preserves the first 64 updates, including warmup,
and permutes intact batches inside fixed windows of 256 updates. It
does not move a batch across a window or change its contents. Use the
same permutation at both starts, the same optimizer config and the
same evaluation grid. A change of at least seven novel pairs with
both familiar controls still at 54/64 or better demonstrates a
material chronology effect for this intervention. Record both signed
effects even if only one crosses the threshold. The exact per-position
learning-rate schedule stays fixed, but a batch may move to a different
learning rate inside its window. This does not yet distinguish
learning-rate placement from optimizer-state effects, prove a universal
mechanism, or establish that chronology explains the 113→127 reversal.
