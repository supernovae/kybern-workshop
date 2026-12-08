# Changing when intact batches arrive can reverse the outcome

Keep every optimizer batch from the common schedule-113 reference intact.
Change only its position inside a fixed 256-update window, preserving
the first 64 updates and each batch's row order, inputs and masks. The
intervention moved 4,014 positions across the 4,096-update run. Every
cell applied all 786,432 supervised targets, with identical within-window
batch multisets and no new data.

| Start | Order | Novel at 512 → 1,024 → 2,048 → 4,096 (/64) | Familiar at 4,096 (/64) |
| ---: | --- | --- | ---: |
| 79 | reference | 3 → 4 → 22 → 19 | 64 |
| 79 | chronology | 11 → 33 → 37 → 56 | 64 |
| 103 | reference | 0 → 41 → 64 → 64 | 64 |
| 103 | chronology | 0 → 5 → 6 → 1 | 64 |

The same intact-batch permutation raised novel lookup **19→56/64**
at start 79 and reduced it **64→1/64** at start 103. All four familiar
endpoints were 64/64. Both changes exceed the preset seven-pair
materiality gate. The repacked reference runs reproduced all nine
original schedule-113 weight files at both starts, and every applied
batch trace matched the intended stream.

This establishes that changing the chronology is sufficient to move
the outcome in opposite directions in these two selected starts.
It does not establish the frequency of crossover, whether chronology
explains the earlier 113→127 reversal, or a mechanism inside the
optimizer. The learning-rate curve stayed fixed across update
positions, so reshuffling can still change the rate assigned to a
particular batch. The first 64 common batches include the entire
16-update learning-rate warmup.

[Verified exact-score, weight and batch fingerprints](results/whole-batch-chronology.json) ·
[Native reproduction](CHRONOLOGY-REPRODUCE.md).

## Completed control: fix the rate after warmup

[The flat-rate comparison](FLAT-LR-RESULT.md) preserved a large
chronology effect, but changed its direction at the same start.

On start 79, repeat both streams with the same warmup and set both
the learning-rate peak and floor to 0.001. Keep the original optimizer,
initial weights, applied batch order within each arm and target
budget. Verify the applied rate and optimizer-group multipliers for
each update. A material chronology effect under the flat schedule
shows that assigning a batch a different scheduled learning rate is
not necessary in that regime. A null result does not prove the
original effect was caused only by rate placement; removing decay
changes the optimization regime. This two-run control does not
estimate a population effect.
