# Same corpus and endpoint budget, different learning trajectories

The four runs each completed 4,096 updates and 786,432 supervised targets
in 12U128 seconds of observed run time. The packed train and validation
arrays and masks were byte-identical across all four. Native checkpoints
confirmed that both children of each initialization started with exactly
its weights. CPU greedy generation scored every retained checkpoint.

| Initial weights | Example order | First sustained familiar-format pass: interval in updates | Confirmed at update | Familiar format /24 at 4,096 | New label combinations /24 at 4,096 | New labels and renamed variables /24 at 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 83 | (256, 768] | 1,280 | 24 | 24 | 12 |
| 73 | 89 | (2,560, 3,072] | 3,584 | 23 | 4 | 1 |
| 79 | 83 | (256, 768] | 1,280 | 24 | 17 | 8 |
| 79 | 89 | (256, 768] | 1,280 | 24 | 24 | 14 |

Changing only the order from 83 to 89 changed the endpoint by
**ºw^~)Þv20** pairs from start 73 and **+7** from start 79 on the new-label
slice, with names kept familiar. All starts were near the ceiling
on the primary familiar-format endpoint. Order 89 delayed the
observed sustained familiar-format pass for start 73, but both
orders crossed within the same saved interval for start 79.
Three cells had 512-update intervals shifted by an early
best-validation save. We used crossings bracketed by actual
checkpoints, with no interpolation or selection of layer metrics.

This is a controlled interaction **in these four cells** on the
fixed development panel, not a population estimate or evidence of
a different internal mathematical circuit. The fixed panel tests
behavior on a constrained family of synthetic programs; it does not
verify general Python competence. Same-cell replay variance is not
measured. Renaming remains a substantial challenge even for the
best of the four cells; no architecture or size change follows.

[Input and packed-array anchors](results/inputs.json) |
[All verified checkpoint scores and receipt digests](results/readout.json).

## Fresh prompts, same four checkpoints

Rescored the four update-4,096 endpoints with native CPU generation.
The panel and rule were fixed before scoring. Each slice has 64
value-swap pairs (32 bindings and 32 list indexes, balanced across the
four positions). Both programs in a pair must be answered exactly.
The 256 prompts had no exact match in the training source or the old
full panel. All names are familiar, including in the new-label slice.
Every endpoint identity matched the corresponding original receipt.

| Start | Order | Familiar combinations /64 | New combinations /64 | New binding /32 | New indexing /32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 83 | 64 | 64 | 32 | 32 |
| 73 | 89 | 62 | 8 | 4 | 4 |
| 79 | 83 | 64 | 37 | 21 | 16 |
| 79 | 89 | 64 | 64 | 32 | 32 |

The signed changes from order 83 to 89 were **-56/64** at start 73
and **+27/64** at start 79 on recombined labels. Both exceeded the
preregistered 7-pair cutoff in the specified directions, and neither
effect was confined to one task. Familiar-combination changes were
-2/64 and 0/64. This checks robustness to newly sampled prompts
from the same task, not to new training trajectories or domains.
[Panel, checkpoints, and paired outcome counts](results/fresh-endpoints.json).

## Exploratory: align the original curves by an observed milestone

For start 73, compare each order's first saved checkpoint at or above
the familiar-format threshold on the original development panel, then
compare 1,024 updates later in each trajectory. This is independent
of the fresh endpoint readout above.

| Relative milestone | Order 83: absolute update, familiar /24, new /24 | Order 89: absolute update, familiar /24, new /24 |
| --- | --- | --- |
| First observed threshold pass | 768, 23, 20 | 3,072, 22, 1 |
| 1,024 updates later | 1,792, 24, 21 | 4,096, 23, 4 |

Aligning on the same familiar-learning milestone did not remove the
difference in new-label transfer on this panel. These are saved
milestones, not exact threshold crossing times or evidence of distinct
internal mechanisms. A run could catch up after the measured budget.
The fresh panel was frozen at the four endpoints; no new intermediate
checkpoints were scored on it.
