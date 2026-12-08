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
