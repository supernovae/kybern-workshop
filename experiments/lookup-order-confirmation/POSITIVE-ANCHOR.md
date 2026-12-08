# The original positive order contrast replays exactly

On the current public recipe, recreating start 79 and switching from
order 83 to 89 again improved novel exact lookup from **35/64 to
64/64** on the confirmation panel. Both orders got 64/64 familiar
pairs. The same held-out panel was used for the archived and rebuilt
runs; this is independent execution of a selected pilot contrast, not a
fresh initialization or a prevalence estimate.

The rebuilt start and each corresponding archived end had identical
weight bytes. The end-of-run exact responses also matched the archive in
both arms. The current runs independently verified every applied batch
and used a common 512-update save cadence, with 4,096 total updates and
786,432 supervised targets. The archived saves were not on the same
cadence, so no intermediate weight-file equality is assumed.

| Start 79, order | Novel @ 512 | Novel @ 1,024 | Novel @ 2,048 | Novel @ 4,096 | Familiar @ 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 83 | 10 | 16 | 30 | 35 | 64 |
| 89 | 17 | 56 | 61 | 64 | 64 |

[Per-checkpoint receipts](results/positive-anchor.json). The archived
gain does not require the old recipe, save cadence or scoring panel.
The replay only establishes that for this start and these two orders.
It does not separate initialization from schedule choice in the new
contrast or establish that chronology alone caused the gain.

## Reproduce

Use the [public input reconstruction and native audit](REPRODUCE.md).
For the two cells, derive `anchor-79.yaml`, `anchor-83.yaml` and
`anchor-89.yaml` from `run.yaml` by setting only `seed` to the
corresponding number. Generate the step-zero donor with `--stop-after-step 1`
and promote its verified initial checkpoint into both native training
runs so each starts with a fresh optimizer. Generate and verify all
4,096 batch hashes for orders 83 and 89 as shown in the same recipe.
Score the exact-answer panel at the common checkpoint grid and apply
the published strict pair membership. Compare the endpoint weight hashes
and exact responses to the compact receipt above.

## Follow-up: cross the old and new schedules at both starts

[Results of the reciprocal schedule test](SCHEDULE-BRIDGE.md).

Keep starts 79 and 103 fixed, and use orders 83, 89, 113 and 127 with each.
The existing cells cover 79 on 83/89 and 103 on 113/127; train only the
four reciprocal cells. Apply the same audited stream, runtime and
budget. This yields two matched order contrasts within each start.

Interpretation was set before the new cells trained: opposite changes
of at least seven strict novel pairs under the **same** order swap
support a start-by-schedule interaction in these two starts, provided
all cells retain at least 54/64 familiar pairs. Agreement on direction
across both starts favors a schedule effect for that pair, not a global
best schedule. These are two deliberately chosen starts in one lookup
assay, not random population draws. Sample new starts only if the
reciprocal result warrants it, and keep membership versus chronology
as a separate causal contrast.
