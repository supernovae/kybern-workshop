# Strong order effects repeat; the sign reversal does not

The eight new native ROCm runs all passed the familiar-lookup control.
At the same 4,096 updates and 786,432 supervised targets, order changed
free exact output on novel label combinations by up to 41 of 64 pairs.
These are the **same public corpus**, not merely the same exposure size.
Within a start each order used the same verified step-zero weights,
and every applied batch matched the independently generated trace.

| Start | Familiar pairs: 113 → 127 (/64) | Novel pairs: 113 → 127 (/64) | Novel delta |
| ---: | ---: | ---: | ---: |
| 101 | 64 → 61 | 1 → 0 | -1 |
| 103 | 64 → 64 | 64 → 23 | -41 |
| 107 | 64 → 64 | 64 → 26 | -38 |
| 109 | 64 → 64 | 51 → 53 | +2 |

The [frozen gate](FROZEN-GATE.md) required a gain and a loss of at least
seven pairs in different starts. Every run cleared 54/64 familiar at the endpoint. Two starts had large
novel losses and the only gain was +2. We reproduced strong sensitivity
to the training path, not the reversal. This does not show a universal
best order or isolate batch membership from chronology.

## Acquisition before the endpoint

The first sustained familiar pass is bracketed by saved checkpoints,
then confirmed 512 updates later. Novel counts are measured on the same
frozen panel at the specified saves, not interpolated.

| Start × order | First sustained familiar pass (updates) | Novel pairs at 512 → 1,024 → 2,048 → 4,096 (/64) |
| --- | --- | --- |
| 101 × 113 | (0, 512] | 1 → 0 → 1 → 1 |
| 101 × 127 | (3,072, 3,584] | 0 → 0 → 0 → 0 |
| 103 × 113 | (512, 1,024] | 0 → 41 → 64 → 64 |
| 103 × 127 | (1,536, 2,048] | 11 → 8 → 17 → 23 |
| 107 × 113 | (1,536, 2,048] | 5 → 13 → 56 → 64 |
| 107 × 127 | (512, 1,024] | 0 → 8 → 13 → 26 |
| 109 × 113 | (1,536, 2,048] | 2 → 4 → 41 → 51 |
| 109 × 127 | (0, 512] | 9 → 41 → 57 → 53 |

For start 103, order 127 looked better at update 512 on both ordinary
training loss (0.060 vs. 0.253) and broad validation loss (7.844 vs.
8.474 nats/target). It also led in familiar exact pairs (52 vs. 3)
and novel exact pairs (11 vs. 0). Yet it finished with 23 novel pairs,
against 64 for order 113. This is a counterexample to choosing an early
winner from those readouts at that checkpoint, not an independently
validated alternative predictor.

The [exploratory gradient screen](diagnostics/GRADIENT.md)
also cautions against picking a run by a single cosine. Early alignment
favored both eventual winners with large order differences, but the
highest cosine belonged to a run that scored zero. No early signature is
validated on unseen trajectories.

## Runtime and readout checks

- **Exact replay:** A second 101 × 113 run on the same ROCm card matched
  all nine checkpoint weight files, all nine sets of free responses and
  all 4,096 batches. The state files have different run metadata. Deserialized optimizer tensors, schedule, random state, cursor and counters matched at every save. The replay is not a new start.
- **Pilot panel bridge:** Saved pilot cells on the new confirmation
  panel gave 64→8 and 35→64.
  The new panel still measures the earlier sign reversal on the old
  weights, so a change of panel alone does not account for the difference.
- **Separate B70 bridge:** One B70 repeated start 103 with the exact same
  step-zero weight bytes, prepared inputs and both applied traces. It
  gave 64→64 familiar and
  28→21 novel, rather than the ROCm
  64→23 novel. The direction was the same, but its magnitude did not
  transfer. Do not pool hardware backends as interchangeable replicates.
- **Ranking is not exact output:** [Scoring the actual wrong
  continuations](diagnostics/README.md) confirms why even six candidates
  can overstate expression. The diagnostic is post hoc and does not
  change the frozen gate.

[Full compact receipts and acquisition scores](results/crossed-lookup.json).
The public rebuild reproduced the original source bytes, both tokenizer
files, and all four packed arrays. No new Model Lab engine was needed.

## Next discriminating test

Before changing batch chronology or expanding the population, replay
the original positive order contrast (start 79, orders 83 and 89) on
the current public recipe, exact data and common save schedule. First
verify the recreated step-zero weights against the pilot. This tests
whether the earlier positive phenotype itself can be recreated, rather
than assuming new seeds, schedules, or runtime changes are equivalent.
If it survives, compare both sets of schedules on fresh matched starts;
if not, reconcile the runtime/data-path difference before increasing
the number of models. This is not an architecture recommendation for
DarkMatter.
