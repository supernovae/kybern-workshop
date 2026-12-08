# Batch chronology still matters at a flat learning rate

This ROCm control uses the same start-79 weights, exact optimizer batches,
warmup, and 786,432 targets as the [intact-batch comparison](CHRONOLOGY-RESULT.md).
Both arms used the same AdamW recipe, with only the learning-rate floor
raised to the existing 0.001 peak. The first 16 updates warmed up as
before. Every change of batch position occurred at a fixed 0.001.
The applied-batch receipts matched the earlier runs for each arm, and
the full optimizer-group learning-rate traces matched across the pair.

| Order | Novel exact pairs at 512 → 1,024 → 2,048 → 4,096 updates (/64) | Familiar pairs at 4,096 (/64) |
| --- | --- | ---: |
| Reference | 18 → 45 → 52 → 64 | 64 |
| Reordered | 3 → 9 → 19 → 33 | 63 |

The same shuffle **helped by 37 pairs under cosine decay and hurt by
31 at a flat rate**. Moving a batch to a different scheduled rate is not
necessary for a chronology effect. The difference between schedules does
not identify whether early timing, later timing, curvature, or AdamW
state was responsible, and it does not estimate a population effect.

[Verified score, batch and learning-rate fingerprints](results/flat-lr.json).

## Reproduce

Use [the intact-batch recipe](CHRONOLOGY-REPRODUCE.md) and the same start-79
donor, prepared streams and backend. Before training, derive both native
run configs with:

~~~sh
for arm in reference chronology; do
  "$STUDY_PY" -m klab config derive "$arm.yaml" \
    --set optimizer.floor=0.001 --output "flat-$arm.yaml"
done
~~~

Use these configs in the existing train and eval commands with run IDs
`flat-chrono-79-reference` and `flat-chrono-79-chronology`. In the read-only
update observer, also record the applied metric `optimizer/learning_rate`
and each optimizer group's `lr` and `lr_multiplier` after accepted
updates. Check that update j ≤ 16 uses `0.001 * j / 16`, later updates use
`0.001`, each group uses that rate times its multiplier, and the two
complete rate traces match. Compare the optimizer-visible batch traces
against the original per-arm audits.

## Next test: switch only the order after 2,048 updates

[Both switched runs finished near their first-half controls](MIDPOINT-RESULT.md).

At a flat rate the reference was ahead by 33 novel pairs at halfway.
Use the same start, warmup, batch membership and token budget. Train the
two crossed schedules: reference → reordered, and reordered → reference.
Both original streams contain the same intact batches within each half.
Verify the exact original weights and optimizer state at the switch,
and all 4,096 applied batch fingerprints in each crossed arm. The two
existing full runs are the no-switch controls.

Compare the predeclared held-out novel exact score at update 4,096,
requiring each arm to score at least 54/64 familiar. Anchor endpoints are
64 and 33 novel pairs. Call a crossed score within six pairs of an anchor
a match; report intermediate or asymmetric scores as such. If both
crossed runs follow their first halves, the earlier training history
dominates this contrast. If both follow their last halves, late
reordering can rescue or erase the effect at this budget. A mixed result
does not support either simple rule. This is a focused causal test of a
schedule intervention, not a validation of an early predictor across
independently trained models.

