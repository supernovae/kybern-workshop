# A first component can identify a visible answer without reconstructing it

This follow-up uses the four [retained reference specimens](REFERENCE-SPECIMENS.md).
It does not train, adapt or edit a model. The primary and randomized
position-swap panels were already used for development; this is a
diagnosis on those fixed items, not a new test of population transfer.

## Give the model only the credit it earned

Read the leading `'<letter>_` from each saved completion, even if the
model never finishes a valid label. If exactly one visible candidate
has that first component, return that **visible** label; otherwise
abstain. Do not use the correct answer, key mapping or hint to do the
reconstruction. Mark a strict group correct only when all of its
items are correct. The earlier component count required a recognizable
complete label; this readout deliberately accepts unfinished text.

On the **224 groups with different first components**, results across
matched exposures were:

| Specimen | Greedy exact at 512 / 1,024 / 1,536 | Reconstruct from first component at the same updates |
| --- | ---: | ---: |
| 281 structured | 56 / 49 / 45 | 176 / 204 / 191 |
| 281 balanced | 4 / 59 / 68 | 25 / 216 / 220 |
| 283 structured | 52 / 57 / 60 | 185 / 179 / 186 |
| 283 balanced | 224 / 224 / 224 | 224 / 224 / 224 |

At the 281 balanced endpoint the rule recovered 892/896 items, with
four wrong selections. On the randomized panel, requiring both option
orders gave **56→237/244** strict groups with different first
components, seven wrong selections across 1,952 items. The shared
prefix strata had zero coverage by definition, so full-panel coverage
was 896/1,024 on the main panel and 1,952/2,048 jointly under swaps.
That coverage must not be reported as a success on ambiguous labels.
An exact source reference learned no weights: infer the side for each
tag from either training set, reject conflicts, then copy that side
in a new prompt. It got all three panels right (256/256 groups each).
It uses a source-derived tag map that the prefix-only decoder does not
have, so it is a separate reference, not evidence about what is in the
weights.

## The missing piece survives teacher forcing

On the published 64-group ranking panel, put the same first component
on all suffix foils for the correct candidate. Every candidate took
five tokens and the archived tokenizer confirmed that those alternatives
shared their complete first-component token prefix. Their common
prefix probability cancels: this measures preference for the remaining
continuation (suffix and closing token), not the chance of emitting the
correct first component. Lab's native score is a mean log probability;
the denominator is equal here.

| Endpoint | Two visible labels | Eight continuations of the correct first component | All foils |
| --- | ---: | ---: | ---: |
| 281 structured | 36/64 | 16/64 | 16/64 |
| 281 balanced | 48/64 | 20/64 | 20/64 |
| 283 structured | 40/64 | 24/64 | 24/64 |
| 283 balanced | 64/64 | 64/64 | 64/64 |

A second readout scored **every** existing shared-prefix group: 32
primary and 12 randomized, in both randomized orientations. Keep the
prompt, hint and two possible suffixes fixed while switching the tag
that determines the side. Seed 281 balanced passed **8/32** primary
groups both with two-choice teacher forcing and with all eight
suffixes, matching exact generation. On each random orientation it
got **24/48 individual items** right, but **0/24** opposite-tag pairs
and **0/12** full groups, even with just the two visible labels.
Seed 283 balanced passed **32/32** primary and **12/12** in each
orientation under both ranking rules, just as in exact generation.
Those 12 randomized groups cover only three candidate contexts, each
crossed with four opposite-tag pairs. The orientations reuse those
contexts; neither the pairs nor the orientations are independent trials.

**Decision:** Copying a uniquely identified visible value is a useful
interface on this task; generic wider decoding did not recover the
shared-prefix associations. The failing checkpoint does not expose a
reliable suffix preference at its native output on the randomized
cases. This leaves open whether its intermediate state carries usable
selection information that the output head fails to transmit. Do
not add a new training recipe or change memory architecture from this
readout alone.

The [follow-up calibration](SUFFIX-READOUT.md) confirmed the behavioral positive on 61 new shared-prefix contexts, but its label-shuffle control did not qualify the internal readout.

## Replay

[Machine-readable result](binding-readout.json) pins the input, ordering,
checkpoint and native score identities. Use Model Lab
`6b488cbdbc7796ed57d0d386e35608e60de0acbe` and follow the [archive
replay instructions](REFERENCE-SPECIMENS.md#native-replay) to create
writable `$COPY/runs`. Seven new native CPU ranking calls took about
221 seconds in total on the ROCm workstation's host CPU (4 or 8
configured math-library threads); the eighth score file and all greedy
outputs were reused. This is command wall time, excluding the earlier
training, archive transfer and aggregation. For the original 64 groups reuse the archived
`$SPECIMEN/balanced/balanced-prefix-foils.ranking.json`. The full
shared-prefix panel is [checked in](shared-prefix.ranking.json).

~~~sh
for run in balanced-key-281 balanced-key-283 stable-key-281-stable stable-key-283-stable; do
  set -- "$COPY/runs/$run/checkpoints/step_00001536_gen_"*
  [ "$#" = 1 ] && [ -d "$1" ] || exit 1
  klab eval "$run" --runs-dir "$COPY/runs" --checkpoint "$1" --backend cpu \
    --ranking "$SPECIMEN/balanced/balanced-prefix-foils.ranking.json" > "$COPY/$run-foils.json" || exit 1
  klab eval "$run" --runs-dir "$COPY/runs" --checkpoint "$1" --backend cpu \
    --ranking experiments/lookup-stable-key/shared-prefix.ranking.json > "$COPY/$run-shared.json" || exit 1
done
~~~

For each answer row, compare its score with the maximum score among
the specified competitors; ties fail. Use `balanced/quads-0.json` and
`balanced/random-stress-groups.json` in the archive to compute joint
scores. For the shared-prefix ranking, prepend `main:`, `orig:` or
`swap:` to the original item ID as declared. Filter groups to the
reported panel and complete strata before scoring; for opposite-tag
pairs, group within each quad by the identical Choices and Hint
lines. Compare checkpoint digests and item scores, not runtime paths
in the native receipt.
