# Balancing the pairs rescued one start, not the recipe

The [frozen comparison](BALANCED.md) changed the candidate pairings at
the same 128 distinct training pairs, 1,536 updates and 294,912 applied
targets per run. The two new BF16 ROCm runs (`balanced-key-281` and
`balanced-key-283`) finished. The retained structured runs were rescored
on the identical fresh test using CPU native exact generation at Model
Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe`. Same-seed starting
weights matched byte for byte, and we independently verified the targets,
frozen panel IDs and every scored answer. See the [receipts](balanced-result.json).

| Seed | Pairing | Strict groups at 512 / 1,024 / 1,536 (of 256) | Endpoint exact / 1,024 | Endpoint out of list / 1,024 |
| ---: | --- | --- | ---: | ---: |
| 281 | Structured | 64 / 61 / 53 | 407 | 529 |
| 281 | Balanced | 4 / 66 / 76 | 481 | 467 |
| 283 | Structured | 60 / 65 / 68 | 363 | 559 |
| 283 | Balanced | 256 / 256 / 256 | 1,024 | 0 |

Balanced seed 283 passed at the first measured checkpoint and sustained
it. Balanced seed 281 gained only 23 strict groups at the endpoint and
did not qualify. Across the four key-pair slices seed 281 had 19/64 each,
so one bad key or assignment alone cannot explain the deficit.
This is a same-budget rescue in one seed, not a reliably better recipe
or an estimate of population success probability.

## A second generator confirms the split

We evaluated the same endpoints on 64 [new pairs](balanced-stress-pairs.json)
from a randomized matching with no finite-field constraint. They were
disjoint from both training sets and the previous evaluation contexts.
Every pair was also presented with the two candidate positions swapped,
so the answer for the same key had to follow the position. Seed 283
passed **256/256** strict groups in each orientation and all 256 joint
eight-item groups. Seed 281 passed **84/256** in each orientation, but
only **56/256** when both orientations had to be correct. This is fresh
behavioral evidence, not a second independent training replication.

The [diagnostic receipts](balanced-diagnostic.json) include both panel
hashes. Rebuild them from the declared pair list in order, enumerating
each opposite-key pair from `plan.json`, then selected side 0/1, then
hint L/R. Make a separate panel for each orientation so each stays
within the 2,000-item limit. For panel `orig` use the listed order;
for `swap` reverse each pair. Use native `klab eval --answers`, the same
prompt and answer template, item IDs
`{pair_index}-{key_pair_index}-{orientation}-{side}-{hint}`, category
`orig` or `swap`, and name `balanced-key-random-swap-v1-orig` or
`balanced-key-random-swap-v1-swap`. Serialize with schema 1,
`split: development`, `max_new_tokens: 12`, sorted JSON keys, and a
final newline.

## The weaker model often chose the right first component

For balanced seed 281, when the visible values had **different first
components**, 874/896 generated answers began with the correct one, but
only 425/896 were exactly correct. Among its 467 out-of-list answers,
449 began with the correct first component. When the two candidates
shared that component, exact accuracy fell to 56/128. That pattern
localizes the observed failure to finishing the label more strongly
than to choosing its first component. It does not yet localize the
internal computation.

A native [ranking check](balanced-suffix-ranking.json) on every fourth
context of the frozen primary panel gives a practical boundary. Seed
281 ranked both complete choices correctly under both hints in 48/64
groups when restricted to the two visible strings, versus 20/64 with
greedy exact generation. Allow every familiar suffix on each visible
first component and ranking falls to 20/64. The two-choice benefit is
available to a constrained interface, but extra search among equally
familiar competitors does not recover robust full-label selection.

To reproduce, take item IDs whose leading context index is a multiple
of four from `panel-0.json`. Create a Model Lab schema-1 `--ranking`
panel named `balanced-key-suffix-foils`. Use each original item ID and
prompt (`prefix`), its sole accepted answer (`answer`), and category
`same-prefix` or `different-prefix`. Include the sorted set of every
quoted value formed by a visible first component and any of
`mnpqrstw`. Score the same CPU endpoint, then read the native answer
log scores: a strict item beats every competitor in the selected set;
a group passes all four items. This is exploratory and leaves the
frozen exact gate unchanged.

[Frozen output readout](BINDING-READOUT.md) separates what a partial
answer can identify from what it can emit, including all shared-prefix
groups and both randomized orientations.

**Decision:** Keep seed 283 as a useful positive checkpoint and 281 as
a partially learned counterexample. Close the palette/pairing sweep
and do not start a rarity comparison on this assay. A fresh experiment
would need an explicitly qualified ordinary-default control. For
diagnostics, preserve exact generation along with component-level
scores whenever candidate strings share tokens.
