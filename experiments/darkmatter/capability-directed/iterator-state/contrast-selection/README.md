# Iterator contrast selection: a matched data intervention

This asks whether **selecting answer-changing examples within a known program family** improves transfer when the same total examples, label frequencies, and token positions are available. It does not test presenting a pair in the same batch, adding a joint contrastive objective, or changing scale.

The prior [spaced requested-index experiment](../README.md#answer-changing-pair-proximity) gives this task a useful starting point: 126/128 and 128/128 exact seen answers, but 50/96 and 41/96 on renamed programs with novel values. That result is not a qualification of this new serialization. The prior [range recall controls](../../python-semantics/range-membership/README.md) did not qualify for a contrast-selection run.

## Intervention

Generate two executable iterator programs per donor pair. They have the same two index-answer mappings but distinct four-value lists. Each program has two otherwise harmless source variants, with a Python pass statement or an ellipsis expression. CPython verifies the listed answer and source behavior for each requested index and either edit. Both arms see both source variants once per family:

- **Contrast:** change the requested index and answer between variants in every family.
- **Preserve:** keep the requested index and answer fixed within a family; the other donor family gets the complementary choice. Each arm sees the same global joint counts of source variant, requested index, and exact answer-token sequence.

Donor assignment and variant order are seeded; corresponding rows use identical source text, prompt/answer widths, and loss masks. Half of the selected records are byte-identical across arms. The other half differ in the requested index and its correct answer. The unique values represented within one family intentionally differ. A gain would support this particular selection strategy, not a general claim about all kinds of contrast or a claim about co-batching.

## Frozen and independently packed on CPU

- 65,536 CPython-verified candidate rows, with both arms selecting 32,768 rows across the same 16,384 families. The generator reproduced byte-for-byte on CPython 3.14.4 with no rejected donor pairs.
- Both native packs were verified against the declared physical order. Absolute loss-mask arrays are byte-identical across arms, as are both validation arrays. Exactly six supervised tokens per row, 196,608 supervised targets per pass, **393,216** over two passes. The 256-row distance between variants is the same in both arms; zero variants share a 32-row update.
- The drafted recipes preserve the historical optimizer and 9.98M architecture for seeds 43 and 47; the exact same native row order is bound to both seeds. Each draft plans 2,048 updates and 8,388,608 nominal positions, including padding, per arm and seed. No training ran at this stage.
- Held-out data: 384 development prompts and 1,152 final prompts, divided into familiar, renamed, and renamed-plus-unseen-value slices. The new splits share no full four-value list set or any three-value subset across train/development/final. The reserved triple check excludes 1,518 eval triples from training. Development and final use distinct held-out name sets and 59 distinct novel literals each. The generator also excluded exact value-set reuse against the named prior proximity training and two prior scoring panels. Familiar slices intentionally reuse individual known values; token widths are matched across arms, not necessarily across difficulty slices. No claim of exhaustive deduplication against unlisted studies.

The native scorer accepts all three panel declarations. The strict transfer outcome is the fraction of held-out program families for which the model can emit both distinct answers and hold each answer fixed under the harmless variant. Also retain single-answer and all-three flip/preserve breakdowns, and family-level uncertainty within each seed. A query-ignoring source copier or a fixed answer cannot complete a flip; the strongest fixed answer reaches 32/1,152 final single items. Repeated triplets are not independent. Report both seeds, with the renamed-plus-novel families as the primary test and the other slices as diagnostics. Use the terminal checkpoint for the declared comparison; do not select it on final scores.

Before spending training compute, score the two retained spaced checkpoints on the edited-format positive made from the 128 original seen items. This tests whether the new harmless syntax alone breaks answers. A practical readiness threshold is at least 90% exact per variant per seed; if it fails, diagnose the serialization rather than proceeding by default. Before interpreting any eventual final comparison, verify identical within-seed initial weights and actual delivered states, and at least 90% exact recall on the 128 shared seen rows in every completed arm. A recall-gate failure is a method/learnability outcome, not evidence about transfer. Keep final prompts and keys out of training, tokenizer fitting, and checkpoint selection.

## Reproduction

The historical preparation used the pinned tokenizer, spaced training inputs, and named legacy panels as collision indexes. The original builder and preparation code are cataloged in the [artifact index](../../python-semantics/historical-artifacts.md); they are audit material, not a supported rerun workflow.

Fixture receipt SHA-256: 4f6c6fdc2814c877d9a3125cb047f0c5533284e81f3b5ff96284beefc16b314c.
Native preparation proof SHA-256: 8d6b48f1fa134a8181345164c2752c32f20ef0c64ff051c48bdf2fd88a27915e.
Historical-format positive panel SHA-256: 4059bdfd410f688842edac67ea1463f3b4e864ec8406b6e735432afe459a50cd.

## Historical edited-format control passed

Both retained spaced checkpoints verified at update 2,048 and 393,216 supervised targets. Each generated 128 answers per edit on the originally seen items without changing the query, answers, model, or scoring rule.

| Seed | Original seen (prior) | Insert pass | Insert ellipsis |
| --- | ---: | ---: | ---: |
| 43 | 126/128 | 124/128 | 117/128 |
| 47 | 128/128 | 128/128 | 126/128 |

All four edited groups clear the 90% threshold; no generations were capped. The ellipsis cost more errors for seed 43, so report that diagnostic alongside the transfer result. This qualifies the prompt format for a fixed-budget comparison on the new corpus. It does not demonstrate recall of the new training records, which has its own held-in control for every new arm, or new-family transfer. The final panel has not been run.

Aggregate evidence SHA-256: 5ddf74ef7b8cf14359119dec1f345c1c642f0e98ecd05472ada7bcf7a3f1af3c. Checkpoint weight receipts: c9c1399982bf6a749e8382d9ce4743f73eab9c11a6840b099b9c39fd9d2c2182 (43) and f4bde764329683968f2136a793d70d295d2829a926b7cd6d521a764df6070a4e (47).

## Matched terminal result: partial rename benefit, no complete-transfer gain

All four 5900X ROCm runs reached 2,048 updates and 393,216 supervised targets. Initial weight payloads matched byte-for-byte within each seed; all terminal checkpoint and expected data/mask checks passed. Every model got 128/128 on shared seen examples, so the final panel was scored once per terminal checkpoint without selecting on its scores.

| Seed | Selection | Familiar all four /96 | Renamed all four /96 | Renamed exact rows /384 | Renamed+novel all four /96 | Renamed+novel exact rows /384 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 43 | Preserve | 96 | 0 | 25 | 0 | 0 |
| 43 | Contrast | 96 | 0 | 42 | 0 | 0 |
| 47 | Preserve | 96 | 1 | 47 | 0 | 0 |
| 47 | Contrast | 96 | 1 | 119 | 0 | 0 |

The matched primary effect is 0 percentage points in each seed, **at the floor**, not evidence of equivalence or of no possible transfer benefit. On renamed cases with familiar values, contrast moves exact single-row scores by +17 and +72, and cuts length-capped outputs 34→0 and 33→1. A three-way diagnostic counts the correct original, correct flipped answer and preserved answer together; those scores move 0→1 and 5→6 out of 384. Complete-family counts do not move. At seed 47, each arm uniquely solves one renamed family, so their count tie is not an identical prediction set.

| Seed | Selection | Renamed flip pairs /384 | Renamed preserve pairs /384 | Renamed+novel capped /384 |
| ---: | --- | ---: | ---: | ---: |
| 43 | Preserve | 0 | 12 | 45 |
| 43 | Contrast | 2 | 32 | 7 |
| 47 | Preserve | 8 | 34 | 144 |
| 47 | Contrast | 8 | 108 | 22 |

All four models passed every familiar flip/preserve diagnostic. The renamed-plus-novel slice had zero correct flip or preserve pairs in either arm. This gives evidence of partial robustness with familiar output values, not reliable name-invariant abstraction and not a scaling result. The renamed and combined slices use longer unfamiliar identifiers; the evaluation did not isolate novelty from token position, and adding novel values on top of that can compound either difficulty. Before scaling, the informative follow-up is a fresh diagnostic crossing familiar/unseen names and familiar/unseen values while holding identifier token widths and positions fixed wherever possible, scoring the existing checkpoints without new training.

Final aggregate SHA-256: 543105d322c4c7ab55f676d688722997bc075636f0cb8274424fe032e420344f. The included scorer verifies step-zero payloads, checkpoint and data/mask receipts, and the shared-seen gate before using the final panel.

## Posthoc token-matched name and value probe

This is **requested-index list lookup in iterator-shaped Python**, not
prediction of an iterator cursor or proof of alias reasoning. The Python
answer key is the value at the given list index after verifying that the
iterator operations left the list unchanged.

Using the four already-trained terminal checkpoints, the separate frozen probe
crosses familiar versus new value literals with four identifier conditions.
For each of 24 families, the requested index stays fixed: one swap puts a
different value in the requested slot (the answer must flip); a second swap
exchanges only distractors (the answer must stay the same). Each pair of swaps
keeps the four distinct list values and source outline fixed. Queries are
balanced across indices 0 through 2; the two scored outputs cover 48 distinct
literals exactly once per value stratum before repetition across name conditions.
The effects below are paired within families and describe these templates and
checkpoints, not confidence intervals over training seeds.

The builder independently checked all 576 keys with CPython. The paired
prompts matched exact token identities and positions outside the edited spans,
plus edited-span token counts and answer boundaries. An independent rebuild
reproduced the three fixture files byte-for-byte. Identifiers in the renamed
roles are absent from this matched study's training programs; their component
tokens need not be novel. All novel list literals were absent from the scanned
training, development, final and historical lists recorded in the receipt.

No exact four-value set repeats any of the 31,912 scanned lists. Familiar-value triples were nearly saturated: 17,242 of 17,296 already occurred. The familiar stratum minimizes prior three-value overlaps for the chosen outputs, rather than claiming near-overlap isolation. No novel-value family shares any such triple. The novel condition replaces all four values, not just the answer.

| Values | Name change | Seed 43 preserve | Seed 43 contrast | Seed 47 preserve | Seed 47 contrast |
| --- | --- | ---: | ---: | ---: | ---: |
| familiar | familiar | 72/72; 24/24 | 72/72; 24/24 | 72/72; 24/24 | 72/72; 24/24 |
| familiar | list-only | 44/72; 12/24 | 55/72; 15/24 | 63/72; 17/24 | 65/72; 21/24 |
| familiar | iterator-only | 62/72; 19/24 | 58/72; 18/24 | 69/72; 22/24 | 72/72; 24/24 |
| familiar | both | 41/72; 8/24 | 40/72; 10/24 | 60/72; 16/24 | 66/72; 22/24 |
| novel | familiar | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 |
| novel | list-only | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 |
| novel | iterator-only | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 |
| novel | both | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 | 0/72; 0/24 |

Cells show exact individual generations, then complete fixed-index triplets.

| Values | Name change | Seed 43 preserve | Seed 43 contrast | Seed 47 preserve | Seed 47 contrast |
| --- | --- | ---: | ---: | ---: | ---: |
| familiar | familiar | 24/24; 24/24; 0/72; 0/72 | 24/24; 24/24; 0/72; 0/72 | 24/24; 24/24; 0/72; 0/72 | 24/24; 24/24; 0/72; 0/72 |
| familiar | list-only | 13/24; 14/24; 25/72; 0/72 | 16/24; 16/24; 11/72; 0/72 | 18/24; 21/24; 8/72; 0/72 | 21/24; 22/24; 6/72; 0/72 |
| familiar | iterator-only | 19/24; 19/24; 8/72; 0/72 | 18/24; 19/24; 9/72; 0/72 | 23/24; 22/24; 3/72; 0/72 | 24/24; 24/24; 0/72; 0/72 |
| familiar | both | 10/24; 12/24; 27/72; 0/72 | 11/24; 12/24; 24/72; 0/72 | 17/24; 19/24; 11/72; 0/72 | 22/24; 22/24; 5/72; 0/72 |
| novel | familiar | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 |
| novel | list-only | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 |
| novel | iterator-only | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 |
| novel | both | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 | 0/24; 0/24; 72/72; 0/72 |

Cells show correct flip pairs, correct preserve pairs, off-list answers, and completion caps.

| Contrast minus preserve (triplets) | Seed 43 wins/losses | Seed 47 wins/losses |
| --- | ---: | ---: |
| Familiar values, familiar | 0/0 | 0/0 |
| Familiar values, list-only | 6/3 | 7/3 |
| Familiar values, iterator-only | 2/3 | 2/0 |
| Familiar values, both | 7/5 | 8/2 |

Diagnostics and frozen inputs: [receipt](name-values/receipt.json), [panel (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [checkpoint-verified aggregate](name-values/summary.json), [per-case results (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [builder (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [scorer (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree). The original final panel was not rerun or changed.

**Interpretation.** Familiar names and familiar values produced 24/24 complete
triplets on all four checkpoints. With familiar values, changing the list name
alone hurt more than changing just the irrelevant iterator names in each
checkpoint. Contrast training bought some robustness in this narrower,
position-matched probe (list-only: +3 and +4 complete triplets; both:
+2 and +6). That is a posthoc finding on a different fixture, not a reversal of
the earlier frozen final outcome. When the values were new, all 1,152
generations across the four naming conditions and four checkpoints were
off-list, including all 288 with familiar names. None hit the generation cap.
This establishes a greedy copying failure here, not the absence of a latent
index signal or proof that additional parameters are necessary.

**Next decision.** Keep capacity fixed while distinguishing recognition from
generation: change one list literal at a time (requested slot versus
distractor) and compare greedy output with equal-width conditional scores
over the four in-list answers before adding more training. Use the same
list multiset in paired swaps so a preference for an intrinsically likely
literal cannot solve both cases. If ranking follows the slot and generation
does not, prioritize matched training that teaches copying of new literals.
If ranking also fails under those controls, target the lookup behavior first.
This report includes no new training and does not use the original final
panel to select a treatment.

## Conditional ranking versus greedy generation

The same four exact terminal checkpoints scored two posthoc panels: the
existing 576-row name/value factorial and a fresh 144-row mixed-list panel
(24 matched families × two value conditions × three swaps). The mixed-list
panel replaces exactly one literal with an unseen one; each family puts it
in the requested slot in one member of the base/flip pair and a distractor
slot in the other, with query and literal frequency balanced across the two
layouts. A third row swaps only distractors to test what should stay invariant.
The all-familiar control differs from its partner only by that one
substitution, with the same prompt positions and matched literal token widths.

All new keys were verified with CPython and independently rebuilt
byte-for-byte. Neither exact four-value set overlaps with the 31,960
historical and earlier-probe lists scanned. The chosen familiar controls
each share three of their four triples with that inventory; the mixed lists
share none. This is overlap control, not a claim that all familiar
subcombinations could be made new. The original training-selection final
panel was not rescored.

Ranking uses Model Lab's native teacher-forced token scoring in the pinned
ROCm runtime. It sums the next-token log probabilities of each of four exact
in-list literals, with a shared prompt and continuation width. The primary
score stops at the closing quote. Two sensitivity checks append the same
EOS token, or subtract the literal score following only a bare Result
prompt. Greedy generation retains the native first-line stop and
12-token cap. Ranking restricts the answer space; it is not open-ended
accuracy.

Each cell shows greedy exact / raw top rank / EOS top rank /
bare-prefix-adjusted top rank. Counts use individual prompts, not
independent families or seeds.

| Slice | 43 preserve | 43 contrast | 47 preserve | 47 contrast |
| --- | ---: | ---: | ---: | ---: |
| Frozen all familiar | 72 / 72 / 72 / 68 of 72 | 72 / 72 / 72 / 62 of 72 | 72 / 72 / 72 / 71 of 72 | 72 / 72 / 72 / 70 of 72 |
| Frozen all new, familiar names | 0 / 41 / 41 / 28 of 72 | 0 / 43 / 43 / 29 of 72 | 0 / 49 / 49 / 38 of 72 | 0 / 38 / 38 / 30 of 72 |
| Mixed panel, familiar control | 72 / 72 / 72 / 62 of 72 | 72 / 72 / 72 / 72 of 72 | 72 / 72 / 72 / 72 of 72 | 72 / 72 / 72 / 65 of 72 |
| Mixed panel, one new literal | 34 / 36 / 36 / 31 of 72 | 36 / 36 / 36 / 40 of 72 | 36 / 36 / 36 / 41 of 72 | 33 / 33 / 33 / 30 of 72 |
| One new, asked for the new literal | 0 / 0 / 0 / 1 of 36 | 0 / 0 / 0 / 4 of 36 | 0 / 0 / 0 / 5 of 36 | 0 / 0 / 0 / 0 of 36 |
| One new, asked for a familiar literal | 34 / 36 / 36 / 30 of 36 | 36 / 36 / 36 / 36 of 36 | 36 / 36 / 36 / 36 of 36 | 33 / 33 / 33 / 30 of 36 |

Strict triplets require the right answer before and after the required flip and after the irrelevant swap. Each cell shows greedy / raw four-choice / raw two-candidate tracking (the same two literals in all three rows).

| Slice | 43 preserve | 43 contrast | 47 preserve | 47 contrast |
| --- | ---: | ---: | ---: | ---: |
| Frozen all familiar | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 |
| Frozen all new, familiar names | 0 / 6 / 7 of 24 | 0 / 8 / 9 of 24 | 0 / 10 / 11 of 24 | 0 / 6 / 6 of 24 |
| Mixed panel, familiar control | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 | 24 / 24 / 24 of 24 |
| Mixed panel, one new literal | 0 / 0 / 0 of 24 | 0 / 0 / 0 of 24 | 0 / 0 / 0 of 24 | 0 / 0 / 0 of 24 |

Paired log-odds comparisons cancel each literal's fixed preference. Each cell shows the number of 24 families where the required swap moved log odds toward the right answer / the number where the move also exceeded the absolute movement under the irrelevant swap; then median signed and median absolute movement in nats.

| Slice | 43 preserve | 43 contrast | 47 preserve | 47 contrast |
| --- | ---: | ---: | ---: | ---: |
| Frozen all familiar | 24/24; 66.29/0.24 | 24/24; 68.01/0.21 | 24/24; 75.86/0.17 | 24/24; 46.28/0.31 |
| Frozen all new, familiar names | 22/18; 16.46/1.31 | 20/17; 17.20/1.10 | 21/16; 23.28/1.33 | 17/15; 7.78/2.20 |
| Mixed panel, familiar control | 24/24; 67.40/0.34 | 24/24; 69.70/0.29 | 24/24; 75.68/0.23 | 24/24; 47.46/0.48 |
| Mixed panel, one new literal | 23/23; 31.74/0.53 | 23/23; 36.61/0.44 | 24/24; 40.86/0.24 | 24/24; 21.08/0.40 |

Artifacts: [aggregate and identities](literal-ranking/aggregate.json), [fixture receipt](literal-ranking/mixed/receipt.json), [mixed prompts (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [builder (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [ranker (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree), [summary script (archived)](../../python-semantics/historical-artifacts.md#files-outside-the-maintained-tree).

**Decision.** The requested slot affected relative scores even when the model
could not produce its contents. With four unfamiliar literals, the intended
one ranked first on 38–49/72 familiar-name prompts, but only 6–10/24 complete
triplets. With one unfamiliar literal competing against three familiar ones,
the swap moved the odds the right way in 23–24 of 24 families per run and
outweighed the distractor swap just as often, yet the new literal never
ranked first or generated exactly on any of the 36 rows per checkpoint that
requested it. Adding EOS did not change that conclusion. The bare-prefix
adjustment recovered at most 5/36 such answers and also removed correct
familiar choices, so it is not a remedy. The two contrast treatment seeds
do not show a consistent strict transfer advantage in the all-new slice.

All 79 frozen novel literals and 24 new mixed-panel literals use five answer
tokens from the supervised training token inventory, with no unknown tokens.
However, none had all its components previously supervised at those same
answer positions. So this panel does not isolate untrained combinations of
otherwise position-familiar components. Keep the 4.5M model fixed for the
next comparison. Vary which literal combinations receive target supervision,
holding source exposure, answer-position token frequency, and token budgets
matched where possible. Keep separate held-out strata for a new combination
of familiar-position tokens and a token new to its position. Measure exact
mixed-list generation, ranking, and familiar control retention before
changing architecture or scaling. This round did not train new models.
