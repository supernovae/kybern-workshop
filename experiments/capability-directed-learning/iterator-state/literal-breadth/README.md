# Matched literal target breadth

**Status: all four runs completed. The shared-seen gate failed; final panel unopened.**

[The preceding diagnostic](../contrast-selection/README.md#conditional-ranking-versus-greedy-generation)
showed sensitivity to the requested list slot without reliable generation of
an unseen literal. All literal component token IDs had occurred in targets,
but each unseen literal had a component new to an answer position. This
pilot asks whether broader combinations during supervision help with a
fully held-back combination of **position-familiar** components.

## Treatment and match

The dataset uses eight prefix tokens and eight suffix tokens, each literal
encoded in five answer positions. Arrange the pairings into eight circular
perfect matchings (D0–D7). Both arms see the same 40 D0–D4 literal types as
source text in **the exact same order and source positions**. Each physical
32-row batch presents four 8-row matchings:
- Narrow targets D0 once and D1 three times (16 distinct literal types).
- Wide targets D0, D1, D2, and D3 once each (32 distinct literal types).
- D0's target count is identical in both arms. D4 is input-only for both.
- When target choice differs, matched mirrored query assignments preserve
  queried-index counts in the same batch; only the query/answer changes
  on a paired source. Neither arm has greater prefix or suffix token
  exposure in any answer position. This changes the joint distribution
  and counts of exact literals, not independent token frequencies.

The same pinned Model Lab checkout used for contrast selection
(d6d39034fea861b06573ea6615e7307ee1b1ff09) prepared both isolated datasets.
The CPU audit reconstructed every physical batch through the native block
order, TokenBlockDataset and Microbatch. The prepared training masks,
non-padding masks, and validation arrays match. Every microbatch has
192 supervised targets and 4,096 nominal positions. Use two identical
prepared-order passes, 2,048 updates, 393,216 supervised targets and
8,388,608 nominal positions per arm, at the previous 4.5M architecture,
optimizer, precision and batch size. Pair seeds 43 and 47; verify exact
step-zero weight equality within each seed before treating terminal runs
as matched. Fresh starts, not continuations from the preceding four runs.

## Frozen evaluation and decision rule

The primary result is 24 exact greedy base/flip/preserve families per arm and
seed in the **recombined** stratum, reported as paired wins/losses by seed
with no pooling of prompts as if independent. The same-list flip moves the
requested value; the irrelevant swap must preserve it. Use fresh lists
with no exact or three-of-four matches to either arm's training sets.
The CPU coverage report separately verifies the four strata:

1. **Common:** designated literal appears in both training targets and inputs.
2. **Source-only:** literal appears in both input streams, never in either target stream.
3. **Recombined:** literal never appears in either source or target stream;
   both component IDs have been supervised at the appropriate answer positions.
4. **New-position:** literal never appears in either source or targets and
   has exactly one component ID new to its answer position.

All answers are checked by executing the generated small Python list
programs. The scorer retains raw constrained rank as secondary evidence,
plus focused exact counts, off-list outputs and caps. Before opening any
terminal final panel, each of the four checkpoints needs at least 120/128
exact shared-seen responses and no completion caps on those responses.
If any fails, report the gate failure without scoring final. Only a
same-direction strict recombination gain in both seeds warrants describing
a replicated directional benefit on this fixture; small gains and any
common-control losses remain visible. If the result is mixed or floor,
report it, not an equivalence or capacity claim. The development panel is
used for native validation only; use the same exact terminal step for every
arm with no final-panel tuning or checkpoint selection.

[Fixture receipt](fixtures/receipt.json) ·
[Coverage proof](coverage-proof.json) ·
[Native matching proof](native-proof.json)

The proofs carry tokenizer and content digests. The [artifact index](../../python-semantics/historical-artifacts.md) catalogs the historical helpers and raw panels. No prior final panel or checkpoint was rerun during qualification.

## Terminal checks and held-out result

The four native full checkpoints passed file verification at 2,048 updates, 393,216 supervised targets and two complete passes each. Step-zero safetensors were identical within each seed. Narrow seed 43 was recorded under a locally assigned run ID; the scorer resolves it to the frozen run name without modifying the checkpoint or data.

| Seed | Narrow shared seen | Wide shared seen |
| --- | ---: | ---: |
| 43 | 127/128 (0 caps) | 119/128 (0 caps) |
| 47 | 125/128 (0 caps) | 124/128 (0 caps) |

The preregistered shared-seen gate failed. No final panel was scored. This is a qualification failure of the trained models, not a transfer result.

Seed 43 wide fell one item below the preregistered 120/128 threshold.
All 17 errors across the four runs produced another value from the
input list; there were no off-list values or caps. All nine errors for
seed 43 wide were wrong-slot selections on previously seen programs.
This qualifies the failure mode: broader targets did not retain the
same seen-example reliability in this seed at this budget. The result
does **not** establish failure or success on novel combinations.

Under the verified batch recipe, complete-literal target entropy rose
from 3.81 to 5 bits. This varies joint pairing support and exact-literal
repetition together. The answer-token frequency at each position was
unchanged, including when conditioned on the queried slot across the
full pass. Sequence order, budgets, and the common recall-target
frequency were matched.

For a readout of the failure, inspect an independently frozen,
training-only sample at saved checkpoints. Keep the original final
panel unopened; do not adjust its threshold after seeing this run.

## Training-only recall trajectory

A separate 96-row panel was frozen before inference from identical D0 programs and targets supervised in both arms. The original 128 rows and duplicate prompts were excluded. Each query × code layout × template mode × no-op spelling cell has two rows, and every literal contributes 12. Four exact checkpoint steps were scored with native greedy generation; all checkpoints passed full-state verification with the expected supervised exposure. This is recall on training material, not a replacement qualifying panel or a measure of transfer. The original final panel remains unopened.

| Seed | Update | Narrow exact | Wide exact | Wide-only / narrow-only | Narrow wrong slot / off-list | Wide wrong slot / off-list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 512 | 83/96 | 73/96 | 1 / 11 | 13 / 0 | 22 / 1 |
| 43 | 1,024 | 89/96 | 83/96 | 3 / 9 | 6 / 1 | 12 / 1 |
| 43 | 1,536 | 93/96 | 91/96 | 2 / 4 | 3 / 0 | 5 / 0 |
| 43 | 2,048 | 95/96 | 95/96 | 1 / 1 | 1 / 0 | 1 / 0 |
| 47 | 512 | 77/96 | 70/96 | 6 / 13 | 17 / 2 | 24 / 2 |
| 47 | 1,024 | 92/96 | 86/96 | 1 / 7 | 4 / 0 | 10 / 0 |
| 47 | 1,536 | 95/96 | 92/96 | 1 / 4 | 1 / 0 | 4 / 0 |
| 47 | 2,048 | 94/96 | 95/96 | 2 / 1 | 2 / 0 | 1 / 0 |

[Fixture receipt](recall-trajectory/frozen/receipt.json) · [Verified aggregate](recall-trajectory/aggregate.json)

**Readout.** The wider arm was behind on ordinary recall at steps 512,
1,024 and 1,536 in both seeds. The gap narrowed from 10 and 7 answers
to a tie and a one-answer wide lead at terminal. Seed 43's eight-answer
terminal gap on the original screen did not reproduce on this new sample;
the two terminal misses were on different prompts. Most early errors selected
another item in the list rather than an off-list value. This is evidence
that the broader mix delayed recall on this training sample, not that
it damaged terminal recall generally, and not a recombination result.

**Decision.** Keep the original final panel sealed and do not select an
earlier checkpoint or new threshold from this trace. If revisiting the same
data treatment, preregister a separate matched fixed-duration comparison
and fresh transfer panel: report time-to-common competence and terminal
transfer as two distinct outcomes. No new training was launched here.
