# Does a second question teach list lookup faster than repetition?

The [plain lookup baseline](../../mol-01/lookup-acquisition/README.md)
already learned to rank the desired slot for two seeds. This experiment
changes what is asked on the second encounter, rather than changing
distractor order or moving examples closer together in a batch.

## Comparison

The same 16,384 four-value programs appear twice per epoch in each arm.
Repeat asks the same index both times. For 13,576 programs, the query
arm asks another index on the later first-epoch occurrence. A reciprocal
swap matches two programs: each can answer the other's original
(index, answer) using its own list. Swapping the second queries preserves
the joint index/answer distribution, not just the separate totals.
The remaining programs stay unchanged. Values, trace text and the
first encountered question are the same. Both independently trained
query arms completed 2,048 updates with 393,216 supervised targets
at 9,982,080 parameters (one B70 per arm, BF16). The matching historical
control for each seed had identical step-zero weights, source identity,
training recipe and physical device. Native preparation verified equal
overall input and supervised token-ID histograms, padding, and
per-position supervision masks. The first epoch's actual sampler
permutation determines which occurrence is later.

Original development prompts were reused, with 13 familiar-value
world groups removed from both arms because the same value multiset
appeared in training. The 96 novel-value groups were unchanged.
The generation panel includes both original and renamed variants of
the 179 retained worlds; the ranking panel covers renamed novel
worlds. No final-family data was used. The query change provides
a distinct conditional target from facts already visible to the model,
not another independent observation of the world.

## Measured result

All rows below require both answers right on the same world under
unseen names and novel values. Values are repeat / second question.

| Applied targets | Seed 43 rank /96 | Seed 47 rank /96 | Seed 43 exact emission /96 | Seed 47 exact emission /96 |
| ---: | ---: | ---: | ---: | ---: |
| 98,304 | 14 / 0 | 86 / 28 | 0 / 0 | 0 / 0 |
| 196,608 | 44 / 22 | 91 / 92 | 2 / 0 | 0 / 0 |
| 294,912 | not scored | not scored | 15 / 0 | 2 / 0 |
| 393,216 | 89 / 73 | 93 / 95 | 61 / 5 | 2 / 0 |

The changed queries arrived unevenly because each world's first query was kept unchanged. At 98,304 applied targets, the two runs had seen 3,390 (seed 43) and 3,397 (seed 47) changed-query rows, about a quarter of the 13,576 scheduled for the first epoch. At 196,608 targets, both had seen all 13,576. The cumulative counts at 294,912 were 20,405 and 20,334, and at 393,216 both were 27,152 (including repeat exposures). These early checkpoints compare the two policies **as scheduled**, not distinct-query exposure at a constant rate. The early gap alone does not isolate a learning penalty from the content of the second queries.

The treatment did not accelerate acquisition across seeds. It also
lowered free generation on the 83 renamed familiar-value pairs:
73 to 22 (seed 43) and 58 to 31 (seed 47) at the endpoint. The small
terminal ranking edge in seed 47 did not translate into generation.
Skip a model-size sweep or promotion of this data treatment.
[All slices, checkpoint hashes and input checks](results/trajectories.json).

On seed 47's second-query endpoint, all 190 items ranked correctly
but generated incorrectly produced another previously supervised
name outside the list, with the correct prefix before the underscore
and a normal stop. This also occurred, though less often, in the
repeat arm. This is an association in the generated response, not a
claim about an internal circuit. [Counts](results/terminal-emission-errors.json).
### Can the novel answer beat familiar completions?

On both seed-47 endpoints, add previously supervised labels sharing a
prefix with any displayed value. The selection does not look at the
answer key. The 24 foils and the four original values are scored in two
native panels with four overlapping candidates. Shared scores matched
within 0.00001; on the joined union the strict pair score fell from
**93/96 to 3/96** for repeat and **95/96 to 0/96** for the second-query
model. Familiar off-list strings won on 157/192 and 191/192 prompts,
respectively (including any ties solely among foils). This rules out
search alone as a sufficient explanation on these checkpoints: even
scoring completed candidates, familiar off-list alternatives can
outrank the correct string. It does not imply every output failure has
the same cause. No new training or scorer implementation was needed.
[Exact counts and panel hashes](results/prefix-foils.json).

## Inspect or replay

The exact [generation panel](eval/disjoint-answers.json),
[four-choice panel](eval/disjoint-ranking.json), and [pair groups](eval/disjoint-pairs.json)
are supplied. The [prefix-foil panels](eval/prefix-foils-1.ranking.json) (and [part 2](eval/prefix-foils-2.ranking.json))
are a distinct terminal probe. Each uses the same four visible values
plus a disjoint set of 12 familiar foils; Model Lab accepts at most 16
candidates per item. Combine candidate scores by item ID only after
verifying identical scores for the four shared values. Use a verified checkpoint and its tokenizer
with Model Lab. The experiment used local Model Lab revision
`648d88e1f893768510be7447eee5361b525c04b5`; see the native source digest in
the result. These declarations do not contain the original data or weights.

```bash
R=experiments/mathematics-of-learning/mol-02/reciprocal-query-coverage
klab checkpoint verify "$CHECKPOINT" --json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --answers "$R/eval/disjoint-answers.json" > answers.json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/disjoint-ranking.json" > ranking.json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/prefix-foils-1.ranking.json" > prefix-foils-1.json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/prefix-foils-2.ranking.json" > prefix-foils-2.json
```

Join both `<id>-unseen-0` and `<id>-unseen-1` to the group ID and
require both to be correct. Generation also supports the original-name
`base` variant. Strict ranking credit is one; ties are not a pass.
