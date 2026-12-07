# Does distractor variation change when lookup generalizes?

Two paired seeds trained 9,982,080-parameter models from the same within-seed weight bytes on four Arc Pro B70s. All arms completed 2,048 updates and 393,216 supervised targets. The repeat arm presents an identical copy of each of 16,384 observations. The contrast arm instead swaps the positions of all three irrelevant values, preserving tokens as a multiset, the query, the answer and the decisive list slot. Native preparation confirmed all supervision masks and supervised IDs matched. Different arrangements are not independent new answer labels. Existing development families are reused; finals remain unopened.

This is an intervention on nuisance arrangement, not identifier diversity, depth or model size. The retained operating point is the [varied-name lookup study](../../../darkmatter/capability-directed/iterator-state/README.md#identifier-diversity-across-model-sizes).

## Acquisition trajectories

Each strict pair requires both exact answers to two different queried indices under unseen names. Each cell below has 96 pairs. Values are `repeat → contrast`.

| Applied targets | Seed 43 familiar values | Seed 47 familiar values | Seed 43 novel values | Seed 47 novel values |
| ---: | ---: | ---: | ---: | ---: |
| 98,304 | 2 → 0 | 27 → 34 | 0 → 0 | 0 → 0 |
| 196,608 | 10 → 0 | 57 → 88 | 2 → 0 | 0 → 53 |
| 294,912 | 51 → 6 | 66 → 90 | 15 → 1 | 2 → 79 |
| 393,216 | 84 → 29 | 68 → 91 | 61 → 1 | 2 → 84 |

Neither arm qualified at both seeds under the predeclared sustained familiar-value gate. Novel-value performance moved strongly in opposite directions. Do not promote the data treatment or infer a universal training threshold. The 128 shared training-item checks score format and fit, not closed-book recall; there is no true multistep composition probe here. See [paired counts and digests](result.json).

## What distinguishes the failures?

All 384 unseen-name answers per endpoint stopped normally and were nonblank. Most novel-value misses returned a string not in the displayed list. Using native forced-candidate scoring on the same checkpoint and novel-value prompts, putting the two correct alternatives from the counterfactual pair on equal footing, both seed-43 arms ranked both answers correctly in **90/96** pairs and both seed-47 arms in **94/96** pairs. This is favorable relative discrimination within a two-choice set, not free recall, explanation, or proof of the model's internal mechanism. Exact generation and two-choice rankings tell different stories. The [checkpoint trajectory](ranking-trajectory.json) shows seed 47 reaching
90/96 and 91/96 under two alternatives by 98,304 targets even though neither
arm could yet emit one exact strict pair. The terminal check using [all four
visible values](eval/all-visible-ranking.json) avoids oracle-selected alternatives.
Scores were 89, 84, 93 and 93 out of 96 in repeat-43, contrast-43, repeat-47
and contrast-47 order. [Exact counts and hashes](all-visible-result.json).
This control still restricts the output vocabulary to the displayed values.
It does not establish reliable spontaneous emission or closed-book recall.

## Inspect or replay the published evals

The exact [generated-answer panel](eval/answers.json), [two-choice ranking
panel](eval/novel-ranking.json), and [pair/family key](eval/pairs.json) are
checked in. The answer keys are scorer metadata, never part of the model
prompt. The panel contains 768 held-out items and 128 shared training-format
checks. It is development data, not a final benchmark.

With Model Lab installed, set `R` to this recipe directory, `RUNS` to
the checkpoint store, `RUN` to a run ID, and `CHECKPOINT` to its
selected generation directory. Run:

```bash
klab checkpoint verify "$CHECKPOINT" --json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --answers "$R/eval/answers.json" > answers.json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/novel-ranking.json" > ranking.json
```

For an independent implementation, join the generated-answer results to
`pairs.json`: a pair is correct only if both `<id>-unseen-0` and
`<id>-unseen-1` are correct (use `base` for familiar names). Sum
within each category before aggregating; `*-known` and `*-novel`
denote answer vocabulary, not name familiarity. For ranking use the
same two IDs and require full credit on both, with ties not a strict pass.

The original 384-wide five-layer decoder uses 12 attention heads, a 1,152
FFN width, vocabulary 1,024, sequence length 128, batch 32, AdamW peak
0.001, floor 0.0001, warmup 16, and BF16. Checkpoints were saved every
512 updates. **The eval definitions are portable; a Workshop clone alone
cannot retrain the exact historical arms yet.** That needs the pinned
varied-name source generator, the tokenizer, and the repeat/permutation
materialization step. The published hashes let a reproducer check those
inputs when available; checkpoints, raw training corpora and local scripts
are deliberately not checked into Workshop.
