# Does a Python iterator model know the next value it fails to emit?

Four retained 9.98M checkpoints learned single-call `islice` and
`takewhile` tasks with either emitted-count or consumed-count auxiliary
supervision. Their [original experiment](../../../darkmatter/capability-directed/iterator-state/README.md#standard-library-composition-emitted-versus-consumed-counts)
found the counts substantially easier than generating the next value.
Here the exact same prompt and endpoint rank all values in the displayed
source plus the explicit exhaustion sentinel. The answer key never
chooses the candidate set. Each label was rechecked with Python's
itertools; the API models and source families are unchanged.

## Measured outcome

Ranking / original exact generation, excluding exhaustion:

| Auxiliary / seed | islice /115 | takewhile /126 |
| --- | ---: | ---: |
| Emitted count / 43 | 17 / 18 | 70 / 70 |
| Emitted count / 47 | 10 / 10 | 67 / 67 |
| Consumed count / 43 | 22 / 23 | 75 / 77 |
| Consumed count / 47 | 13 / 16 | 78 / 78 |

All four models got the 13 exhausted islice items right under both
readouts; takewhile had two exhaustion items. Constraining the readout
did not reveal a hidden next-value skill here. This differs from the
[earlier list-lookup assay](../../mol-01/lookup-acquisition/README.md),
where relative ranking was much stronger than free emission at some
early checkpoints. No deterministic internal mechanism follows from
these results. No composition panel, final family, or new training was
used in this replay. [Run IDs, hashes and exact counts](results/frozen-endpoints.json).

## Inspect and replay

Use the [ranking panel](eval/all-visible.ranking.json) or [generation
panel](eval/answers.json) with Model Lab, a run store, its verified
checkpoint and tokenizer. The endpoint had 131,072 applied targets.
The CPU replay used Model Lab revision `f268047b10de2b367104e5b65bea006d3365592d`.
The generation declaration is the original panel restricted to the
same 256 single-call items, not a new sampling run.

```bash
R=experiments/mathematics-of-learning/mol-07/iterator-ranking
klab checkpoint verify "$CHECKPOINT" --json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --ranking "$R/eval/all-visible.ranking.json" > ranking.json
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --answers "$R/eval/answers.json" > answers.json
```

Join by item ID. Strict rank credit is one; ties are not a pass. Report
`single-0` (islice) and `single-1` (takewhile) separately and distinguish
exhausted answers (`9`) from source values. A Workshop clone contains the
exact eval and its oracle labels, but not the retained model artifacts.
