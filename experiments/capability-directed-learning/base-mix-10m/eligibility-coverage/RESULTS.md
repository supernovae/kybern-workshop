# 10M eligibility coverage: results

| Arm | Total targets | Seen eligibility | New instances | Unseen forms | Latest-state composition | Story NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| parent 0 | 4,194,304 | 24/24 | 0/48 | 0/48 | 0/48 | 2.5483 |
| fixed 1 | 5,242,880 | 24/24 | 1/48 | 0/48 | 3/48 | 2.4525 |
| diverse 1 | 5,242,880 | 24/24 | 1/48 | 0/48 | 1/48 | 2.4504 |
| fixed 2 | 6,291,456 | 24/24 | 0/48 | 0/48 | 0/48 | 2.3854 |
| diverse 2 | 6,291,456 | 24/24 | 0/48 | 0/48 | 0/48 | 2.3807 |
| fixed 3 | 7,340,032 | 24/24 | 0/48 | 0/48 | 0/48 | 2.3395 |
| diverse 3 | 7,340,032 | 21/24 | 9/48 | 7/48 | 5/48 | 2.3379 |

Strict pairs require a unique correct preference in both contexts.
The positive control is existing eligibility examples, not transfer.
Conditional NLL, Brier, margin, and ties are in [result.json](result.json).
All six native ROCm intervals verified their parent hashes, exactly
512 updates and 1,048,576 committed targets per segment. Both arms
used exactly the same ordered TinyStories records.

## Interpretation

With the same checkpoint and training budget, fresh data yielded strict
endpoint passes on 9/48 new instances, 7/48 unseen forms, and 5/48
latest-state compositions, compared with 0/48 on each for the repeated
control. This signal appeared only at the endpoint. Story NLL was nearly
identical (2.3379 versus 2.3395); seen eligibility dropped to 21/24 versus
24/24. This is useful but narrow transfer in one seed, not a solved
two-predicate rule.

The remaining blind spot is asymmetric. Across all three held-out panels,
the fresh arm passed 1/60 pairs when the negative failed only the first
predicate, 12/43 when it failed only the second, and 8/41 when it failed
both. Both single-failure classes were in the training supply; the audit
does not show why the model favored one. Separate the two flips in any
future readout. A useful next experiment would randomize which predicate
comes first in the declared rule while holding facts and labels fixed,
then repeat on a second seed before scaling. Do not extrapolate these
fixture gains to broader language competence or a production token budget.

The [predicate-order crossover](predicate-order/RESULTS.md) tests the later-position hypothesis at two matched continuation seeds; it separates relative ranking from the raw yes/no decision.
