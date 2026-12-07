# A correct prediction is not necessarily supported by the data

[Rank curve](RESULT.md) | [Exact witness](null-witness.json) | [New-observation table](evidence-intervention.json)

A 28-observation split (seed 111) had rank 22 and predicted all eight
held-out values to numerical tolerance. Rational row reduction reveals
that three of those predictions were not determined by the observations.
Let the mask bits be signs x_0 through x_5, with set bits represented by +1.
The polynomial

```text
q(x) = (x_5 - x_0) (x_2 + x_4)
```

vanishes at all 28 acquired masks. It belongs to the declared basis (just
four pairwise terms), so f and f+q are two legal rules that produce identical
observations. At held-out masks 31, 34, and 60, the differences are -4, -4,
and +4 respectively. The other five held-out values do not change. Sixteen
of the 36 unobserved masks change in total. The 23-label seed 106 result
was similarly ambiguous on seven of eight exact predictions. These counts
are exact arithmetic from hash-verified original receipts, not new fits.

**Consequence.** For a changed query, any point prediction given those same
observations is at least 2 units wrong in one of the two worlds: the correct
answers are 4 apart. No architecture or optimizer can remove this
worst-case ambiguity without an additional assumption or observation.
This is a statement about these legal worlds, not about the model's
ordinary error rate or an unrestricted population of tasks.

**Prediction, then intervention.** In the seed-111 split, choose the lowest
unused, non-test mask where q=0 as a sham, and the lowest such mask where
q!=0 as the decisive measurement. See the [exact check](evidence-intervention.json).

| Evidence | Correct response for mask 31 | Ambiguous test queries |
| --- | --- | ---: |
| Original 28 observations | Cannot determine: 1 or 5 | 3/8 |
| Add mask 0 with label -1 (sham) | Cannot determine: 1 or 5 | 3/8 |
| Add mask 1 with label 1 | 5 | 0/8 |
| Add mask 1 with label 5 | 1 | 0/8 |

This is not a blanket abstention rule: five of the eight query values were
already determined across the entire declared basis. Rank 22 means the
null space is one-dimensional here; a measurement with nonzero q fixes
its remaining coefficient. The two named alternatives supply a witness,
not a claim that the only possible earlier values were 1 and 5.

**Reproduce.** Evaluate the published coefficients in `budget-28.json`
and the four terms of q on each mask. Verify q is zero on the training
masks in the witness, then evaluate it on the held-out masks. Recompute
the intervention table by evaluating f and f+q and deleting any world
inconsistent with the extra observation. The SHA-256 values bind the
witnesses to the prior native receipts. This is an exact CPU analysis,
with no retraining, fresh label acquisition, or new runner.
