# MOL-00.2: Random sampling caught up with five more labels on this panel

[Protocol](README.md) | [Per-seed results and receipt hashes](result.json)

CPU, float64 NumPy 2.5.3, single BLAS thread, pinned Lab commit `160d92258d1c8bac190a1cc35f1aafa275220084`. All three native commands completed. The acquired masks and holdout were disjoint in every run; every oracle was exact, and fixing the first sign stayed at rank 16. No raw datasets, neural training, or architecture change.

| Labels | Uniform random, exact recoveries | Uniform median condition number among full-rank fits | Rank-aware exact recovery |
| ---: | ---: | ---: | ---: |
| 23 | 7/16 | 28.88 | 1/1 |
| 25 | 13/16 | 15.21 | 1/1 |
| 28 | 15/16 | 8.67 | 1/1 |

The rank-aware and restricted designs are each deterministic; repeating them for 16 random seeds adds no independent evidence. Internal measurement took about 8 ms per declaration, excluding process startup. This does not measure the practical cost of obtaining a label.

**Decision:** Under the predeclared 15/16 rule, the first tested passing random budget was 28, versus 23 labels for the one rank-aware design. Budgets 26 and 27 were not tested. The result is a candidate small label-cost advantage for a known basis on one fresh fixed panel; it does not identify a universal rate, predict the size of a neural gain, or justify changing defaults. Stop this sweep here. The next discriminating test is a matched tiny neural comparison on the same type of task, with equal model and training-token budget and unseen-answer scoring. Keep pure random and a cheap random-plus-labels control distinct if that follow-up is promoted.
