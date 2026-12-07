# MOL-00.2: Random sampling caught up with five more labels on this panel

[Protocol](README.md) | [Per-seed results and receipt hashes](result.json)

CPU, float64 NumPy 2.5.3, single BLAS thread, pinned Lab commit `160d92258d1c8bac190a1cc35f1aafa275220084`. All three native commands completed. The acquired masks and holdout were disjoint in every run; every oracle was exact, and fixing the first sign stayed at rank 16. No raw datasets, neural training, or architecture change.

| Labels | Uniform: full rank + exact predictions | Uniform: exact predictions alone | Uniform median condition number among full-rank fits | Rank-aware exact recovery |
| ---: | ---: | ---: | ---: | ---: |
| 23 | 7/16 | 8/16 | 28.88 | 1/1 |
| 25 | 13/16 | 13/16 | 15.21 | 1/1 |
| 28 | 15/16 | 16/16 | 8.67 | 1/1 |

Seeds 106 at 23 labels and 111 at 28 labels had rank 22/23 but predicted all designated held-out targets within numerical tolerance. Those predictions are correct; they do not identify every coefficient. The original decision rule requires **both** rank and low error, so its counts and decision stay unchanged. The comparison uses the existing per-seed receipt, with no new run.

The rank-aware and restricted designs are each deterministic; repeating them for 16 random seeds adds no independent evidence. Internal measurement took about 8 ms per declaration, excluding process startup. This does not measure the practical cost of obtaining a label.

**Decision:** Under the predeclared 15/16 rule, the first tested passing random budget was 28, versus 23 labels for the one rank-aware design. Budgets 26 and 27 were not tested. The result is a candidate small label-cost advantage for a known basis on one fresh fixed panel; it does not identify a universal rate, predict the size of a neural gain, or justify changing defaults. Stop this sweep here. The next discriminating test is a matched tiny neural comparison on the same type of task, with equal model and training-token budget and unseen-answer scoring. Keep pure random and a cheap random-plus-labels control distinct if that follow-up is promoted. An optional matched 23-label control is to propose uniform sets until one is full rank, using only the input rows before seeing labels. Predeclare a retry cap, report failed proposals and CPU cost, and keep this arm separate from ordinary uniform. This can distinguish the value of securing rank from any extra value of the greedy design's conditioning.
