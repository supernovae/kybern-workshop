# Results: 10M predicate-order crossover

All four arms use one shared bootstrap and the same 7,340,032 total
targets at their endpoints. Results below are strict answer-changing pairs.

| Training order and continuation seed | Segment | Original eval | Reversed eval | Pass both orders | Single failure first | Single failure second | Mean no-margin shift to second | Story NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.001 | 2.5483 |
| original-41 | 1 | 2/144 | 1/144 | 1/144 | 0/103 | 0/103 | +0.001 | 2.4504 |
| original-41 | 2 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.000 | 2.3807 |
| original-41 | 3 | 21/144 | 22/144 | 18/144 | 14/103 | 13/103 | -0.000 | 2.3379 |
| reversed-41 | 1 | 3/144 | 3/144 | 3/144 | 1/103 | 1/103 | +0.000 | 2.4500 |
| reversed-41 | 2 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.001 | 2.3832 |
| reversed-41 | 3 | 9/144 | 9/144 | 8/144 | 3/103 | 2/103 | -0.000 | 2.3375 |
| original-43 | 1 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.001 | 2.4420 |
| original-43 | 2 | 5/144 | 5/144 | 4/144 | 3/103 | 3/103 | +0.000 | 2.3840 |
| original-43 | 3 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | -0.001 | 2.3428 |
| reversed-43 | 1 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.001 | 2.4416 |
| reversed-43 | 2 | 8/144 | 7/144 | 7/144 | 4/103 | 5/103 | +0.001 | 2.3833 |
| reversed-43 | 3 | 0/144 | 0/144 | 0/144 | 0/103 | 0/103 | +0.000 | 2.3435 |

The single-predicate columns each score the same 103 pairs. These counts
compare the actual position of the failed predicate, independent of its
canonical identity. The shift column compares each negative example
with itself, leaving its label and inspected state unchanged; positive
means the model favored 'no' more when the failed predicate appeared
second.

## Endpoint failure identity

| Training arm | Identity 1: original / reversed / both (of 60) | Identity 2: original / reversed / both (of 43) | Both failures: original / reversed / both (of 41) |
| --- | ---: | ---: | ---: |
| original-41 | 1 / 2 / 0 | 12 / 12 / 10 | 8 / 8 / 8 |
| reversed-41 | 1 / 1 / 1 | 1 / 2 / 1 | 7 / 6 / 6 |
| original-43 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| reversed-43 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The complete [machine record](result.json) also includes per-panel
counts and raw condition-level margin summaries at checkpoints. We
verified all checkpoint lineages and committed exposures, and reproduced
the original seed-41 prior endpoint's 9/7/5 strict scores on its
unchanged prompts. The experiment varies one presentation feature, not
the underlying rule or a new dataset or model size.

## Interpretation

The blind spot did not reliably follow the written slot. On the two
seed-41 endpoints the same failed predicate was caught in 14 vs 13
strict pairs (original training, first vs second) and 3 vs 2
(reversed training). The mean signed negative-margin change was
below 0.001 nats at all four endpoints. Seed 43 passed no strict pairs
at the endpoint in either condition despite some transient passage.
This does not reproduce seed 41's strict transfer.

A post-hoc diagnostic exposes a distinction hidden by strict accuracy:
how often does the model score the eligible context as more yes-like
than its matching ineligible context, without requiring either score
to cross the yes/no cutoff? No cutoff was fitted to these probes.

| Training arm | Correct within-pair ordering, original eval | Correct within-pair ordering, reversed eval | Eligible yes / ineligible no, original eval |
| --- | ---: | ---: | ---: |
| original-41 | 130/144 | 131/144 | 63/144 and 102/144 |
| reversed-41 | 135/144 | 137/144 | 118/144 and 35/144 |
| original-43 | 125/144 | 124/144 | 0/144 and 144/144 |
| reversed-43 | 135/144 | 136/144 | 0/144 and 144/144 |

The relative-ranking signal survives the seed change and is stronger
in the reversed training condition in this fixture, but it is not
reliable decision behavior: both seed-43 models said no to every case
on both orders. The experiment varies presentation within this one
bootstrap, and reuses the prior diagnostic panel. It does not establish
general threshold transfer or causal use of the rule. Before scaling,
fit any one-dimensional decision cutoff on a new, balanced development
panel, freeze it, and score both labels, pair accuracy, and relative
ranking on disjoint cases. No calibration was run here.
