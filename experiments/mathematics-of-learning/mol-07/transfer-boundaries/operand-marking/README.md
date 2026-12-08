# Does showing the decisive operands help the model learn the transfer rules?

The [unmarked transfer control](../README.md) passed 4/13 matched grids.
This paired run asks whether directing the model to the right two values
helps before spending compute on width, depth, or a joint rule.

Both arms keep all six original numeric fields and the original question.
The two arms append an A/B tag to each number. The marked arm always puts
A on the two operands for the queried rule. The control puts A on two
positions selected by a fixed hash of the initial holdings, sender,
amount, and question, independent of the variable bounds. All other
positions get B. The control therefore has the same tag count and
prompt length, and the tags stay fixed across each matched grid. Tags
do not include computed slack, the answer, or any extra observation.

Both seed-43 runs used the same model and 64-token blocks on one Arc Pro
B70, the same tokenizer, the same worlds in the same order, and 1,024
updates per arm. Step-zero weights were byte-identical. Native packing produced identical supervision masks
and target IDs in train and validation. There were 6,544 training
examples and 1,840 validation examples; finals remained untouched.
Training used local Model Lab revision
`648d88e1f893768510be7447eee5361b525c04b5`.

## Result

| Applied targets per arm | Full grids, control / marked | Equal-sum contrasts, control / marked | Source decisive edges, control / marked | Destination decisive edges, control / marked |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 1/13 / 4/13 | 1/21 / 6/21 | 6/26 / 16/26 | 8/26 / 18/26 |
| 131,072 | 1/13 / 8/13 | 5/21 / 17/21 | 13/26 / 21/26 | 18/26 / 24/26 |

A decisive edge passes only when both endpoints are correct. The marked
arm also had fewer spurious changes on irrelevant edits at the endpoint:
5 to 3/26 for source, 6 to 2/26 for destination. It beat the original
untagged reference (4/13 grids and 8/21 equal-sum contrasts), as well as
the same-length control. This is one paired seed with repeatedly used
development worlds. It supports an operand-selection bottleneck; it does
not establish that operand selection is the entire bottleneck.

The marked endpoint passed seven of eight balanced cells, but destination
in cell 10 got 196/230 (207 required), and the 8/13 full grids fell short
of 11. No joint question was scored. Next check whether the advantage
survives changing only the tags at evaluation time. Do not promote the
format or assign a capacity threshold from this comparison.
[Exact counts and checkpoint hashes](results/paired-43.json).

## Replay and audit

The [control](eval/null.ranking.json) and [marked](eval/mark.ranking.json)
panels preserve every original item ID. Reuse the [world groups](../eval/groups.json)
and the scoring and checkpoint verification protocol in the [base recipe](../README.md).
Set `R` to this directory, use `--ranking "$R/eval/null.ranking.json"` for
run `mol-operand-null-43`, and swap in `mark` for the marked arm. Both held-out
panels retain the same world facts and exact arithmetic labels. As with the
base recipe, exact retraining also needs the tokenizer and the historically
materialized data; this folder supplies the full evaluation declarations.

## Does the gain survive misleading tags at inference?

No in this run. Cross-scoring the same endpoints on the other arm's panel
held the worlds, answers, and lengths fixed:

| Training | Eval tags | Entire grids | Equal-sum contrasts |
| --- | --- | ---: | ---: |
| Neutral | Neutral | 1/13 | 5/21 |
| Neutral | Accurate | 1/13 | 2/21 |
| Accurate | Accurate | 8/13 | 17/21 |
| Accurate | Neutral | 1/13 | 5/21 |

On the subset where the tags actually changed, the marked checkpoint
fell from 775 to 574 out of 807 source items and 758 to 581 out of 825
destination items. Some neutral tags still align with the operands;
the subset excludes these. This identifies a dependency under conflicting
tags, not the effect of removing all tags. It does not support promoting
the cues as a training-only improvement yet.
[Exact counts and panel hashes](results/crossed-endpoints.json).

## Can tags help only during training?

A third seed-43 run changed exactly half the training rows to valid tags,
balanced within question and binary label. Within each stratum, rank
original zero-based row indices by SHA-256 of `mol-cue-mix-v1:{index}` and
tag the first half. The other rows retained the identical neutral tags.
Native preprocessing verified that supervision masks and target IDs
matched the neutral arm in train and validation. The step-zero weight
file matched both earlier arms byte for byte. The test uses the same
two panels and world groups already listed above, with
`RUN=mol-operand-mixed-43` in the native replay command.

| Applied targets | Eval tags | Mixed full grids | Mixed equal-sum contrasts |
| ---: | --- | ---: | ---: |
| 65,536 | Neutral | 0/13 | 2/21 |
| 65,536 | Accurate | 0/13 | 0/21 |
| 131,072 | Neutral | 0/13 | 4/21 |
| 131,072 | Accurate | 1/13 | 3/21 |

At the endpoint with neutral tags, the neutral-trained control reached
1/13 grids and 5/21 equal-sum contrasts. The mixed arm did not beat it
on either measure. On accurate tags the fully marked arm got 8/13 and
17/21, which did not survive using accurate tags in just half the
training examples. This one fixed mixture does not rule out a different
schedule or treatment. It does rule out promotion of this recipe at
the measured budget. Neither primitive qualified reliably, so there
was no joint scoring, new final panel, or architecture sweep.
[Exact counts and checkpoint hashes](results/mixed-43.json).
