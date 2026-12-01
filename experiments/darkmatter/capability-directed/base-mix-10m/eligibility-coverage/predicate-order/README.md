# 10M eligibility: predicate order

Follow-up to [the eligibility coverage comparison](../RESULTS.md). It
separates a predicate's semantic identity from its position in the text.
The older result called the two predicates first and second according to
their canonical identity; some templates already presented them in reverse.
Here the position is read from the actual rule clause in each prompt.

## Paired design

| Continuation seed | Original clause order | Reversed clause order |
| --- | --- | --- |
| 41 | Verified diverse-eligibility trajectory from Workshop #164 | Retrained |
| 43 | Retrained | Retrained |

All four arms share the same 10,424,448-parameter bootstrap at 4,194,304
targets, and therefore the same pretraining seed (41). This varies
continuation minibatch order, not the bootstrap seed. Each arm uses three
512-update intervals of 1,048,576 targets, the same tokenizer, the same
optimizer resets, BF16 on ROCm, and ordinary next-token prediction. No RL.

Reverse only the two requirements in the declared rule in every already
materialized diverse-eligibility row. Keep the connective and positional
words where they are, so "clean first and tagged second" becomes "tagged
first and clean second." Do not touch the facts about the items, distractor
facts, question, answer, source ordering, other synthetic strata, or
TinyStories replay. Check both word orders have exactly the same token
multiset per modified training row. The [materialization](materialization.json)
records all three source hashes and packed position counts. There were
7,228 changes to eligibility rows and no changes to other rows. Canonical
identity 1 was stated first in 4,862/7,228 original rows and in 2,366/7,228
reversed rows. This flips an existing roughly two-to-one imbalance, not
an all-first versus all-second training condition.
[Counts by interval](train-order-counts.json).

## Frozen crossed reading

Score all numbered endpoint checkpoints and the shared parent on CPU FP32
using Model Lab [24a27304](https://github.com/supernovae/model-lab/commit/24a273040abd3f3d011b185f53e4c0717e6c548b).
Use the original 144 held-out pairs and an exact second rendering with
only their rule order reversed. Preserve both answer-changing contexts for
each pair and audit one-token, unambiguous choices. Reuse of the prior
held-out cases makes this a targeted diagnostic, not an independent
transfer test. [Panel](panel.json) | [Pair metadata](pair-metadata.json)

- A strict pair passes if the eligible and ineligible contexts both rank
  the correct answer uniquely. Order-invariant credit requires passing
  both rule orders for that same pair.
- For a single-predicate failure, compare its negative answer margin
  (log P(no) minus log P(yes)) when that identical predicate is stated
  second versus first. Positive differences favor the second slot.
- Read the canonical identity-1-only and identity-2-only failure groups
  separately from rendered first/second. Double failures have no single
  failed position. The 144 pairs share templates and facts across
  renditions; do not count them as independent order observations.
- Score all predeclared endpoints; do not select a favorable interval.

See [results](RESULTS.md) and the [machine record](result.json).
