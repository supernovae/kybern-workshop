# Lookup order confirmation

Does the effect of rearranging training rows **reverse across independently
initialized models**, even when each model sees the same corpus and the
same number of supervised targets?

The [four-cell pilot](../lookup-learning-order/RESULT.md) crossed two
initializations with two row orders. The same order change raised novel
strict-pair accuracy for one start and lowered it for the other. A fresh
panel on those weights confirmed the readout, but was not a replication
with new training runs. This study uses four new starts and two new orders.

[Results: large order effects, but no repeated sign reversal](RESULT.md).
This describes the initial crossed confirmation; a later
[early-choice screen](EARLY-CHOICE-RESULT.md) found a chronology crossover
on fresh starts at a flat rate, and a cheaper predictor than ranking.
[Displacement confirmation protocol](DISPLACEMENT-PROTOCOL.md).
[The cheaper predictor did not hold on a new shuffle](DISPLACEMENT-RESULT.md).

## Frozen decision rule

- Starts 101, 103, 107 and 109 each cross with row orders 113 and 127.
  Run one same-cell replay of 101 x 113, not counted as a fifth start.
  Each pair uses the same verified step-zero weights and fresh optimizer.
  The order seed also seeds the runtime; this model has no configured
  stochastic layers. The actual applied batches are checked separately.
- Each cell sees exactly two passes over the same 65,536 packed examples:
  4,096 updates and 786,432 assistant/EOS targets. Save at 0 and every
  512 applied updates. Do not use validation-best checkpoints for this
  comparison.
- Score both items in each value-swap pair using native exact generation:
  64 familiar-label pairs and 64 pairs of novel label combinations, each
  balanced between assignment binding and indexing. The exact prompts do
  not occur in training or the pilot panels. Both answers must be correct.
- Pass only if **each** of the eight cells reaches 54/64 familiar pairs
  and switching from order 113 to 127 gains at least 7/64 novel pairs for
  one start and loses at least 7/64 for another. Report all four paired
  effects; this is not an estimate of the effect across all initializations.
  Report the interval to the first of two consecutive familiar passes,
  with right-censoring if it is not observed.
- A secondary panel adds familiar values not present in the prompt to
  the candidate set. Ranking and free generation are different readouts.
  In [MOL-02](../mathematics-of-learning/mol-02/reciprocal-query-coverage/README.md#can-the-novel-answer-beat-familiar-completions),
  doing this largely erased the apparent ranking ability; the generation
  gap cannot be attributed to greedy search alone.

[Exploratory diagnostic: score the model's actual wrong output](diagnostics/README.md).

## What this can decide

A replicated reversal earns a controlled chronology test. Keep each
optimizer batch byte-for-byte intact and permute only the order in
which the batches are applied. Keep budgets and the warmup region fixed,
and separately bracket interactions with learning-rate timing. If the gate
does not pass, distinguish failed familiar learning, an order effect with
no reversal, and an insufficiently repeatable novel-transfer effect.
Do not escalate an unqualified readout into a population experiment.

The [reproduction instructions](REPRODUCE.md) rebuild the training rows,
historical tokenizer input, and packed arrays from pinned public sources.
They also show how to verify actual optimizer batches and replay the
frozen native evaluations. The original lookup and Mathematics of
Learning directories are unchanged in structure.
