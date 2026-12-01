# 10M eligibility: repeated examples vs fresh coverage

Follow-up to the [fixed versus gap-directed base mix](../RESULTS.md).
The older eligibility pool had 384 examples: the queried item was always
clean and only its tag changed. The seen 24/24 was not evidence that the
model learned to check both constraints. This is an intervention on the
contents of one training stratum, not a test of the adaptive selector.

Both continuations start from the same 10,424,448-parameter bootstrap
at 4,194,304 targets. Each has three 512-update segments, 1,048,576 next-token
targets per segment, equal AdamW resets, and no RL. See the
[base mix declarations](../README.md#native-lab-commands) for trainer,
tokenizer, optimizer and data binding. Replay documents match byte for byte
within each interval, and state-update supply is unchanged. Only the
roughly 13.3% eligibility slice changes materially; whole-document rounding
can move a small residual into the reference stratum.

- Control: the same 384 prior eligibility rows, repeating to the quota.
  The materialized control files are byte-identical to the prior fixed arm.
- Fresh coverage: using Python Random seed 129044, generate 6,000 candidate
  rows per interval. Every drawn pair uses one eligible state and one sampled
  negative, with four attribute vocabularies and six surface forms. Disallow
  duplicate prefixes across the three decks and shuffle each deck before
  the same native budget materialization procedure. Eligibility requires both
  stated attributes; negatives may miss either or both. The audit records
  the actual prefix subset consumed, not just the candidate pool.
- Evaluation: named checkpoints, CPU FP32, strict preference for the
  correct one-token answer in both members of each 48-pair panel. The
  panels cover distinct item/place vocabulary in seen forms, unseen forms,
  and a new operation (apply the latest inspection before checking the
  two predicates). Seen eligibility from the prior training fixture is a
  positive control and is reported separately. Evaluation did not select
  data or checkpoints. Calibration numbers are conditional on the two
  listed answers and are not open-ended generation confidence.

This changes data coverage and surface variation together. It cannot
attribute any gain to a particular paraphrase, semantic counterexample,
or token count, and one paired seed does not establish scaling behavior.
The fixed target budget is 7,340,032 total targets per endpoint. Use the
[result](RESULTS.md), [machine record](result.json), and [panels](panels.json)
for scores, exact checkpoint identities, and audit counts.
