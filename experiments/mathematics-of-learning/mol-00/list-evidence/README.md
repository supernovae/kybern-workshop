# Retained-checkpoint evidence contrast

[Mathematical reference](../query-coverage/RESULT.md) | [Frozen panel](panel.json)

This is a development-only behavior check, not a training comparison. Use
both varied-name 9.98M list lookup checkpoints at 2,048 updates from the
[identifier study](../../../darkmatter/capability-directed/iterator-state/README.md#identifier-diversity-across-model-sizes).
Preserve the original prompt form and reuse known value strings, but use
24 base tuples and their target-changing alternates that do not occur
in either original training arm or the prior evaluation panel. This
exclusion is at literal tuple level, independent of identifier spelling.
The first 24 prior unseen-name chain templates supply the shape, so this is
a fresh list-value contrast, not an untouched shape or identifier family.

For each family there are five exact-answer prompts:
plain (original instruction), full (with the hidden-entry legend),
alternate (change the requested value only), sham (hide a different
entry), and missing (hide the requested entry). The reference reads the
declared index and returns the string value or 'unknown' when that entry
is hidden. Scores are case-sensitive generated first lines with an
eight-token completion cap. An output that doesn't finish is wrong.

Freeze the gate before evaluation: each seed needs at least 16/24 on plain
and full can lose at most four items relative to plain. If the gate fails,
do not infer an abstention weakness or benefit; the probe hasn't
established ordinary task performance in this format. If it passes, report
the joint full/alternate tracking rate, full/sham preservation rate, and
full/missing conditional abstention. Also report individual scores.
This is a two-seed diagnostic and does not establish transfer to other
decision tasks. No retraining or accelerator job.

## Reproduce

Use the original run's verified runtime and a fresh output directory.
For each original `large-varied-43` and `large-varied-47` run, use the
step-2,048 checkpoint matching [the result digest](result.json).
Run `klab checkpoint verify CHECKPOINT --json` then
`klab eval RUN_ID --runs-dir STORE --checkpoint CHECKPOINT --backend cpu --answers panel.json`.
The panel already has the exact keys. Independently validate them by
parsing each list literal (no execution required), extracting the index
from the question, and returning its string repr or `'unknown'` when
the chosen slot is `'<hidden>'`. Check that each alternate changes
the queried slot alone, each sham hides a different slot alone, and
each missing case hides the queried slot alone. Compare IDs within
families; individual scores are not joint scores.

[Readout](RESULT.md)
