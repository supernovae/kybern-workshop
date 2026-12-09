# Can a model retrieve the result for a specific checkpoint?

[Mathematics of Learning](../mathematics-of-learning/README.md) · [Open questions](../mathematics-of-learning/OPEN-QUESTIONS.md) · [Replay](REPRODUCE.md)

Give a model two synthetic run receipts with checkpoint IDs and pass/fail
verdicts. Change only the requested ID. The answer must flip when the
receipts disagree and stay the same when they agree. The newest receipt
may be unrelated. A separate tag is an irrelevant edit. An exact join
is the source oracle.

One ordinary baseline comes before any coverage or missing-evidence
comparison. The evaluation crosses all four verdict assignments, both
record orders, both recency assignments, both queried IDs and both tags.
The 64 unordered held pairs are disjoint from train and validation;
half share one ID component. IDs themselves may be shared across splits.
Each pair has 32 agreeing and 32 conflicting items. Strict credit
requires all 32 in the relevant slice. Ignoring the query caps conflict
item accuracy at 50% and leaves zero strict groups.

One B70, BF16, PyTorch 2.15.0+xpu, 4,524,800 parameters, seed 619,
Lab commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe. Run
**mol-receipt-binding-619-b70**, complete. Data revision is the
[generated source hashes](results/plan.json). The [native pack check](results/pack-audit.json)
verified all 8,192 training and 2,048 validation rows, with two verdict
tokens plus EOS supervised per row (96 targets per update). There
were no tokenized prompt collisions within the splits.

| Update | Supervised targets | Agree: items · strict groups | Conflict: items · strict groups | Every conflict answer |
| ---: | ---: | ---: | ---: | :--- |
| 512 | 49,152 | 2,048/2,048 · 64/64 | 1,024/2,048 · 0/64 | pass |
| 1,024 | 98,304 | 2,048/2,048 · 64/64 | 1,024/2,048 · 0/64 | fail |
| 1,536 | 147,456 | 2,048/2,048 · 64/64 | 1,024/2,048 · 0/64 | fail |

The frozen endpoint needed at least 58/64 strict groups in **both**
slices. Changing the query never changed a conflict prediction
(0/1,024 query swaps at each checkpoint). Both ID strata had identical
scores. The result did not simply follow the first, last, or newest
record: all conflict predictions were the same label at a given save.
Every sham edit left the prediction unchanged; overall item accuracy
was 75% at all three saves.

A deterministic sample of 16 familiar training pairs also passed
16/16 agreeing and 0/16 conflicting groups at the endpoint. Failure is
not exclusive to transfer. Exact generation doesn't tell us whether
weaker evidence-dependent score movement was present.

Training completed in 45 seconds from launch. The first evaluation
rejected the full panel at the 2,000-item cap before scoring. Four
1,024-item shards preserved all prompts, answers and groups and scored
all three checkpoints in 22 seconds on the host CPU. No retraining.

**Decision:** This baseline did not qualify checkpoint binding and
does not support missing-evidence training, a coverage recommendation
or a scale-up. For a typed interface, use the exact join. A new neural
assay needs a demonstrated in-format conflicting-receipt control.

[Held results](results/result.json) · [Familiar results](results/familiar-result.json) · [Shards](results/score-shards.json)

## Does the first answer score still respond to evidence?

An exploratory CPU replay used the three saved checkpoints and the
unchanged 4,096 prompts. The pinned tokenizer verifies that the first
answer tokens of “ pass” and “ fail” are 959 and 339. In the native
ranker, continuing with “ pa” and “ f” respectively requests exactly
one token, so the log-probability difference is the first-decision
logit margin. This uses neither generated later tokens nor a fitted probe.

For each conflicting pair, keep order, recency and tag fixed. Switch the
requested ID, then repeat with the receipts' verdicts reversed. Require
the margin to move toward the correct verdict in **both** assignments
(above 0.0001 nats each). An ID-only margin preference cannot pass both.
For a second, more conservative screen, require both changes to exceed
the largest same-cell tag-only movement plus the tolerance. This is an
exploratory control, not a statistical significance test.

| Update | Both directions / 512 cells | Both larger than tag edit / 512 | All conditions correct / 64 worlds |
| ---: | ---: | ---: | ---: |
| 512 | 0 | 0 | 0 |
| 1,024 | 0 | 0 | 0 |
| 1,536 | 16 | 0 | 0 |

Median signed query effect was zero at every save. At the endpoint,
14 passing-direction cells had different ID prefixes and two shared a
prefix. None cleared its sham comparator or changed the binding
conclusion. The observable first decision did not yield a robust
evidence response under this screen; this does not rule out weaker
or internal representations. No training, threshold tuning, or
change to the original qualification gate.

[Frozen readout declaration](results/first-token-protocol.json) ·
[Readout results and native hashes](results/first-token-result.json).
