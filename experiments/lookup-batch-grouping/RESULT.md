# Grouping helped on this lookup task, but the recipe did not qualify

All six native ROCm trajectories finished at 4,096 updates and
786,432 supervised targets. The applied batches, learning-rate
traces, and starting weights matched the frozen design. After
update 1,872 the streams were identical. All 36 native evaluations
and the aggregate were independently checked against the study
receipts. Strict credit requires both answers in a matched pair.

## Transfer and acquisition

Each trajectory is novel pairs correct out of 64 at 512, 1,024,
2,048, 3,072, and 4,096 updates. The endpoint familiar column is
the positive control, not an additional transfer score.

| Start | Recipe | Novel trajectory | Endpoint familiar | Secondary novel / familiar | First sustained pass |
| ---: | :--- | :--- | ---: | ---: | :--- |
| 79 | Grouped | 9 → 36 → 55 → 54 → 62 | 64 | 62 / 64 | (1,024, 2,048], confirmed at 3,072 |
| 79 | Interleaved | 0 → 0 → 0 → 0 → 0 | 6 | 0 / 5 | Not observed; familiar failed |
| 103 | Grouped | 28 → 36 → 60 → 60 → 63 | 61 | 62 / 61 | (1,024, 2,048], confirmed at 3,072 |
| 103 | Interleaved | 0 → 0 → 0 → 0 → 33 | 59 | 39 / 59 | Not observed by 4,096 |
| 257 (new) | Grouped | 1 → 2 → 9 → 34 → 42 | 63 | 49 / 61 | Not observed on primary panel |
| 257 (new) | Interleaved | 0 → 0 → 6 → 18 → 6 | 64 | 11 / 64 | Not observed by 4,096 |

The grouped arm was ahead at every scored checkpoint in all three
starts, and remained ahead through 2,224 identical training updates.
On the two starts where both arms learned familiar lookup, the
endpoint advantage was **+30 and +36** on the primary panel and
**+23 and +38** on the secondary panel. Those are the cleaner transfer
contrasts. The +62 at start 79 cannot isolate transfer: interleaving
did not learn the familiar control (6/64 and 5/64). The secondary panel
checks dependence on the prompts and values, not independence of
training trajectories.

The groups at starts 79 and 103 first reached the 48 novel / 54
familiar threshold by 393,216 supervised targets, approximately
80.1 and 79.7 elapsed seconds from launch to checkpoint on this node.
Both passed again at 589,824 targets. No interleaved arm reached
the threshold by 786,432 primary targets. The new grouped start
reached 49/64 novel on the secondary endpoint only, not a sustained
primary acquisition.

## Decision

**Do not advance the batching recipe.** The frozen gate required all
familiar controls to pass on both panels. The two qualified starts
provide a bounded signal worth explaining without a training sweep;
the failed control stays in the report. There was no input-token
histogram match within modified individual updates. The evidence
therefore concerns these two batching constructions at matched
window rows and target marginals, not an isolated universal effect
of co-membership. It does not recommend a DarkMatter data policy.

[Machine-readable trajectories, control scores and provenance](result.json) ·
[Frozen pilot](README.md) · [Reproduce](REPRODUCE.md).

[Follow-up: matched raw gradients and sham check](PROJECTION.md).
