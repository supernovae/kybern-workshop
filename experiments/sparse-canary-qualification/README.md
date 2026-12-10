# Can an ordinary model learn both sparse canaries?

[Workshop catalog](../README.md) · [Design](../mathematics-of-learning/methodology/learning-spillover/SPARSE-CANARY.md) · [Native replay](REPRODUCE.md)

**Completed ordinary qualification: the gate was not met.** The sparse-canary hypothesis requires
a measurable acquisition interval in both the untagged two-hop lookup
and the separate literal copy task. A successful source oracle does not
establish that a model learns either one at sparse exposure.

Follow-up: [matched ordinary density comparison](DENSITY.md).

## Frozen native preflight

Use the existing 1,197,440-weight receipt core, isolated 64-token chat
rows, batch size 32, AdamW, BF16 XPU and the pinned 1,024-token tokenizer.
This first ordinary screen uses seed 619 on one Arc Pro B70. Fix 2,000
updates, 192,000 supervised targets, and the checkpoint grid
0, 32, 64, 128, 256, 512, 768, 1,024, 1,536, 1,952, 1,984, 2,000.
No adaptive choice was made after seeing results.

| Part | Packed rows | Supervised targets |
| --- | ---: | ---: |
| Ordinary receipt selection A | 62,720 | 188,160 |
| Untagged related two-hop lookup R | 640 | 1,920 |
| Untagged independent literal copy I | 640 | 1,920 |

All three preparations passed the native array check before training.
Every output, loss mask, evaluation row and canary input position was
identical. The only changes are at one unsupervised cue slot on A rows,
with exactly 12,544 neutral A slots in both sham and dropout and none
in the permanent preparation. These are prepared streams, not three
training results. Actual target accounting is verified from the run.

The development and confirmation panels each contain 840 rendered
examples: 120 related six-item groups and 30 independent four-item
public-fixture groups, on different pairings of known component families.
The source oracle checks answers using the equivalent Boolean transition.
The reduced parity shortcut fails 90 of the 120 related groups after
counterfactual edits. Each panel uses one parity color per paired family;
rendered token sequences are distinct across groups and held splits.
This is not 120 independent families. Family dependence is not erased
by disjoint member IDs; exact-group counts here are descriptive.
No coherence significance and no confirmation scores are reported.

Development SHA-256: `e9ea5da3070ff8abe3369eb3d2cf19c7677c5b25165197a117eb6b3cd6c45c46`.
Confirmation SHA-256: `fa24710a3e30fd49ff57a42aa2140b32d5692a409080f1c603da7be478760dc3`.

## Decision at cutoff

Require at least 108/120 exact related groups and 27/30 exact independent
groups on two consecutive fixed saves, with a measured nonzero below-gate
point in each trajectory and both thresholds retained at cutoff. No single
seed authorizes a treatment conclusion. If a canary never qualifies or
is already at ceiling at the first nonzero save, record which capability
and interval are unmeasurable before designing another comparison. No
informative-cue arm will be started merely because the baseline finishes.

## Result: the ordinary arm did not qualify

Seed 619 completed all 2,000 updates on one B70 and all 12 verified
checkpoints were scored with native exact CPU evaluation. The trainer
process took 57 seconds including startup; scoring and receipt checks
took another 17 seconds. [Machine-readable readout](result.json), including
checkpoint and answer-receipt SHA-256 identities.

| Update | Related complete groups | Related exact items | Independent complete groups |
| ---: | ---: | ---: | ---: |
| 0 | 0/120 | 0/720 | 0/30 |
| 32 | 0/120 | 363/720 | 28/30 |
| 64 | 0/120 | 307/720 | 30/30 |
| 128 | 15/120 | 414/720 | 30/30 |
| 256 | 6/120 | 381/720 | 0/30 |
| 512 | 0/120 | 361/720 | 30/30 |
| 768 | 0/120 | 502/720 | 30/30 |
| 1,024 | 42/120 | 519/720 | 30/30 |
| 1,536 | 71/120 | 645/720 | 30/30 |
| 1,952 | 4/120 | 594/720 | 30/30 |
| 1,984 | 24/120 | 615/720 | 30/30 |
| 2,000 | 23/120 | 613/720 | 30/30 |

Independent copy cleared the bar at updates 32 and 64, before any
nonzero below-gate observation, dipped to 0/30 at 256 (all 60 `fail`
answers were out of the accepted format), then recovered. That first pass
is interval-censored, not a measured stable rate. Related lookup peaked at
71/120 whole groups at update 1,536, below the required 108/120, and
finished 23/120 even though 613/720 items were exact. The broad item average
does not qualify the composed task.

On the endpoint's 69 correctly answered base worlds, changing **which
first receipt applies** gave the correct changed answer in only **24/69**.
Editing its selected value, editing the selected final value, and editing
the unselected final value each preserved or changed the answer correctly
in 69/69; editing the unselected first value passed 68/69. Those are
paired behavioral readouts on a selected subset, not proof of an internal
algorithm or independent repeats. On all 120 base worlds the query-flip
pair passed 24/120. The related readout does not reduce to a failed final
format check, but it still does not establish why routing is unstable.

**Decision:** close this 1.20M, 1%-per-canary ordinary qualification cell.
Do not launch either informative arm, consume the confirmation panel, or
claim an effect (or lack of effect) from the unrun contrasts. If the
hypothesis is selected again, first qualify ordinary two-hop lookup with
the *same* panel contract and one predeclared, more frequent route
exposure or a qualified source regime. That would answer whether this
task can be acquired reliably, not rescue the original 1% comparison.
Set a finer early read on literal copy only if a usable related assay
makes the comparison valuable.
