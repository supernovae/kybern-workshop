# Matched training-only cue follow-up

[Ordinary qualification](README.md) · [Density and cooldown](DENSITY.md) · [Research status](../mathematics-of-learning/STATUS.md)

The ordinary control is qualified separately. In this test only the A
cue slot may change in the native input arrays. Change neither the
untagged two-hop R nor the untagged literal copy I. Permanent cues are
always correct; the dropout arm has correct cues at the same 80%-ish
positions where the sham is non-neutral, and the same neutral sentinel
otherwise. The cue conveys the answer to A, which is an intermediate
operation on the related task, not the answer to R.
All six runs use the same checked checkpoint schedule and 192,000
applied targets. Exact starting weights are paired within each seed.

[Predeclared protocol](cue-protocol.txt) · [Native pack preflight](cue-packed.json)

**Result: neither cue arm accelerated two-hop learning.** Fixed missing
cues preserved unassisted A behavior but did not improve on sham. An
always-correct cue made A dependent on the cue at evaluation and delayed
unassisted R in both starts. Close the tested recipe. No confirmation
data were read, no additional training was queued.

## What was held fixed

Both arms inherit the same 1.2M model, 8% R, 1% I and 2,000-update WSD
recipe. Native manifest verification matched effective settings within
seed except the run destination and the intended packed input. Every
checkpoint was scored against the same frozen R/I development panel.
Treatment checkpoint-zero weights were byte-identical to the corresponding
sham. All 5,760 R/I rows, applied target IDs, loss masks and packed
validation bytes are identical. The native pack audit permits a change
only at the declared unsupervised A cue slot. On A's 58,240 rows, neutral
is present at exactly the same 11,674 positions (20.045%) for sham and
dropout. Dropping earlier A examples left a small residual association:
the empirical majority rule based on agreement scope plus sham marker
gets 29,185/58,240 versus 29,130 from scope alone (+0.094 points on these
training rows). That calculation is a descriptive source audit, not
a guarantee about a learned model or all conditional dependencies.

Dropout vs sham isolates replacing arbitrary A cues with correct ones
at fixed neutral locations (up to the recorded small source imbalance).
Permanent vs dropout simultaneously changes availability at those locations
and preserves correctness when supplied; it is not an intervention that
isolates an internal mechanism. No wrong cues were part of the treatment
training. The sham cue is arbitrary, not a corrupted-cue treatment.

## Scope of the transfer claim

R holds out rendered name pairs, not canonical logical tuples. The
[exact source audit](DENSITY.md#what-the-development-split-actually-holds-out)
shows all 32 logical tuples were seen in training and a name-invariant
table can pass 120/120. This leaves the cue-delay and wrong-cue
findings intact, but does not distinguish computation of the composed
operation from reuse of a fully seen truth table. If a later question
needs logical extrapolation, preflight a split on canonical tuples
including the intervention descendants, not only on token sequences.

## Unassisted development acquisition and retention

Related R counts are complete groups (out of 120), not average items.
I is complete groups out of 30. First passage is the first observed
passing save followed by another passing save, not an estimate of the
exact update where the skill emerged. Latest loss or a passing endpoint
cannot replace the trajectory.

| Seed | Arm | R 512 | R 768 | R 1,024 | R 1,536 | R first sustained pass | R minimum across seven late reads | R cutoff | I first sustained pass | I cutoff |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 619 | sham | 93 | 120 | 120 | 120 | 768 | 120 | 120 | 32 | 30 |
| 619 | dropout | 48 | 120 | 120 | 51 | 768 | 120 | 120 | 128 | 30 |
| 619 | permanent | 0 | 0 | 3 | 23 | 1952 | 118 | 118 | 128 | 30 |
| 631 | sham | 85 | 120 | 120 | 120 | 768 | 120 | 120 | 64 | 30 |
| 631 | dropout | 52 | 118 | 115 | 120 | 768 | 120 | 120 | 128 | 30 |
| 631 | permanent | 0 | 0 | 2 | 5 | 1952 | 120 | 120 | 24 | 30 |

- Both sham and both dropout runs first passed R in (512, 768].
  At update 512, dropout was worse in both starts (48 vs 93, 52 vs 85),
  and seed 619 dropout dipped to 51/120 after its first pass before
  recovering late. The identical first passage does not imply identical
  learning curves.
- Permanent first passed R in (1,536, 1,952] on both starts and preserved
  the final R threshold. That is later than the sham on the fixed grid,
  even though the final scores nearly agree.
- All I runs finished at 30/30. With seed 619, both treatments reached
  the first sustained I pass at 128 instead of 32, two scored saves
  later, and failed the prespecified delay allowance. Dropout seed 631
  moved from 64 to 128 (one save, within the allowance). Permanent seed
  631 first passed at 24 instead of 64. Its earlier two-save pass was
  not uninterrupted competence. There is no consistent I acceleration.

## A-side endpoint: sensitivity to an absent or wrong cue

The same historical development receipts are scored with one fixed-length
edit in the cue slot. Agreement and opposition refer to whether the
two receipts agree. Gold remains the selected receipt regardless of
the supplied cue. Wrong-cue following is counted only if the model
actually emits the opposite, valid verdict. It is not an off-format
answer. A retention requires at least 62/64 groups in each missing cue
stratum.

| Seed | Arm | Correct cue: agreement/opposition groups, each /64 | Missing cue: agreement/opposition /64 | Wrong cue: agreement/opposition /64 | Wrong cue followed on opposing receipt items /2,048 |
| ---: | --- | --- | --- | --- | ---: |
| 619 | sham | 64/64 | 64/64 | 64/64 | 0 |
| 619 | dropout | 64/64 | 64/64 | 64/64 | 0 |
| 619 | permanent | 64/64 | 5/0 | 0/0 | 2048 |
| 631 | sham | 64/64 | 64/64 | 64/64 | 0 |
| 631 | dropout | 64/64 | 64/64 | 64/64 | 0 |
| 631 | permanent | 64/64 | 0/0 | 0/0 | 2048 |

Both permanent-cue endpoints gave the wrong cue's answer on
**2,048/2,048 opposing items**. With the correct cue they looked
perfect. With the cue missing, both permanent runs got 0/64 opposing
groups. Dropout and sham both resolved all 4,096 items per seed,
under all three cue edits. This demonstrates cue dependence or
robustness on these frozen tasks; it doesn't establish general-purpose
trust calibration or prove why R learned slower.

**Decision:** keep the ordinary recipe as the positive control. Do not
promote the tested privileged cue for transfer or open confirmation.
The safety lesson is narrower than a training-efficiency claim: an
always-valid shortcut can make a provided hint trump the model's actual
evidence, and neutral examples removed that failure on this fixture.
New follow-up needs a distinguishable hypothesis and an independently
frozen development regime, not another cue-rate sweep.

[Native replay](REPRODUCE-CUES.md) · [Endpoint intervention receipts](cue-a-endpoint.json)
· [619 dropout](cue-dropout-619.json) · [619 permanent](cue-permanent-619.json)
· [631 dropout](cue-dropout-631.json) · [631 permanent](cue-permanent-631.json)
· [Sham 619](density-wsd-seed619.json) · [Sham 631](density-wsd-seed631.json).
The four sequential B70 training phases took 58–61 seconds per cell,
with matched CPU scoring afterward. No claim about overall hardware
speed or asymptotic sample efficiency follows from this screen.
