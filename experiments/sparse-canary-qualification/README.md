# Can an ordinary model learn both sparse canaries?

[Workshop catalog](../README.md) · [Design](../mathematics-of-learning/methodology/learning-spillover/SPARSE-CANARY.md) · [Native replay](REPRODUCE.md)

**Draft: ordinary qualification.** The sparse-canary hypothesis requires
a measurable acquisition interval in both the untagged two-hop lookup
and the separate literal copy task. A successful source oracle does not
establish that a model learns either one at sparse exposure.

## Frozen native preflight

Use the existing 1,197,440-weight receipt core, isolated 64-token chat
rows, batch size 32, AdamW, BF16 XPU and the pinned 1,024-token tokenizer.
This first ordinary screen uses seed 619 on one Arc Pro B70. Fix 2,000
updates, 192,000 supervised targets, and the checkpoint grid
0, 32, 64, 128, 256, 512, 768, 1,024, 1,536, 1,952, 1,984, 2,000.
No adaptive choice after seeing results.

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
