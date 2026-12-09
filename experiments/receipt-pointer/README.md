# Can a model follow a pointer to the right receipt?

[Workshop catalog](../README.md) · [Exact replay](REPRODUCE.md) · [Protocol](results/protocol.json) · [Results](results/result.json)

In the [unmarked receipt pilot](../receipt-binding/README.md), a
4.52M-parameter model could report an agreed result but failed when the
receipts disagreed. Here an additional `L` or `R` token after the original
tag either identifies the applicable displayed row or is an irrelevant
control based on which record is recent and the original tag. Both runs
keep the same queried ID, examples, target text, order, and starting
weights. The marker alone predicts at most 50% of the disagreeing items.

The native packing audit removed the marker to recover the original
ordered stream byte for byte at the row level. The two marked streams
have identical loss masks, sequence lengths, and target tokens. The
4,096 changed training rows differ by exactly one token each. Both arms
use seed 619, one Arc Pro B70 in BF16 for training, and the same 96
supervised targets per update. Evaluation uses CPU FP32 exact generation.
The held panel contains 64 pairs of familiar checkpoint IDs unseen as
pairs in training; it is the same development panel as the first pilot.

A strict score counts a pair only if every relevant variant is right
across display orders, verdict assignments, record ages and tags.
The pilot requires at least 58/64 in agreement and conflict at the
endpoint and at least 58/64 conflicting pairs that pass both the
ordinary valid-marker and switched-marker panels. To test cue use
directly, the switched panel changes only the marker, keeps the queried
ID fixed, and scores the verdict on the now-marked receipt. It is a
diagnostic of following the marker, not a test of ID-lookup correctness.

## Result: the supplied pointer was enough

| Applied targets | No marker (previous pilot) | Sham marker | Correct marker |
| ---: | ---: | ---: | ---: |
| 49,152 | 0/64 | 0/64 | 64/64 |
| 98,304 | 0/64 | 0/64 | 64/64 |
| 147,456 | 0/64 | 0/64 | 64/64 |

Counts are complete conflicting groups; all three runs scored 64/64
on agreement throughout. The sham arm briefly reached 1,100/2,048
individual conflict items at 98,304 targets, but still completed
zero groups. An aggregate score would have obscured the difference.

At the valid arm's endpoint, flipping only the marker switched
all **2,048/2,048** conflicting answers to the verdict in the other row.
All 2,048 agreements stayed correct. This separates **using a supplied
selection** from **finding the applicable receipt from its ID**. The first
is learnable under this budget and seed; we have not shown the second.
The cue is an externally supplied source of information. No evidence here
that the model knows whether the supplied pointer is trustworthy.

**Decision.** Typed receipt interfaces should resolve the ID by exact
matching. If neural ID matching matters, compare balanced single-token
aliases with the current multi-token IDs in a fresh, length- and
position-controlled panel. Keep marker-following as the positive
control; test missing evidence only after the unmarked selection task
qualifies. No scale, architecture or abstention claim.

Run IDs: `mol-receipt-pointer-valid-619-b70` and
`mol-receipt-pointer-sham-619-b70`, completed on 2026-12-09 UTC.
Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`,
PyTorch 2.15.0+xpu. Each native train process took about 45 seconds on
one B70; the 28 native CPU eval shards plus verification finished the
whole comparison in under three minutes. Rebuilding from the documented
commands reproduced the protocol and pack fingerprints. No independent
training replicate has been run.
