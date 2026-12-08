# The right suffix gained score even when it lost the decision

[Reference trajectories](REFERENCE-SPECIMENS.md) ·
[Earlier calibration](SUFFIX-READOUT.md) · [Measured results](paired-native-result.json)

The previous probe's shuffled labels were too easy to predict. A second
control confirmed that the problem persists even after subtracting the
shared candidate label mass. A separate measurement then asked a
narrower question: **does the model's own score move toward the right
suffix when the evidence changes?** That measurement needs no fitted
readout.

| Balanced checkpoint, update 1,536 | Correct direction after tag and order swap | All four native decisions correct | Worlds: correct direction for all eight crosses | Worlds: all native decisions correct |
| --- | ---: | ---: | ---: | ---: |
| 283, behavioral positive | 488/488 | 488/488 | 61/61 | 61/61 |
| 281, partial acquisition | 457/488 | 40/488 | 57/61 | 4/61 |

Holding the hint fixed, each cross tests both opposing tags in both
candidate orders. Seed 281 reacted in the expected direction in 93.6%
of crosses, but made all four correct choices in only 8.2%. The
full-label contrast had median 1.357 nats of mean continuation
log-probability, versus 15.865 for seed 283 on the same panel. The
suffix-token-only calculation gave the same aggregate direction and
strict-decision counts. A response to the cue can be too small to make
the right answer win. This result shows the direction in the native
scores. It does not establish what circuit produces it, whether a
single-prompt correction works, or that the 488 overlapping contexts
are independent trials. They come from 61 value-pair worlds across
nine suffix families, all at the same exposure.

## Exact control: a zero-mean shuffle can still score perfectly

For a fixed hint and opposite tags L/R, take the state difference
L minus R in order AB, and subtract the same difference in order BA.
A feature encoding only tag, only the ordered candidate pair, or their
additive combination gives zero. For an oracle that emits the selected
suffix one-hot the difference is exactly `2k`, where
`k = e_A − e_B`. The nine fit suffix families span the seven-dimensional
zero-sum subspace. On this exact fixture, the unchanged linear ridge fit
scored **488/488**. Each of the three shortcut fixtures scored **0/488**.

The fit used a zero intercept, with penalty
`max(1e-12, 0.01 * trace(XᵀX) / 8)` for this eight-coordinate fixture.
For each of 32 draws, the fit response was multiplied by one sign per
world, shared by its eight hint/tag variants. Use the low bit of the
first SHA-256 byte of `suffix-signed-v1:{draw}:{world}` to select a minus
sign for draws 0–31; the world is the three-letter prefix/suffix-pair ID
from the [panel design](suffix-readout-design.json). The gate was a
15-percentage-point lead over the strongest shuffle. Draws 4, 8, 10
and 31 also scored **488/488**; the oracle could not pass the gate.

The expectation of a signed target is zero, but this does not make a
finite fit's *sign accuracy* zero. In the fixture the signed fit
cross-product is proportional to
`sum_world(sign_world * k_world k_worldᵀ)`, a signed sum of edge
outer products on the suffix graph. Many worlds reuse a fit edge.
Residual positive alignment can carry across held edges; classifying
only the signs discards how large that alignment is. A positive
scalar multiple of the true direction would still give every ranking
correct. The recorded counterexample rules out this null gate as
a general instrument even for a perfect representation. It gives
no conclusion about the presence or absence of internal features.
We stopped the **fitted neural probe** before loading any checkpoint.

## Replay the separate native-only measurement

Rebuild the original fit and held rankings byte-for-byte using
[the existing commands](SUFFIX-READOUT.md#rebuild-the-panels). Use
the [reference setup](REFERENCE-SPECIMENS.md#native-replay) and its
manifest to bind both checkpoints, and pin Model Lab at
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`. Read the held ranking
using `klab.evaluation.rankings.read_ranking`. For the measured FP32
path, call `klab.evaluation.inference.load_run` with CPU and the
expected checkpoint SHA-256, then set the *in-memory scoring*
runtime precision to FP32 using a copied run/config. Leave the
stored run untouched. `klab.probes.scoring.encode` and
`score_encoded_choices` yield the native mean continuation
log-probabilities. The CLI's stored scoring precision need not be FP32.
The measured batch native scores matched all 18 FP32 singleton
checks in each run within 0.0002 nats (observed maximum error zero).
For the secondary measure, compare the two suffix-token logits
at the last token of the forced, identical answer prefix.

Group rows by world, hint and one declared left/right tag pair.
Let `m_o,t = score(A) − score(B)` with **A and B fixed as label
identities**, not the displayed positions, and order `o` either AB or BA.
Compute `m_AB,L − m_AB,R − m_BA,L + m_BA,R`. One direction check
passes when this exceeds 0.000001. All four native decisions pass
when the signs of the four original margins, in that order, are
positive, negative, negative, positive, each outside the tie band.
A world passes if all eight checks of that type pass. Require full
agreement on 283 before reading 281. The 281 direction qualification
was at least 80% of crosses and half of worlds; the result cleared it.
Do not reuse that criterion for an internal readout or for a claim
of usable independent predictions.

The two CPU loads and readouts took about **26.5 seconds** together,
excluding process startup. No GPU training, fitted analysis on
neural states, new dataset, or inference-time correction ran.

## At matched exposure, the two starts learned at different rates

The same fixed measurement was rerun at updates 0, 512 and 1,024;
the terminal entries above are reused. Before replay, each capability
gate was set to 80% of crosses and 50% of worlds for its own metric.

| Seed | Update | Applied targets | Correct direction | Strict native decisions | All-direction worlds | Strict native worlds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 281 | 0 | 0 | 275/488 | 0/488 | 2/61 | 0/61 |
| 281 | 512 | 98,304 | 223/488 | 0/488 | 10/61 | 0/61 |
| 281 | 1,024 | 196,608 | 350/488 | 0/488 | 41/61 | 0/61 |
| 281 | 1,536 | 294,912 | 457/488 | 40/488 | 57/61 | 4/61 |
| 283 | 0 | 0 | 204/488 | 0/488 | 0/61 | 0/61 |
| 283 | 512 | 98,304 | 488/488 | 488/488 | 61/61 | 61/61 |
| 283 | 1,024 | 196,608 | 488/488 | 488/488 | 61/61 | 61/61 |
| 283 | 1,536 | 294,912 | 488/488 | 488/488 | 61/61 | 61/61 |

Seed 283 passed both gates between updates 0 and 512 and stayed
perfect on this panel. We cannot order the two acquisitions inside
that interval. Seed 281 passed the direction gate between 1,024 and
1,536, and never passed the strict gate at a retained checkpoint.
At update 1,024 its correct direction already covered 350 crosses and
41 entire worlds, while none of those four-choice crosses were jointly
correct. Near-zero signed margins can have either sign: at update 0
the median cross margin was below 0.0001 in magnitude for both starts,
and neither passed the direction gate. The threshold is operational,
not an assertion of a sharp transition.

These are two selected starts, not a population estimate. Replay by
selecting each named checkpoint in the reference manifest with its
digest and otherwise following the same held-panel measurement.
[Trajectory receipt](paired-native-trajectory.json) records the exact
checkpoints, counts by suffix family, and native parity. Six additional
CPU readouts took about 112 seconds of summed run time, measured
on two concurrent four-thread processes. No training ran.

## A cue can move both orders in the right direction and still lose

The aggregate cross sums the movements under the two choice orders.
It can pass when only one order reacts correctly. To separate the
effects, hold choices and hint fixed within each order. Let
`m_L` and `m_R` be displayed-left-minus-right score margins under
the tags selecting the left and right choices respectively. Then
`d = (m_L − m_R) / 2` is the response to the tag and
`b = (m_L + m_R) / 2` is the average preference in those two prompts.
Substitute `m_L = b + d` and `m_R = b − d` into the native strict
choice inequalities: both answers win exactly when
`d > |b| + 0.000001` nats. Correct movement alone only requires
`d > 0.000001`. The cross direction score is twice the sum of
the two order-specific `d` values.

| Seed / update | Crosses moving correctly in aggregate | Of those, one order moved correctly | Of those, both orders moved correctly | All four native decisions correct |
| --- | ---: | ---: | ---: | ---: |
| 281 / 1,024 | 350 | 209 | 141 | 0 |
| 281 / 1,536 | 457 | 200 | 257 | 40 |
| 283 / 512 | 488 | 0 | 488 | 488 |

At 1,024, most of 281's positive crosses got their direction from one
choice order. At 1,536, both orders moved the right way on 257 crosses,
but on **217 of those 257** the effect still failed to beat the
score preference in at least one order. The strong checkpoint cleared
both conditions across all 488. The average preference is a property
of these paired outputs, not evidence of a global bias or a known
internal circuit.

At the 281 endpoint, both orders moved correctly in all eight crosses
in 32/61 worlds; 283 did so in 61/61. The
[receipt](paired-native-margin-gap.json) reports per-family counts and
the 3×3 crossing of order-specific outcomes. Its rows and columns
are AB and BA, with bins no correct movement beyond tolerance,
positive movement too small to win both tags, and both tags correct.
Repeated observations on this held panel are diagnostic; do not
tune a correction on it and call that independent validation.

Replay the same native FP32 scorer and grouping on the three exact
checkpoints above. Compare `d > |b| + epsilon` with native strict pair
decisions and require item-level agreement. All three reruns also
reproduced the prior native and suffix-only receipts and FP32
parity checks. The three reads took about 50 seconds of summed
CPU run time excluding startup. No weights were changed.
