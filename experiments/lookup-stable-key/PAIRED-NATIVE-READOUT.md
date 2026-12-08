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
