# DarkMatter A2: device Engram gradient audit (Phase 3B)

**Status:** mechanism verified; matched four-B70 canaries in progress. No capability or scale promotion yet.

## Why the decay hypothesis was rejected

The retained E3a and Run 0 optimizer checkpoints both place all twelve [2, 3, 4] Engram tables in sparse row-wise Adagrad, not in the dense Muon/AdamW groups. Their Engram table weight decay is zero and the table LR multiplier is 5. Dense Engram convolution, key and output projections are in the AdamW group (WD 0.1); the associated normalization weights are in its no-decay group. The fast-weight PKM pool is separate sparse state.

Every E3a Engram table was byte-identical from initialization to step 2,290, and no FP32 row accumulator changed. Near-init RMS was not decay evidence. The device lookup bridge passed only inputs that did not require gradients, so its backward never ran. A targeted CPU and single-B70 check confirmed that the patched bridge updates exactly rows 2, 3 and 7 on lookup IDs [2, 3, 3, 7], while the original updates none. The fix keeps the table outside dense autograd. [Model Lab fix and regression tests](https://github.com/supernovae/model-lab/pull/849).

## What the old endpoint measured

The original in-block E3a evaluator reproduced k=64 factual-value NLL deltas of +0.000625 for Engram off and -0.000466 for its stock token-scramble control. Greedy exact match was 0/256 with both branches enabled. Stock scrambling is not a table-row swap.

A separate contextual panel scored 128 distinct facts per multiplicity and 128 unseen algorithmic traces. At k=64, Engram off and a within-stream row shift gave -0.0031 and -0.0014 nats on the value span (paired 95% bootstrap intervals both include zero). PKM off raised loss by +0.532 nats. The row swap changed all 1,536 sampled onset retrieval vectors and the actual Engram residual at onset was nonzero. A useful projection or PKM interaction is distinct from the table learning facts; this result does not allocate training pressure to one branch. The panel has public-development status, not final holdout status.

## Historical late-step audit

| Run | Package file identity matches | Step 2,000 loss | Step 2,290 loss |
| --- | --- | ---: | ---: |
| Run 0 | `a5f1f794`, canonicalization disabled | 5.287264 | 5.307808 |
| E3a | `648d88e1`, GradientValve disabled | 5.654435 | 5.653210 |

The recorded validator protocol, tokenizer, packed validation hash and number of scored targets (65,536) match. The actual package file hashes do not. The two train streams used a common seed and packed-block order, but differ at 1,493,363 / 300,154,880 supervised target positions (0.498%); the late segment differs at 197,833 / 38,010,880 (0.520%). This does not attribute the cross-run loss gap to the canary. Both saved schedules are warmup then stable, not cooldown. The archival comparisons do not substitute for an identical-code clean baseline.

## Matched test and decision

A2 uses seed 42, 32 x 4,096 targets per update across four B70s (ZeRO-2, BF16 stochastic-rounding master mode and compiled Transformer blocks). The canaries use the original E3a training bytes, each to 300 updates / 39,321,600 targets; the only training treatment is the repaired device sparse backward bridge. Compare full, Engram off, PKM off, both off, and an address-preserving within-stream donor control. Track fact exposure in the trainer-visible stream. Check row updates, recall, algorithmic controls and throughput separately. The promotion bar remains +0.15 nats at k=64 for both zero and swap, alongside recall and algorithmic controls. Longer clean A2 and the valve-free SubspaceBus comparison are gated on qualifying evidence.

No raw corpora, local file paths, weights, or untouched external details are published here.

### Four-rank bridge-only negative control

The step-200 verified checkpoint from the initial bridge-only treatment still has **0 of 1,836,180 Engram rows** changed and **0** FP32 accumulator increases. The isolation test on one B70 did not cover the whole-parameter ZeRO-2 route. That route executes `SecondaryReplica(sharded=False)` inside the sharded engine, so the historical microbatch executor still passes an explicit model-parameter list to backward. This prunes the added activation leaf. The merged Model Lab fix includes the gate for both non-sharded call sites. The final comparison on the E3a pin uses the bridge change **plus** the corresponding executor gate, with the unchanged original arm as control; the rest of the recipe stays matched. Do not interpret the bridge-only run as the full repair or use it for the promotion decision. The 500-update native GRMC probe cadence falls outside the 300-update runs, so checkpoint ablations provide the capability readout rather than inline GRMC results.
