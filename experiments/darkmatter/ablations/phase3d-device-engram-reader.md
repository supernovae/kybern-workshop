# DarkMatter A2: frozen Engram reader payload control (Phase 3D)

Follow-up to [Phase 3C](phase3c-device-engram-dose.md). **Status:** test completed; the attempted payloads did not qualify as a positive control.

Freeze the verified repaired A2 checkpoint at update 300, including the trunk, PKM, Engram weights, projections and read gate. Select the first 8 pairs of the frozen k=64 pairing plan (16 distinct facts). All 12 address streams matched between the fitting and novel tags and selected addresses were distinct. In the scored prompts, each selected address occurred only at the intended first-answer position. The exact-map reference returned 16/16 correct labels; the zero edit reproduced baseline logits/margins and instrumentation exactly. We did not write new data to the checkpoint, train a model or use the untouched final holdout.

Fit one sign-opposed vector per pair on its observed-tag first-answer contrast only, at three per-vector RMS radii. Use the same vector in both reader interventions: **value-only** supplies it to the value projection while leaving the native destination key and gate unchanged; **coupled** supplies it to both projections. The convolution and downstream model remain active. These are position-local substitutions before the projections, not a persistent table rewrite. Compare correct direction, swapped direction, and random sham at the same vector norm, holding each tokenized evaluation prompt fixed. Fit on observed tags and evaluate on disjoint novel tags. The primary paired cohort was fixed before scores. A reversal requires correct direction to prefer the correct value and swapped direction to prefer the alternate; a strict pair requires this for both cues.

As a downstream sensitivity comparison, fit an independent vector after the Engram module with an RMS cap of 0.20, near the largest delivered value-only residual. This bypass has a different port and a longer optimization budget (36 gradient steps, versus 12 at the row input). An initial best-of-fit pass selected its zero initial vector; to deliver nonzero signal we separately report the best nonzero candidate. BF16 rounding and the actual per-cue fit resulted in a median delivered delta of 0.0726 RMS; this is not equal delivered amplitude, an equal-compute comparison, or a proposed production edit.

| Port | Input RMS cap | Fitting-tag first margin lift | Held-tag first correct vs swap | Held-tag first correct vs sham | Strict first / span reversals (of 8) | Max sigmoid gate change | Median delivered residual delta RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Value only | 0.0002 | -0.0024 | -0.0010 | -0.0024 | 0 / 0 | 0.0000 | 0.0005 |
| Key and value | 0.0002 | -0.0024 | -0.0010 | -0.0024 | 0 / 0 | 0.0053 | 0.0010 |
| Value only | 0.0200 | -0.0006 | +0.0010 | +0.0037 | 0 / 0 | 0.0000 | 0.1528 |
| Key and value | 0.0200 | -0.0006 | -0.0039 | -0.0024 | 0 / 0 | 0.2874 | 0.1434 |
| Value only | 0.0800 | +0.0045 | +0.0061 | -0.0017 | 0 / 0 | 0.0000 | 0.2083 |
| Key and value | 0.0800 | +0.0045 | +0.0024 | +0.0027 | 0 / 0 | 0.5369 | 0.2101 |
| Post-memory residual | 0.2000 | +0.0001 | +0.0027 | +0.0032 | 0 / 0 | 0.0000 | 0.0726 |

Positive margins favor the intended payload, measured in nats for the first-token log-odds contrast. In the value-only path, the gate stayed exactly unchanged at onset, while the median delivered residual reached 0.2083 RMS. No fitted upstream condition reversed both cues in any pair. Holding the gate fixed therefore did not rescue this setup. The fitting-tag lift of the upstream payloads was itself very small, so the failure is **not** evidence that a separately validated fact encoding would be unreadable. Perturbing a residual is not the same as conveying a value.

The downstream sensitivity comparison yielded 0/8 strict first-token pairs and 0/8 strict span pairs. The unedited median absolute margin was 0.4395 nats for the first token and 1.0244 for the two-token span. The smallest upstream RMS cap is close to the measured median k=64 per-row displacement (0.0001907 RMS); the larger caps are stress tests, not estimates of natural training updates.

**Decision:** no promotion. Before running another long study, establish a calibrated positive control that achieves a cue-dependent margin on fitting tags through the actual input projection and then transfers under reciprocal swaps. Compare the existing reader with a deliberately supervised small reader if calibration cannot fit the intended values. Measure the finite effect at the downstream port too; even a nonzero perturbation there may fail to steer the competing logits. The Phase 3C recall threshold is unchanged.

| Reader receipt | SHA-256 |
| --- | --- |
| Value-only / coupled | `ebb40df60aff295c7cd91e3a629271e0b916a9e82596a1470514bb746036e4ff` |
| Post-memory bypass | `7a305b2c00556edcfcad0af63601b575de039fdafd6101b1c0702877432f95ba` |

### Next diagnostic: calibrate backwards from the logits

A mechanical read test and an organic learning test answer different questions. Start with two distinct single-token answers and the same checkpoint prompts. At the actual final linear output head, a shift parallel to the difference between the two output weight vectors gives a calculable change in the A-minus-B logit margin. Verify that signed control in FP32, then verify the production precision result. This qualifies the scorer and intervention, not the memory mechanism. A single 64-wide Engram row is not in the 1,024-wide head representation space; do not copy the head vector into a row or open the gate silently.

Continue upstream only after the downstream tap qualifies: post-normalization head input, post-memory residual, then the real value projection with the key/gate fixed. Calibrate the contrast at each tap rather than reusing the same vector, measure the finite change in the tensor and logits, and compare zero, equal-norm sham, and reciprocal swaps. Fit each answer's payload independently before swapping; the previous sign-opposed fit was a more restrictive control. Start with a small panel, compare fitting and held-out tags, and distinguish FP32 sensitivity from what survives BF16. This is a proposed inference-only test. [ROME](https://arxiv.org/abs/2202.05262) and [EngramEdit](https://arxiv.org/html/2610.10533v1#S3) establish different examples of finding a target representation before solving for a weight edit, not a guarantee on this checkpoint.

For PKM, make a separate control: force the selected product-key slot while leaving its existing fast-weight path and residual integration in place, then compare learned routing on the identical cues. If the forced route works but learned routing does not, measure per-cue top-k overlap and routing weights across checkpoints before blaming value learning. If forced routing fails, investigate the value/read path first. Template or offset variation is useful only once the actual address footprint is audited; it does not by itself force dependence on PKM. See [Product-Key Memory](https://arxiv.org/abs/1907.05242) and [UltraMemV2, value learning-rate ablation](https://arxiv.org/html/2508.18756#S4.SS2.SSS9). The latter compares multiple value schedules at its own scale; neither establishes a minimum active model size or a universal multiplier for DarkMatter.

Do not read a near-zero knockout as a confirmed optimizer bug. The historical device Engram tables had sparse row-wise Adagrad, 5x LR and zero table decay; the actual frozen-row bug was already fixed in [Phase 3B](phase3b-device-engram-audit.md). Canonicalization and sparse optimizer changes are separate hypotheses. A canary-only read/write pass can justify testing ordinary training; failure to see a knockout without that positive control does not tell us that more tokens are the answer.


## Phase 3E: head-first calibration and forced PKM routing

Same frozen repaired A2 checkpoint family and same 8 reciprocal development pairs (16 cues). The correct and foil first tokens are distinct. Fitting used observed tags and evaluation used disjoint tags; no checkpoint weights were changed and no pretraining ran. Each strict pair requires both cues to prefer their respective value with the intended payload and their alternate with the corresponding swapped payload.

The **output-head positive control** set the two signed logit targets analytically and met them in FP32. With the actual BF16 output head, all 8 pairs reversed; the least positive margin was +0.9688 and the closest negative margin was -0.9844 nats. This qualifies the downstream scorer, not the memory. Independently fitting each value direction at the earlier fixed-norm ports produced 0/8 strict swaps at the pre-final-norm input (cap 0.20), post-Engram output (0.20), and value-only Engram input (0.08). Zero patches preserved baseline margins exactly.

The same absolute patch size was not comparable across taps. At the final RMSNorm input the unpatched median activation RMS was 3,340.48. A requested 0.20 RMS BF16 perturbation changed only 219/16,384 elements and delivered median RMS 0.04259; after normalization the median difference was 0.00001349 RMS and all tested first-token margins were unchanged. The probed normalization output matched the head input exactly. The relative-amplitude check below is an explicitly calibrated downstream stress test, not a natural row update.

| Patch RMS as fraction of pre-norm activation | Requested median patch RMS | Mean signed margin separation | Strict pairs (of 8) |
| ---: | ---: | ---: | ---: |
| 0.1% | 3.340 | +0.0303 | 0/8 |
| 1.0% | 33.405 | +0.6196 | 2/8 |
| 3.0% | 100.214 | +1.8457 | 4/8 |

### PKM: can a supplied value affect the answer?

At the last of six UltraMem calls, nominate distinct slots from the actual top-k on fitting cues. On disjoint evaluation tags, compare natural routing with forced insertion of the fit-selected slot in its original head/rank, preserving the native mixture weights and keeping distinct slots within that head. Both conditions use the real lookup and normalized fast-weight contraction. Add the temporary fitted row delta multiplied by the actual selected-slot mass; all other token positions and calls are unchanged. An equal-norm random sham, zero identity and reciprocal payload swap control for indiscriminate perturbations. No abstain-gate adjustment, table rewrite or extra data was used.

| Update | Natural selected-slot hit (of 16) | 0.08 RMS-cap fit gain | Native / forced correct-minus-swapped, nats | Native / forced correct-minus-sham, nats | Native / forced strict reversals (of 8) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15/16 | +0.0012 | +0.0000 / +0.0000 | +0.0000 / +0.0000 | 0/8 / 0/8 |
| 100 | 16/16 | +0.1024 | +0.1929 / +0.1929 | +0.0918 / +0.0918 | 0/8 / 0/8 |
| 200 | 16/16 | +0.2376 | +0.4365 / +0.4365 | +0.2246 / +0.2246 | 0/8 / 0/8 |
| 300 | 14/16 | +0.3524 | +0.4595 / +0.5051 | +0.2537 / +0.2747 | 2/8 / 2/8 |

A fresh fit at each checkpoint estimates **how steerable that checkpoint is by a fitted payload**, not whether a fixed payload was retained or whether the model learned these facts on its own. At update 300 the 0.02 RMS cap gave 0/8 under both routing modes; 0.08 gave 2/8 under both. Forcing the slot alone changed mean margin by only +0.00049 nats. Natural routing was already hitting the nominated slot on 14/16 cues, and forcing the last two hits did not improve strict reversal. This cohort does not point to routing as the first thing to fix.

The 65,536-by-512 pool's median row change from initialization was 0.000052 / 0.000111 / 0.000236 RMS at updates 100 / 200 / 300; at step 300 the 99th percentile was 0.00710 RMS and median row weight RMS was 0.0200. The 0.08 synthetic cap is much larger than even the pool-wide 99th percentile natural change; these are not matched local slot measurements. The route that starts to steer output is worth a bounded native-write experiment, but this does not qualify a 300M run. Use the same held-out reciprocal check and natural-sized deltas before treating this as a token-budget benefit in actual training.
