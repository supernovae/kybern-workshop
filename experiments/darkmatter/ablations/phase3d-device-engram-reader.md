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
