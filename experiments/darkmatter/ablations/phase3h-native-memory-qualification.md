# DarkMatter A2: native cue memory qualification plan (Phase 3H)

Status: **small matched trial underway**, not a capability result. The [Phase 3G checkpoints](phase3g-pkm-slot-routing.md) found a repeatable improvement from a separate cue-addressed reader. They did not establish that native PKM learned these facts, and full-answer transfer to new wording remained weak. Do not promote the 100M-target run based on the checkpoint probes.

## Small matched trial

Use the Phase 3F A2 compilation profile and the same verified parent. Start with at most 80 updates (10,485,760 supervised targets) per arm, same seed and fresh optimizer. Keep token stream, data order, validation, packing, native PKM and Engram, hardware, and optimizer schedule matched. Record changed parameters and extra read bandwidth. The first pair should share one starting model; any follow-up with a different RNG seed from that same parent is only a continuation-seed replication, not independent pretraining.

1. **Native A2:** leave its sparse reads and optimizer unchanged.
2. **Cue-addressed arm:** leave native PKM intact and add an opt-in causal selective read with two answer-position values. Fit address supervision only on typed training cue spans. Addresses and abstention must be selected from the causal input at inference; neither a fixture ID nor a gold boundary may be injected. Initialize no knowledge in the new bank: copy the same native A2 weights and start from zero additional value contribution. Surface selected cue, confidence, read strength, and whether the bank changed the answer. Keep the first training comparison narrow; do not add a new trunk, special optimizer, or altered data mix in the same pair.

Before starting the pair, on CPU validate a zero-bank identity, disjoint items/templates, no target-in-input leakage, separate calibration, bank reset and wrong-value controls. On B70, verify one forward/backward, compiled identity within the declared precision, initialization and checkpoint resume identity. Do not publish unimplemented configuration fields as working commands. Use Model Lab for runnable components and Workshop for declarations and results.

## Evaluation and scale decision

- **Primary:** greedy full answer on seen facts presented in held query families, plus strict reciprocal pairs with both cues and both answers correct. Report first-token margin only as a diagnostic. Contrast learned values, exact initialized-bank reset and deranged values without changing the router or trunk.
- **Selectivity:** a calibrated unknown/ambiguous cue stream with plausible distractor and evidence-swap cases. Publish recall at fixed wrong-accept rate, not just the rate of abstaining. Report active widths/reads, useful answers per GPU-hour, and ordinary validation and unseen algorithmic probes. Check exact-match metrics after removing oracle boundaries.
- **Baselines:** unchanged A2 and a plain exact-key dictionary or typed canonicalizer that can decline unmatched cues. Report recall separately when syntax is possible to normalize mechanically. To justify a learned route over the dictionary, include phrases, variable placement and competing cues where literal matching cannot decide which record is requested.
- **Decision:** require improvement in complete-answer recall across more than one held phrase family, a matched direction across a second training continuation, attribution to the learned bank, and comparable wrong-accept and broad-validation behavior before recommending 100M targets. Run the untouched external panel only after the development decision is frozen. If exact answers remain sparse or only formulaic cues improve, report that limitation rather than extending the same recipe.

## Prototype verification

A standalone implementation of the causal cue lookup and answer-phase value read passed CPU zero-init, bounded-read, prefix-causality, finite-gradient, state round-trip and inference-label rejection checks. A synthetic fixture with typed cue and phase labels learned to select at new cue positions and reject its constructed negative cases. A B70 smoke test matched eager and compiled forward routing and residuals and verified finite BF16 zero-bank backward. These standalone checks are distinct from A2 training.

## Native preflight and restart audit

The isolated research branch explicitly declares the new reader in the model
tensor inventory and the SHA-256 of the training-only label file in the
scientific configuration. Both arms use the same prepared A2 input bytes and
epoch order. Among 2,560 blocks the packed labels contain 8,192 address cues,
16,384 prediction positions and 10,240 sampled background negatives. Labels
are not passed to validation or generation.

The four-B70 two-update smoke saved and verified full state. The promoted
model preserved every inherited tensor bit for bit; the added reader has
396,291 parameters and started with a zero value bank. All four new tensors
changed, including 222 of the 256 address-by-answer-position rows. Movement
is not evidence that it recalled a fact.

The step-2 restore exactly reproduced weights, initial validation loss and
all 267 checked optimizer/RNG state tensors. After one additional update the
resumed and uninterrupted weights differed (96 tensors, maximum absolute
difference 0.02148), and two uninterrupted runs also differed (96 tensors,
maximum 0.01953). The run uses the existing nondeterministic BF16 recipe.
The comparison therefore starts both arms uninterrupted, from the same
parent and at the same token budget; it does not claim bitwise-equivalent
optimization across launches.

The first unassisted scoring pass is development only. Five phrasing forms
include previously examined Phase 3G families. It counts unsupported accepts
per unknown cue family rather than multiplying the denominator by the five
renderings, and compares an unordered literal matcher with a stronger,
typed final-query parser. That parser is explicitly given the artificial
query grammar, not case answers. A sealed confirmation remains separate.
