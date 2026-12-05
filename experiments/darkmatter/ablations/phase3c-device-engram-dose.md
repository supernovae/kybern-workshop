# DarkMatter A2: verified Engram repeat counts (Phase 3C)

**Decision:** Keep the device Engram gradient fix. Verified repetition moved the table but did not establish factual recall. Do not promote this recipe to the larger A2 or SubspaceBus run.

## Question and setup

[Phase 3B](phase3b-device-engram-audit.md) found frozen device Engram rows before [Model Lab #849](https://github.com/supernovae/model-lab/pull/849). Only seven of its nominal 64-repeat probe facts appeared in the short training window, and only once each. Phase 3C checks whether exact repeat exposure at the same short budget yields usable memory.

The runs `phase3c-engram-dose-native` and `phase3c-engram-dose-full` used current historical A2 baseline source `648d88e1` and the same source with the two relevant #849 changes, respectively. They shared initialization (all three step-zero weight shard hashes match), seed 42, four Intel Arc Pro B70s, ZeRO-2, BF16 stochastic-rounding master weights, compiled Transformer blocks, and 32 x 4,096 targets per update. Each completed 300 updates / 39,321,600 supervised targets. A clean ordinary-corpus prefix plus synthetic factual prompts was packed once for both arms. This is not the Phase 3B train stream; do not attribute cross-phase differences to dose.

An independent scan of the 9,600 trainer-visible full blocks checked each cue and both labeled answer tokens. The five cohorts contain 128 distinct facts each, at exactly 0, 1, 4, 16 or 64 exposures (10,880 total). No fact occurs twice within a packed block; no out-of-plan planted cue was found. The first-answer addresses are distinct within the selected panel in each of 12 streams; collision freedom against the rest of the corpus is not established. No document was truncated; 90 trailing targets fell outside the trained full blocks.

The scorer used unseen context tags with the same addressing prefix, 128 separate unseen algorithmic traces, and common reference context within each task. One of 16 factual prefix references overlapped a studied fact; the initial scorer rejected it. A non-overlapping reference from the same development bank restored the shared prefix without changing either checkpoint or scored item. The final holdout was untouched. Inline GRMC's 500-update cadence falls outside this run; reported interventions are post-checkpoint.

## Did the table learn to recall?

The fixed arm changed all 1,536 sampled onset stream/row addresses at each dose; the native arm changed none. Median fixed-arm displacement RMS and median FP32 accumulator growth at step 300:

| Exact exposures | Row displacement RMS | Accumulator increase |
| ---: | ---: | ---: |
| 0 | 0.00016376 | 4.343e-11 |
| 1 | 0.00016470 | 4.331e-11 |
| 4 | 0.00016589 | 4.536e-11 |
| 16 | 0.00017095 | 4.775e-11 |
| 64 | 0.00019072 | 5.502e-11 |

Median movement at 64 exposures was 16.5% above k=0. The k=0 addresses moved too: zero planted exposures is not zero background access or update. The readout below checks whether that table change helped recover the corresponding answer.

All groups use 128 items per arm. Positive deltas mean the intervention worsened the original checkpoint's answer-span NLL. Brackets are 95% item-paired bootstrap intervals, not training-seed uncertainty. The row shift rotates the full table within each stream by the same fixed offset as Phase 3B. The identity operation reproduced token loss exactly and real shifts changed all sampled onset vectors. A shift changes both initialization features and any learned updates; the native arm shows why this metric alone does not prove new facts were stored.

| Arm | Probe | First NLL | Span NLL | Engram off | Row shift | PKM off | Both off | First / exact correct |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| native | k0 | 7.0385 | 7.4705 | +0.0021 [-0.0016, +0.0058] | +0.0014 [-0.0021, +0.0049] | -0.0044 [-0.0173, +0.0087] | -0.0015 [-0.0155, +0.0123] | 0/128; 0/128 |
| native | k1 | 6.9496 | 7.2436 | +0.0038 [+0.0006, +0.0070] | +0.0041 [+0.0008, +0.0074] | -0.0018 [-0.0153, +0.0116] | +0.0030 [-0.0113, +0.0174] | 0/128; 0/128 |
| native | k4 | 6.9244 | 7.2768 | +0.0078 [+0.0036, +0.0126] | +0.0092 [+0.0050, +0.0138] | -0.0079 [-0.0215, +0.0053] | -0.0033 [-0.0179, +0.0115] | 0/128; 0/128 |
| native | k16 | 6.6947 | 7.0525 | +0.0085 [+0.0047, +0.0122] | +0.0085 [+0.0053, +0.0118] | -0.0027 [-0.0148, +0.0094] | +0.0028 [-0.0097, +0.0152] | 0/128; 0/128 |
| native | k64 | 6.5055 | 6.8158 | +0.0035 [+0.0000, +0.0072] | +0.0061 [+0.0023, +0.0102] | -0.0188 [-0.0330, -0.0048] | -0.0180 [-0.0321, -0.0041] | 0/128; 0/128 |
| native | algo_unseen | 10.4948 | 10.4948 | +0.0062 [+0.0032, +0.0092] | +0.0066 [+0.0032, +0.0105] | +0.2274 [+0.2089, +0.2454] | +0.2342 [+0.2154, +0.2525] | 0/128; 0/128 |
| full | k0 | 8.3216 | 7.5995 | -0.0025 [-0.0052, +0.0001] | -0.0068 [-0.0105, -0.0030] | -0.1198 [-0.1355, -0.1041] | -0.1222 [-0.1378, -0.1065] | 0/128; 0/128 |
| full | k1 | 8.2687 | 7.5595 | -0.0016 [-0.0043, +0.0012] | -0.0066 [-0.0102, -0.0031] | -0.1291 [-0.1436, -0.1147] | -0.1311 [-0.1455, -0.1166] | 0/128; 0/128 |
| full | k4 | 8.2989 | 7.3815 | -0.0036 [-0.0066, -0.0006] | -0.0064 [-0.0099, -0.0028] | -0.1296 [-0.1459, -0.1133] | -0.1326 [-0.1488, -0.1163] | 0/128; 0/128 |
| full | k16 | 8.1509 | 7.3390 | -0.0006 [-0.0038, +0.0026] | -0.0065 [-0.0100, -0.0031] | -0.1345 [-0.1489, -0.1202] | -0.1371 [-0.1518, -0.1224] | 0/128; 0/128 |
| full | k64 | 8.0205 | 7.2103 | +0.0001 [-0.0031, +0.0034] | -0.0027 [-0.0067, +0.0014] | -0.1383 [-0.1535, -0.1228] | -0.1387 [-0.1536, -0.1229] | 0/128; 0/128 |
| full | algo_unseen | 10.5496 | 10.5496 | -0.0004 [-0.0035, +0.0027] | -0.0013 [-0.0051, +0.0024] | +0.2252 [+0.2043, +0.2461] | +0.2230 [+0.2014, +0.2445] | 0/128; 0/128 |

Exact span means every answer token was first-ranked given its true preceding tokens. It does not measure stopping. First-token loss fell descriptively from 8.3216 (k=0) to 8.0205 (k=64) with the fix and from 7.0385 to 6.5055 with the table frozen. Different facts populate the dose groups; the matched comparison is fixed vs native within each group. Neither arm produced a single top-1 first token or exact answer in the factual panel. In fixed k=64 the first-token Engram-off effect was -0.0031 [-0.0073, +0.0012] and the row shift effect was -0.0074 [-0.0128, -0.0018]. The k=64 span effects missed the original **+0.15 / +0.15 nats** promotion bar by a wide margin.

PKM off lowered fixed k=64 span loss by 0.1383 nats but raised loss on unseen algorithmic traces by 0.2252 nats. This is a checkpoint-level tradeoff under interventions, not proof that PKM absorbed the fact updates or that removing it during training would help. Broader validation ended slightly better for the fixed arm (5.850290 vs 5.881454); that is a different measure from use of local factual memory.

There was no positive recall signal to justify extra learned-delta intervention passes. Before spending on another training run, a bounded diagnostic would rank the correct value against frequency-matched wrong values on the existing checkpoints, with the frozen arm as a control. That separates a weak cue-specific signal from a full-vocabulary top-1 failure. It would not replace the existing promotion gate.

## Receipt fingerprints

| Artifact | SHA-256 |
| --- | --- |
| Packed training | `3d33c12928aaff067103ec5623c60aec607f0fe8b6ac042399913d5e9b19a85c` |
| Trainer-visible block order | `211f5c4dfff5e00267e94bd7195d758150893bdcd7b62d79faf37fc33f82bd74` |
| Packed validation | `06d68dbc43e039aaf21be2ee81420a2095b9c3ed4328dacdf387ab7a04ef7ca0` |
| Tokenizer | `46e699fa068b95799dfb372328549870d14a60c9be8b90c7432cf7383a62e487` |
| native step-300 manifest | `8b2c7275b5d3f9a3ca973be3778eb2a5cad9768fce035e0dd3a315658830ace6` |
| full step-300 manifest | `9050e0bcbffdaba3faa19e89191e12de1e92780afd62728cea5f023230103a7e` |


## Checkpoint follow-up: cue-specific ranking and retention

No retraining. At each dose, pair 128 facts into 64 disjoint same-dose pairs, greedy-matching the log counts of the two answer tokens in the verified packed training stream, with first-token IDs distinct. Each two-token value appears once as the correct continuation and once as the foil. A constant preference for the more common value cannot make both cues correct or produce a nonzero pair-averaged log-likelihood margin. Score both candidates autoregressively using their own first token when evaluating the tail. The shared prefix check yielded exactly the same first-token logits for both continuations, and identity row reindexing reproduced output margins exactly. No final holdout was used.

| Dose | Native first/whole-span strict pairs (of 64) | Fixed first/whole-span strict pairs (of 64) | Fixed whole-span cue margin | Fixed minus native whole-span margin |
| ---: | ---: | ---: | --- | --- |
| 0 | 1 / 2 | 2 / 2 | -0.0647 [-0.1638, +0.0280] | -0.0135 [-0.1645, +0.1322] |
| 1 | 2 / 2 | 2 / 3 | -0.0377 [-0.1449, +0.0721] | -0.1055 [-0.2544, +0.0421] |
| 4 | 3 / 6 | 3 / 5 | +0.0863 [-0.0108, +0.1851] | +0.1342 [-0.0316, +0.2935] |
| 16 | 4 / 1 | 2 / 2 | +0.0383 [-0.0658, +0.1449] | +0.0171 [-0.1365, +0.1669] |
| 64 | 2 / 4 | 4 / 4 | +0.0605 [-0.0400, +0.1689] | +0.0944 [-0.0694, +0.2671] |

The margin is the mean correct-minus-foil sum of log probabilities across both cues, in nats. Intervals resample 64 disjoint pair units (5,000 bootstraps) and do not represent training-seed uncertainty. At dose 64, fixed full-minus-Engram-off was +0.0019 [-0.0035, +0.0073]; fixed full-minus-row-shift was +0.0048 [-0.0030, +0.0126]; fixed full-minus-PKM-off was +0.0026 [-0.0093, +0.0151]. These are support for the intended value relative to its paired foil, not the ground-truth-only NLL deltas above. Turning PKM off made the true value less surprising in the original test but did not reliably improve the cue-specific margin.

To separate a terminal-only miss from a simple tag mismatch, reuse the same pair assignment and compare novel tags with each k=64 fact's first trainer-visible tag. All 128 of those exact short local sequences had appeared by update 26; this is a seen-tag control, not replay of the original full packed context. At updates 100/200/300 the same cohort had median 21/41.5/64 exposures, with a median 2/3/4 updates since last exposure. This is a regularly refreshed stream, not a clean retention-after-withdrawal study. Initialization is shown once because its weight shards matched.

| Arm | Step | k=0 margin | k=64 unseen tag margin (strict pairs) | k=64 seen tag margin (strict pairs) |
| --- | ---: | --- | --- | --- |
| full | 0 | +0.0075 [-0.0217, +0.0372] | -0.0156 [-0.0511, +0.0181] (3/64) | -0.0187 [-0.0527, +0.0150] (2/64) |
| native | 100 | +0.0037 [-0.0064, +0.0149] | -0.0057 [-0.0140, +0.0025] (0/64) | -0.0054 [-0.0137, +0.0032] (0/64) |
| full | 100 | +0.0019 [-0.0054, +0.0096] | -0.0086 [-0.0167, -0.0015] (0/64) | -0.0093 [-0.0196, -0.0003] (0/64) |
| native | 200 | +0.0192 [-0.0228, +0.0633] | -0.0016 [-0.0357, +0.0299] (0/64) | +0.0173 [-0.0192, +0.0526] (0/64) |
| full | 200 | -0.0311 [-0.0862, +0.0092] | -0.0145 [-0.0287, -0.0006] (0/64) | -0.0071 [-0.0241, +0.0102] (1/64) |
| native | 300 | -0.0512 [-0.1608, +0.0577] | -0.0339 [-0.1491, +0.0793] (4/64) | +0.0205 [-0.0812, +0.1187] (5/64) |
| full | 300 | -0.0647 [-0.1638, +0.0280] | +0.0605 [-0.0400, +0.1689] (4/64) | +0.0003 [-0.0967, +0.0933] (4/64) |

The sampled trajectory cannot rule out transient acquisition between saved checkpoints or a useful internal representation not read out by these prompts. It is not evidence for a token-count threshold or for deterministic key-value storage in ordinary learned Engram rows.

### What prior work changes about the next test

- [BEAR (Wiland et al., 2024)](https://aclanthology.org/2024.findings-naacl.155/) already ranks true against alternative statements. The reciprocal candidate control here is for short synthetic cue-value bindings and paired component ablations, not a new general factual probe.
- [Chang et al., 2024](https://arxiv.org/html/2406.11813v2) measured short-term acquisition and forgetting in continued pretraining of OLMo. They contrast identical repeats with paraphrases; the latter often retained gains longer. This argues for measuring right after a controlled exposure and after a matched gap, rather than assuming a terminal miss is failure to acquire. It does not establish a threshold for this from-scratch model. [Allen-Zhu and Li](https://arxiv.org/abs/2309.14316) likewise separate fact storage from ability to extract it using varied prompts.
- [Ye et al., 2026](https://proceedings.mlr.press/v306/ye26e.html) found that skewed fact frequencies can leave memorization well below capacity, and that targeted data pruning helped a 110M model. This supports testing a small, balanced fact bank before increasing the model or budget, not expecting the reported improvement to transfer unchanged to sparse memory.
- [DeepSeek's original Engram study](https://arxiv.org/html/2601.07372v1) compares architectures at 262B tokens and 3.8B activated parameters; its lookup vectors support local features and are jointly interpreted by the backbone. It does not establish that 64 occurrences create addressable facts in a 39M-token run. [Hertel's independent adaptation report](https://tatehertel.com/research/engram) finds better perplexity without measurable improvement on its downstream tasks, a related distinction under a different setup.
- [Frozen Memory Is Not Enough](https://arxiv.org/html/2608.17050#S4.SS4) compares answer-token support with random and disabled memory and finds selective gains that depend on the reader. [EngramEdit](https://arxiv.org/html/2610.10533v1) deliberately fits selected rows in a pretrained model; [Memory Grafting](https://arxiv.org/html/2605.20948) sources frozen rows from a donor model. Both give controls for testing the reader independently of joint training. Neither verifies teacher-free automatic writes during early training.

**Next decision:** Keep the 300M and Bus runs closed on this evidence. Qualify a small positive control before another dose ladder: use deterministic cue-value facts with a simple exact map as the reference; place known payloads into the addressed memory path and compare real payloads with swapped payloads, keeping the shared trunk fixed. If the reader cannot extract them, fix the read path first. If it can, compare same-count exposures with a fixed address suffix and varied context, and measure immediately after exposure and after a controlled washout. Do not broaden the hypothesis until the positive control works.
