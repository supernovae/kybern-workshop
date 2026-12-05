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
