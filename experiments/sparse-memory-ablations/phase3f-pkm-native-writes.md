# DarkMatter A2: ordinary PKM writes versus frozen values (Phase 3F)

## What ran

The [Phase 3C repaired endpoint](phase3c-device-engram-dose.md) supplied identical starting weights to two A2 branches. This tests whether **new** product-key memory (PKM) value writes improve cue-specific recall when the rest of the model can train normally. The [Phase 3D/E reader checks](https://github.com/supernovae/kybern-workshop/pull/183) showed that fitted values can influence answers under an intervention; no fitted values entered this training stream.

- Both branches used four Intel Arc Pro B70s (XPU), ZeRO-2, BF16 stochastic-rounding master weights, compiled Transformer blocks, seed 42, and 32 x 4,096 targets per update. Each completed 80 updates / 10,485,760 targets. Both used a promoted checkpoint with fresh matched optimizer state and eight WSD warmup updates. This was a matched fork, not a full optimizer resume.
- The active arm used ordinary PKM updates. The frozen arm passed zero to the PKM pool's sparse optimizer learning rate at the sharded update call, leaving the declared architecture, read/routing path, update order, trunk and Engram training unchanged. The base was the Phase 3C Lab source (648d88e1 with both relevant changes from [Model Lab #849](https://github.com/supernovae/model-lab/pull/849)).
- Both saw the same 2,560 packed blocks in the same order. The audit found 128 facts per dose at exactly 0, 1, 4, 16 and 64 new exposures (10,880 exposures total), no surprise cues or within-panel onset collisions, and 1,291 trailing packed positions outside the budget. These are new exposures on top of the shared prior checkpoint. No claim of collision freedom against the full stream is made.
- The development probes use unseen tags, 128 examples per dose and 64 disjoint reciprocal pairs. Each reciprocal pair counts only if both cues prefer their own answer over the other's. The final holdout was not opened. Scores are context-conditioned, and exact span top-1 uses teacher forcing rather than generation.

## Did the new writes help?

At update 80, **55,600 / 65,536 PKM rows changed with writes enabled versus zero with writes frozen**. The first Engram table changed in both arms. Active median and 99th-percentile PKM displacement RMS were 0.0001173 and 0.005487. Restoring the shared parent's PKM values kept the endpoint's router, trunk, and Engram fixed. The frozen checkpoint's reset reproduced reciprocal scores exactly. For this scorer the consolidated checkpoint has one shared value table and no sentinel; the runtime view has two aliases and one leading zero sentinel, which was left untouched.

Strict pair counts out of 64 (first-token / complete-answer):

| New exposures | Shared parent | Active writes | Frozen values | Active with parent pool restored |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2 / 2 | 2 / 2 | 0 / 1 | 2 / 1 |
| 1 | 2 / 3 | 0 / 1 | 1 / 0 | 0 / 1 |
| 4 | 3 / 5 | 3 / 1 | 1 / 1 | 3 / 1 |
| 16 | 2 / 2 | 1 / 2 | 3 / 2 | 1 / 3 |
| 64 | 4 / 4 | 2 / 2 | 0 / 0 | 3 / 3 |

At k=64, active-minus-frozen correct-minus-foil margin was **+0.0010 nats** for the first token (95% paired interval [-0.0276, +0.0278]) and **+0.0079** for the whole answer ([-0.0487, +0.0642]). The active-minus-parent-pool-reset differences were -0.0010 and -0.0004 nats, respectively, with both intervals crossing zero. The primary signal did not clear the predeclared criteria: strict counts were slightly higher with writes than with frozen values, but the paired margin was inconclusive and resetting the learned rows did not erase the count gain. These intervals resample the same 64 disjoint pairs; they do not measure seed-to-seed variance.

| New exposures | Active first / exact top-1 (of 128) | Frozen first / exact top-1 (of 128) | Active / frozen answer-span NLL |
| ---: | ---: | ---: | ---: |
| 0 | 4 / 0 | 4 / 0 | 5.7420 / 5.6795 |
| 1 | 0 / 0 | 0 / 0 | 5.6194 / 5.5972 |
| 4 | 0 / 0 | 0 / 0 | 5.6179 / 5.5847 |
| 16 | 1 / 0 | 1 / 0 | 5.3984 / 5.3409 |
| 64 | 4 / 0 | 5 / 0 | 4.9720 / 4.9271 |

The two branches improved broader validation relative to their start (5.79030 active, 5.79699 frozen, 5.85029 at the shared parent). The direction differed on 128 unseen algorithmic controls: **10.8162 active versus 10.4783 frozen**, active-minus-frozen +0.3379 nats [0.2046, 0.4758] on those examples. Turning PKM off hurt algorithmic loss within both endpoints (+0.3866 active, +0.1332 frozen), so reliance on PKM was not a measure of whether its new value writes improved the endpoint. No exact top-1 answers were observed for this algorithmic panel in either arm.

**Decision:** Keep the gradient repair; do not scale this write recipe on the broad-loss result. At this checkpoint and budget the write path clearly moved values, but the recall gain was not attributable to those new values and one algorithmic slice regressed. A cheap follow-up, if warranted, is to audit whether repeat exposures route to and move the same rows that unseen-tag queries later read. That would separate address reuse from read strength before changing dose or budget. This experiment does not establish that ordinary PKM writes fail at other scales, schedules, or data mixes.

## Receipt fingerprints

| Artifact | SHA-256 |
| --- | --- |
| Parent checkpoint | `9050e0bcbffdaba3faa19e89191e12de1e92780afd62728cea5f023230103a7e` |
| Active endpoint (`phase3f-pkm-native-active`, completed and verified) | `733e037f8aa45436bd3aacfad60853377334278056fc1f93d2f31af28d4617a5` |
| Frozen endpoint (`phase3f-pkm-native-frozen`, completed and verified) | `a9fbca35b1e10c0cefa79e8494283857e6189d13b49dd5a4cd0573970d2f41ce` |
| Active source package | `b84ec3ef6026a69c0ab461497bca695fb31661b7705e3c7dcc3ac2076649a413` |
| Frozen source package | `e25ebc4ff3df6af734d225715dfc312a9d3464586565ec04f6b85d7b3bc0aecd` |
| Packed training data | `646dbdd9ffd5a645d9e2d2917a212fff241e26a41750b45f3570424873831d8f` |
| Trainer-visible order | `e7703ee118bf086c95307802f81f374d22d023d525ecf54fb578f9535bee7b7a` |
| Packed validation | `06d68dbc43e039aaf21be2ee81420a2095b9c3ed4328dacdf387ab7a04ef7ca0` |
| Tokenizer | `46e699fa068b95799dfb372328549870d14a60c9be8b90c7432cf7383a62e487` |
