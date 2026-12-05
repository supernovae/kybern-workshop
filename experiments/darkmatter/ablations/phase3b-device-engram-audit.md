# DarkMatter A2: device Engram gradient audit (Phase 3B)

**Status:** four-B70 mechanism verified; capability gate did not pass. Keep the fix, hold the larger runs.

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

A2 uses seed 42, 32 x 4,096 targets per update across four B70s (ZeRO-2, BF16 stochastic-rounding master mode and compiled Transformer blocks). The canaries use the original E3a training bytes, each to 300 updates / 39,321,600 targets; the treatment patches the device sparse backward bridge and the whole-parameter ZeRO-2 executor that otherwise prunes it. Compare full, Engram off, PKM off, both off, and an address-preserving within-stream donor control. Track fact exposure in the trainer-visible stream. Check row updates, recall, algorithmic controls and throughput separately. The promotion bar remains +0.15 nats at k=64 for both zero and swap, alongside recall and algorithmic controls. Longer clean A2 and the valve-free SubspaceBus comparison are gated on qualifying evidence.

No raw corpora, local file paths, weights, or untouched external details are published here.

### Four-rank bridge-only negative control

The step-200 verified checkpoint from the initial bridge-only treatment still has **0 of 1,836,180 Engram rows** changed and **0** FP32 accumulator increases. The isolation test on one B70 did not cover the whole-parameter ZeRO-2 route. That route executes `SecondaryReplica(sharded=False)` inside the sharded engine, so the historical microbatch executor still passes an explicit model-parameter list to backward. This prunes the added activation leaf. The merged Model Lab fix includes the gate for both non-sharded call sites. The final comparison on the E3a pin uses the bridge change **plus** the corresponding executor gate, with the unchanged original arm as control; the rest of the recipe stays matched. Do not interpret the bridge-only run as the full repair or use it for the promotion decision. The 500-update native GRMC probe cadence falls outside the 300-update runs, so checkpoint ablations provide the capability readout rather than inline GRMC results.

### Completed matched result

The unchanged native arm (`phase3b-e3a-bridge-native`) and full repair (`phase3b-e3a-bridge-full`) both completed all 300 updates. The E3a source matched `648d88e1`; the full arm differed only by the two relevant Model Lab #849 hunks. All three initialization weight-shard hashes match across the pair; the resolved config, tokenizer, packed train and validation hashes, and sampler match too. Each validation pass scored the same 65,536 targets.

| Arm | Step 0 | Step 100 | Step 200 | Step 300 | Median targets/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 11.974590 | 6.511532 | 5.842926 | 5.856931 | 49,062 |
| Bridge + executor fix | 11.974590 | 6.502398 | 5.856364 | 5.827116 | 47,040 |

Median of 20 training telemetry observations per arm, at steps 100-290. The fix was 4.1% slower in this pair and met the 47k target. No post-warmup recompile was logged; compiler trace instrumentation was not collected, so the actual count is unverified. The bridge-only negative ended at 5.804947 despite frozen tables. Do not attribute the full arm's 0.0298-nat broad-loss improvement to learned Engram facts. The pair has one training seed; bootstrap intervals below are across items, not training runs.

**Row and residual checks.** At step 100 and again at 300 the corrected gradients reached every Engram table: all 1,836,180 BF16 rows changed and the matching FP32 accumulator increased for every row; the native arm had zero such changes at step 300. In the audited subset of first-answer positions from the first 64 eligible packed blocks for k=64, the corrected arm changed all 9,924 sampled distinct stream/row addresses, while the native arm changed none. Across the corrected training window no untouched row remained for a within-run displacement comparison; the native control and the isolated three-address test supply complementary controls. Corrected post-gate residual RMS at k=64 onset was 0.1487 (native 0.1365), so the gated path was not silent. In the k=64 development panel, all 128 first-answer signatures were distinct and no distinct onset signatures within the panel collided in any of the 12 streams. The fixed donor shift changed all 1,536 onset retrievals in either arm; identity reindex reproduced original token losses exactly. These checks do not establish collision freedom against the rest of the corpus.

**Ablation.** Below, positive means the intervention worsened the original checkpoint's loss. Each row uses 128 distinct development facts or 128 unseen programs. The intervals are 95% item-paired bootstrap intervals on mean value-span NLL, in nats. The donor control rotates each table by `1 + ((17219 + 6151 * stream_index) % (rows - 1))` without changing prompt IDs, address logic, or PKM. Off modes separately disable Engram, PKM, or both.

| Arm | Probe | Original NLL | Engram off | Row shift | PKM off | Both off | Exact span |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native | k1 | 6.8604 | +0.0084 [+0.0041, +0.0128] | +0.0089 [+0.0047, +0.0132] | +0.0656 [+0.0509, +0.0814] | +0.0762 [+0.0598, +0.0932] | 0/128 |
| native | k4 | 6.9870 | +0.0014 [-0.0028, +0.0056] | +0.0020 [-0.0024, +0.0065] | +0.0743 [+0.0596, +0.0909] | +0.0782 [+0.0632, +0.0948] | 0/128 |
| native | k16 | 6.8232 | +0.0060 [+0.0022, +0.0098] | +0.0060 [+0.0017, +0.0104] | +0.0672 [+0.0527, +0.0824] | +0.0728 [+0.0583, +0.0880] | 0/128 |
| native | k64 | 6.7463 | +0.0002 [-0.0034, +0.0040] | +0.0019 [-0.0020, +0.0055] | +0.0722 [+0.0539, +0.0921] | +0.0782 [+0.0597, +0.0986] | 0/128 |
| native | algo_unseen | 9.6398 | -0.0018 [-0.0054, +0.0017] | -0.0005 [-0.0034, +0.0023] | +0.1061 [+0.0847, +0.1275] | +0.1049 [+0.0830, +0.1270] | 0/128 |
| full | k1 | 6.3709 | -0.0002 [-0.0032, +0.0027] | +0.0011 [-0.0022, +0.0043] | +0.0182 [+0.0121, +0.0244] | +0.0162 [+0.0091, +0.0230] | 0/128 |
| full | k4 | 6.2778 | -0.0020 [-0.0049, +0.0009] | -0.0001 [-0.0029, +0.0026] | +0.0087 [+0.0004, +0.0174] | +0.0046 [-0.0038, +0.0135] | 0/128 |
| full | k16 | 6.3317 | -0.0017 [-0.0046, +0.0012] | -0.0031 [-0.0064, +0.0002] | +0.0131 [+0.0050, +0.0214] | +0.0122 [+0.0044, +0.0199] | 0/128 |
| full | k64 | 6.1809 | +0.0018 [-0.0018, +0.0056] | -0.0018 [-0.0048, +0.0012] | +0.0121 [+0.0052, +0.0191] | +0.0113 [+0.0035, +0.0194] | 0/128 |
| full | algo_unseen | 9.0888 | +0.0030 [+0.0003, +0.0057] | +0.0025 [-0.0008, +0.0062] | -0.0166 [-0.0306, -0.0024] | -0.0142 [-0.0287, +0.0001] | 0/128 |

Exact span requires every answer token to be the greedy top choice given the exact preceding tokens. It does not measure stop behavior. No final holdout was opened. The k=64 first-token loss was 5.6201 native vs 5.7489 corrected, despite the corrected mean span dropping from 6.7463 to 6.1809. The gain is on the second answer token, once given the first; exact span stayed at 0/128 in both arms. Corrected k=64 first-token intervention effects were +0.0021 [-0.0012, +0.0054] (Engram off) and +0.0010 [-0.0020, +0.0041] (row shift).

**Exposure caveat.** Labels k=1/4/16/64 describe intended multiplicity in the complete historical stream. Auditing the exact cue and first-answer target in the first 9,600 trainer-visible blocks found only 15/21/9/7 exposed panel facts respectively (out of 128 each), with one recognized exposure per exposed fact. The remaining 113/107/119/121 had none under that exact check. The seven exposed k=64 facts had corrected span deltas of -0.0002 (off) and -0.0059 (shift), and 0/7 exact recall. This is a poor-dose test for the 64-repeat question. Neither the overall panel nor the exposed subset established usable factual memory; that does not rule out learning with verified repeat exposure.

### Scheduler and wider-run disposition

The late checkpoints for both archived runs retained Muon LR 0.02 and AdamW LR 0.0004. The archived sharded sparse step uses scheduled LR 0.02 times 5.0 for both Engram and the PKM pool, an effective coefficient of 0.10 before row normalization. That coefficient produced no Engram row updates in E3a. The PKM optimizer counter advanced from 2,000 to 2,290. The stored pool tracker showed top-1% concentration moving 61.52% to 61.02% in Run 0 and 58.52% to 58.19% in E3a. These are checkpoint tracker summaries, not live cross-rank GRMC flags. There is no late LR drop or matching PKM concentration spike here. The small late loss uptick is measured; attribution remains open because the code and packed training stream differ. Compare same-checkpoint forks with the exact same LR and evaluator and independently vary only the late data segment before assigning a cause.

The documented MaxMem recipe uses 5x/zero-decay sparse row Adagrad on a separate tiered NVMe path (FP8 row scales, 16 GiB hot cache); its lookup bridge is separately grad-enabled in source. This audit did not launch or establish end-to-end parity on 1B MaxMem.

**Decision:** keep Model Lab #849 as a correctness fix. Full k=64 +0.0018 off and -0.0018 row shift were nowhere near the +0.15/+0.15 bar, and exact recall did not move. Do not launch clean 300.15M Gate-1 or valve-free SubspaceBus under this result. An initialization-only Bus check held 106 shared state tensors and RNG identical and added 28 Bus-only tensors; there was no training, FLOP measurement, or GRMC claim for that arm. Next, verify repeat exposure in the exact ordered packed batches and run a small positive-control dose ladder that directly checks first-token recall, exact recall and the true row-shift effect. Keep the untouched final split and algorithmic controls. Establish usable factual memory before spending on a bigger architecture comparison. No A4, Micro, or MaxMem promotion.

### Artifact identities

| Artifact | SHA-256 |
| --- | --- |
| Run 0 archived source package | `e2ee6094aae5fa421a3aff5ee8dec1f71a52b8c2138fda2d09ebfced85d34995` |
| E3a and native canary source package | `8943226ce37ad51351583086668c5b96372cf17af985cdc892e9111366d26f89` |
| Full fix canary source package | `b84ec3ef6026a69c0ab461497bca695fb31661b7705e3c7dcc3ac2076649a413` |
| Original canary input | `1b219d2e11b68439c94b2df073a06ee4795d4c61e4c4dd8d8d9f70c06676121e` |
| Packed canary train | `6f8cde2d97097d2cb30aaaef1587a5bdac8835ff82a9b0702c741fa4ef638396` |
| Packed historical Run 0 train | `1391511f59e021655e2982d327f0887a78136be3c6c4dc7ce47082bd4fa8b279` |
| Shared packed validation | `06d68dbc43e039aaf21be2ee81420a2095b9c3ed4328dacdf387ab7a04ef7ca0` |
| Run 0 checkpoint manifest, step 2,290 | `d1c2698950c12cf31ceb1b328ce9fb081e1516a2c62cf60c42de10149a173d1c` |
| E3a checkpoint manifest, step 2,290 | `40a643fc5e666098ce72c385e1b29d828b3620e5bdcf8f2b531d025c49b773d4` |
| Native checkpoint manifest, step 300 | `5d53650f7b2934194c40c3a961e626ce92200dc71a05ddbdddb81156196f5648` |
| Full fix checkpoint manifest, step 300 | `553c8eb46bd4e03a3c69182d467297c7c0e7308478439f7ee87060787f610419` |
