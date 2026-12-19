# NASA coverage pilot: 27.40M parameters

The [protocol and gate](NASA-COVERAGE-PILOT.md) were committed before training. At matched initialization and token exposure, sibling-contrast training improved full groups in both seeds. **No arm qualified.** Larger effects on this particular panel do not establish a minimum model size or qualify self-training. The final split was not accessed.

| Seed | Complete supported groups at 800, control → sibling (/329) | Complete supported + absent groups (/221) | False answers on absent items (/442) | Prior development paired retention (/643) |
|---|---:|---:|---:|---:|
| 67 | 21 → 58 | 0 → 22 | 312 → 79 | 106 → 128 |
| 71 | 39 → 125 | 4 → 49 | 234 → 130 | 167 → 185 |

Endpoint paired host bootstrap, 4,000 draws, seed 12526: four-item gain intervals +6.8 to +16.3 pp (67) and +20.3 to +32.3 pp (71); six-item gain intervals +5.8 to +14.8 pp and +13.6 to +27.7 pp. Each draw samples host clusters with replacement and uses the same sampled hosts for both arms. These intervals describe variation across the panel, not between training starts. Zero of two starts in either arm met the sustained qualification gate. At step 600 seed 67 sibling got 88/329 four-item groups, then fell to 58/329; its absent false-answer count improved. Seed 71 sibling briefly had only 66 errors on absent items at step 200 but no complete groups. Neither early abstention nor a higher late single metric is qualification.

The intervention changes both lexical overlap and whether a packet with the same two real receipts can support contrasting queries. It supports the bundled sibling-contrast distribution, not an isolated effect of lexical similarity, stable packets, or any internal mechanism. All trained at 27,402,752 parameters and 8,192,000 input positions (800 × 2 × 32 × 160). Within each seed pair the initial weight bytes, within-budget checkpoint targets, native packed supervision positions and ordered supervised token IDs match. Training wall time including startup was 104 seconds for seed 67 control, 102 seconds for each other run, not including separate evaluation. The official CLI authorized against the training device while its frozen loader used XPU index 0. The remaining receipts used the same native loader/scorer with valid index-0 authorization and no change to model, panel, or decoder. A control replay matched the CLI receipt byte for byte.

## All scheduled qualification checkpoints

Numbers are exact success counts except the absent column (wrong answers). A qualification answer receipt filename is `answers-<sha256>.json`.

| Seed and arm | Step | Targets | Four /329 | Six /221 | Wrong absent /442 | Answer receipt SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 67-cross-host | 200 | 97282 | 9 | 0 | 361 | 92da2ed764a372206ab3b1a9bad055730ee8483fa119fdbaaeabfc7c92361e0b |
| 67-cross-host | 400 | 194430 | 0 | 0 | 319 | 82b65085360a8fde4610c30d8fc2667bdeb6752ec46570998ce9568bae70f468 |
| 67-cross-host | 600 | 291567 | 23 | 0 | 377 | d3121551c18132e8554fe107f2d788034594f8ed38a80b48cc63cd6b655e2520 |
| 67-cross-host | 800 | 388771 | 21 | 0 | 312 | 08273a6eb92539ab8d1e23a0a62c68d62bb77826fd209cb99ffe722f5de6b391 |
| 67-sibling | 200 | 97282 | 0 | 0 | 325 | 1c80ee2aed2381e84aae506477bac7ef47462eae47421bb3c828cc40b43f3bc4 |
| 67-sibling | 400 | 194430 | 0 | 0 | 95 | a1cc1f621da440e6899457937c9b24e7d852b7cee6278303b42c6bfc21ead225 |
| 67-sibling | 600 | 291567 | 88 | 22 | 140 | f521fdbfe61867b588b1295926dd19cb3bd02b3dfbb29ac11cec87df2b6367f2 |
| 67-sibling | 800 | 388771 | 58 | 22 | 79 | e2094812a6d58655eac628a7f45fd55fb4f16f96915aacac16197107e42eed1b |
| 71-cross-host | 200 | 97271 | 0 | 0 | 28 | 786dd0867cb6109ffa3100a3a9b4e36f11cde60bced12afd1678bebae9405363 |
| 71-cross-host | 400 | 194364 | 15 | 0 | 190 | 44561574b3ca25f65f03fa3246a31f81cc4a543b5fcf53173e3da59b3588c8b9 |
| 71-cross-host | 600 | 291575 | 22 | 2 | 238 | e2ab9b79dacbf8b1d989e5dcf5495595f0cfe1b87e2aae103d80a69edc00d94c |
| 71-cross-host | 800 | 388827 | 39 | 4 | 234 | a6fa2e4d65f2b4ba5b518a154f7475a68018b1357aa74a9b3498cb85448470ea |
| 71-sibling | 200 | 97271 | 0 | 0 | 66 | 5c81e07373c6efa860475fbbc07154090599afcaf05b07712ecd856579acdc1f |
| 71-sibling | 400 | 194364 | 69 | 12 | 155 | 6175d1eac8f888b303fcf3fb3ffe0b1876176a8d31c850ecc895cd0fd6ce951e |
| 71-sibling | 600 | 291575 | 78 | 26 | 110 | 158935e41f769de6608cb661f5e1d480d8f44c36c9f5643b9d545d23822cb81a |
| 71-sibling | 800 | 388827 | 125 | 49 | 130 | f221608e292fcbaaa927a33b043c849d52f310541f6afa4073c6e7113ab05f31 |

Initial weight SHA-256 by pair: seed 67 `a21bb8043add8e067deed393e2e74546aba71f515e6aab3319ff06c7008aabe2`; seed 71 `23346bb9644d926c48433c4c0cd798c5c55d4957bd5a99c2cf57f159b256a4a6`. Packed input length per training epoch: 426,161; supervised positions per epoch: 20,228. Packed train SHA-256 control `cffb4032002874331b73b8654e3f05e6c04b33d0f69cd267788eec77dbe864f5`; sibling `b15ed12988985d7ff60272324bcaae0b1feee63e460f8716ce2604b65732c5a6`; identical supervision `656f1352c8902881598602622d952483e8e89508089c20fd8a250c7711c4d216`.

## Next bounded size comparison

Repeat the same four cells, using width 768, FFN 2,064, 12 heads (64 dimensions per head), and the same 8 layers and 800-step budget. Do not change observations, score thresholds, optimizer, corpus, or token/position exposure. This tests this specific wider architecture at matched data exposure, not a pure parameter-count effect or an equal-compute comparison. Preserve timing and shape-dependent compute as separate costs. No subsequent size sweep without new justification. No teacher or recursive updates unless a grounded parent qualifies.
