# NASA coverage × width: bounded follow-up

The [27.40M comparison](NASA-COVERAGE-RESULTS.md) found a repeatable effect of a sibling-contrast mix below the [grounding gate](NASA-COVERAGE-PILOT.md). Repeat its exact packed data, seeds, optimizer schedule, and checkpoint cadence with one wider configuration: width 768, FFN 2,064, 12 heads, 8 layers, **60,076,800 parameters**. Native prepared caches reused with `--require-prepared`. Both shapes processed 8,192,000 input positions per run. Targets match exactly within each pair and across widths for the same seed and step. The wider runs took 159–160 seconds including startup versus 102–104 at 27.40M, excluding evaluation, about 1.55× elapsed time on the tested B70 assignments; this is not an equal-compute comparison. Final split unopened.

| Seed | Width | All four supported (/329), control → sibling | All six incl. absent (/221) | Wrong absent answers (/442) | Old-panel paired retention (/643) |
|---|---:|---:|---:|---:|---:|
| 67 | 512 | 21 → 58 | 0 → 22 | 312 → 79 | 106 → 128 |
| 67 | 768 | 83 → 159 | 7 → 43 | 204 → 158 | 226 → 193 |
| 71 | 512 | 39 → 125 | 4 → 49 | 234 → 130 | 167 → 185 |
| 71 | 768 | 68 → 105 | 1 → 11 | 286 → 148 | 234 → 226 |

**The same-size effect replicated at 60M; the size effect did not.** Sibling-contrast data improved the endpoint on all-four and all-six groups against its same-width control in both wider seeds. More width improved the best endpoint on supported groups (159 vs 125) without improving the best full-group endpoint (43 vs 49). In the sibling arm, the same increase in width raised the full-group count in seed 67 and lowered it in seed 71. Wrong absent responses rose with width in both sibling starts at the endpoint. The wider sibling runs also lost 33 and 8 old-panel complete pairs against their matched wider controls (both below the predeclared 10-point retention limit). No configuration reached the sustained gate: zero of two starts per arm at either width, not an estimate of a universal success rate. Do not choose a checkpoint retroactively on one favorable metric.

At width 768, paired host-bootstrap intervals for the coverage gain at step 800 (4,000 draws) were +15.4 to +30.6 pp and +5.7 to +16.7 pp on four-item groups, and +9.6 to +24.5 pp and +1.8 to +8.2 pp on six-item groups, for seeds 67 and 71 respectively. These intervals describe uncertainty over panel hosts conditional on the trained starts, not over independently trained models. The treatment bundles similar-looking distractors and cross-query contrast on an identical packet; it does not identify which factor helped.

## Wider endpoint and trajectories

Numbers are exact success counts except the absent column (wrong answers). Native answer receipts are named `answers-<sha256>.json`.

| Seed and arm | Step | Targets | Four /329 | Six /221 | Wrong absent /442 | Answer receipt SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 67-cross-host | 200 | 97282 | 1 | 0 | 439 | 47ea8cbd8f3723be4de70008c60fc850f08a1f3421030a4cc62a2eb4bed6a24d |
| 67-cross-host | 400 | 194430 | 63 | 2 | 222 | be114f481694f52e4e6dceac22669d6683bd56fe7fe12f0d5bf9e836913fb429 |
| 67-cross-host | 600 | 291567 | 101 | 0 | 303 | b1bdcb569181174c62c0981f7518c1e014f778663f5e120ecaa8776d9f399810 |
| 67-cross-host | 800 | 388771 | 83 | 7 | 204 | 659b3150271152b46fde8b85f30fdd88f1774b5d85abe5ce90d08d5cd1590412 |
| 67-sibling | 200 | 97282 | 0 | 0 | 441 | 9faa72dcd50b9d78a372a476c59007f2981a1241225ba8a44e55ee4ff21d7fe7 |
| 67-sibling | 400 | 194430 | 74 | 5 | 193 | 4c5cc1ddd72fb574fb309072a6d010d046bb4433ae336c2209c509fe66f0bada |
| 67-sibling | 600 | 291567 | 86 | 14 | 102 | 9ef411fcce2decb853cb7560717d6eaacc2b3df8dbc8b45ce5853e3edfdf1dbd |
| 67-sibling | 800 | 388771 | 159 | 43 | 158 | 58029d42a3f6ade09e425e7ddf42ff762e78c7d8440ff47b859bd0cbf0072cd9 |
| 71-cross-host | 200 | 97271 | 1 | 0 | 415 | afce67be451bbe2af047dd30cf6d7b4163ea495c2d10c5b3fcc15c12ed4e39c0 |
| 71-cross-host | 400 | 194364 | 94 | 0 | 383 | a9fbd3a4afc3ae31d9751867633569c9f5632490cc68b09ed91db9e8160b2474 |
| 71-cross-host | 600 | 291575 | 75 | 1 | 276 | f13d136652c4b88b478910034a035f922e8aba72b6cc03dee5b005125c4cc7d5 |
| 71-cross-host | 800 | 388827 | 68 | 1 | 286 | 762e8b902b36c3b6fb7d856652be56437410371eef0acf7c0031811ddf5d4f4a |
| 71-sibling | 200 | 97271 | 0 | 0 | 442 | 040efe0ef66024b2e5c6f7a7353568d58bb6a9a036056b8f84495ae758185bd1 |
| 71-sibling | 400 | 194364 | 66 | 4 | 209 | bbc25dd1b4305cdfaed1dbe871c526d6200006054002897b844acc5b8c4ff4ff |
| 71-sibling | 600 | 291575 | 38 | 5 | 94 | 4ae143512857255dac38d6a4c491b134463739af4caba6bae77c6cb53afdf7c8 |
| 71-sibling | 800 | 388827 | 105 | 11 | 148 | 40f0e45e7ee4c6cb5231b73854ac76eac43c53f1fcf22e7fce99b83f1b94bdd9 |

Weight bytes at initialization matched within seed: 67 `a828c5f097d4b951a09031640a3227af42a59ef691c4760a7ef8c3b321b3eb36`; 71 `0f1a734cd31c626a71e431b0c8612defcc8325d3ca4b71370fa49347b33b2939`. Retention receipts, in control/sibling order: 67 `1b28bc6a5bfc74e285af01efe2a6c5bde8402b306ddb29231cfec9755df83ac5`, `a2d95ccfff1fe60be07cd7b3cf18641c1cc601f9deb8b37fd307823baf2f8d89`; 71 `e00d27317ec20b9b2734980de611adf4a6271717d20cc1dc0b3a4e642be44d38`, `7145be14680d01d5dcdff4b231cda2930808dcf5c95a90115587cadfd0b49ca9`.

## Decision

Close this capacity comparison at the tested two widths; no third size on this evidence. Preserve the coverage gain and strict failure as distinct findings. Do not seed closed- or open-loop recursive weight updates with these checkpoints. The present failure is selecting the right source row while also refusing unsupported requests, not an observed failure of recursion. If revisiting the qualification mechanism, first run a frozen explicit-row-pointer versus sham and absent-pointer control, or use source-verified retrieval as an explicitly separate system arm. Neither would license crediting weights for a rule that the input pipeline supplied. No new GPU work from this result.
