# ROCm near-gap coverage: fewer false changes, no reliable overall gain

This follows the [standalone comparison-change control](../operator-standalone/README.md). Does replacing some easy unequal examples with closer pairs teach a decoder not to predict a change when `<` is replaced with `<=`?

## Matched design

Two arms, two paired scratch seeds (43 and 47), same approximately 10M decoder, tokenizer, schedule, and 768 updates (3,145,728 input positions and 49,152 assistant targets each). RX 7900 XTX with PyTorch 2.15.0+rocm10.0 and Lab `f268047b10de2b367104e5b65bea006d3365592d`. Both train only the standalone bit, not either individual comparison result.

Control reuses the exact original training bytes. The treatment replaces 2,304 rows (25% of the unequal examples) whose original absolute gaps are at least eight, with 576 each at signed gaps −6, −3, +3 and +6. Only the second operand changes, in both rendered comparisons. Answer labels, order, first operands, comparison direction, tokenizer widths, and unique-pair count are retained; second-operand counts are not matched. Existing distance-2 exposure did not leave enough unused same-width pairs for the intended replacement count. Native packing verified 2,304 changed physical rows and 7,438 changed input tokens, none supervised; target masks and validation arrays are identical. Starting weights match within each seed.

A 448-item development panel uses 64 withheld anchors, with equality and six unseen signed distances (±1, ±5, ±12). The anchor is unseen; the other operand need not be. The primary practical gate at step 768 requires at least 26/256 additional correct answers on gaps ±1 and ±5 and at most 3/64 lost exact equalities in each paired seed. Transfer also requires the new arm in each seed to beat the always-no-change baseline (384/448), reach 75% balanced accuracy and 65% accuracy at each distance. Balanced accuracy averages equality and pooled unequal recall. The 384-step readout is descriptive.

## Scores

| Seed | Arm | Step | Close /256 | Equal /64 | All unequal /384 | Raw /448 | Balanced |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | control | 384 | 65 | 59 | 117 | 176 | 61.33% |
| 43 | control | 768 | 90 | 58 | 157 | 215 | 65.76% |
| 43 | near | 384 | 31 | 64 | 59 | 123 | 57.68% |
| 43 | near | 768 | 110 | 50 | 176 | 226 | 61.98% |
| 47 | control | 384 | 31 | 64 | 59 | 123 | 57.68% |
| 47 | control | 768 | 70 | 58 | 120 | 178 | 60.94% |
| 47 | near | 384 | 31 | 64 | 59 | 123 | 57.68% |
| 47 | near | 768 | 82 | 55 | 142 | 197 | 61.46% |

Both seeds returned valid bits for all scored prompts. At the endpoint, close gains were +20 and +12, while equality moved −8 and −3. Gains on gap 1 alone were +6 and +8 out of 128; on gap 5 they were +14 and +4. Balanced accuracy moved −3.78 and +0.52 percentage points. Seed 43 was behind on the primary measure at midpoint; seed 47 was tied. This is directional evidence for fewer false change predictions at this endpoint, not a replicated improvement in discrimination under the predefined gate. Neither arm beat the always-no-change raw benchmark and the plain-code transfer evaluation was not run.

Do not select an earlier checkpoint or scale the comparator on this result. A follow-up should start from a positive control with established response accuracy and report both sides of the intended behavioral distinction. The prior [10M list-lookup study](../iterator-state/README.md#identifier-diversity-across-model-sizes) offers a better baseline for a fresh contrast-coverage challenge; it does not show that list lookup transferred to iterator reasoning.

## Verified records

Protocol SHA-256: `237c47ac90fbb13e5a84a630f437d4f52463124514a0f3938601e9ce752e462a`. Pack audit: `52fa86584de76f3edce71ed611ccd59439dab475698e80fe86ae930ad6e29117`. Development declaration: `8485006458f052b942376fd49813d77bc0a4bd070a02000b871003270240f769`. Aggregate result: `91ff9d1b88209c5506dfd9a4cf7d660762e231fe707d88a328ed0c6bb3dbbc68`.

| Seed | Arm | Endpoint checkpoint | Evaluation |
| ---: | --- | --- | --- |
| 43 | control | `8c892c891bf8ea35fe73cb928d15121ee4ff638a8364061cc5f96ab91e4f5ef6` | `7a81f008311c5ff723b15b7a7c00348bc453f233da25ba23f4ee7060a1ccdb38` |
| 43 | near | `e5ad388796b6b3d62bb789d14609f041f5851ba08694abb77868d84791a25fc9` | `25fd6fd5dcb2af40837539af085ff378671ecd866ecd77dffe4cc7edce5808e8` |
| 47 | control | `71967b7df6e29a929a8a7113bf42914ad42dd6b31e2a78b47b9d02fc3c7f02c1` | `ce2ee7e2b93e01990b20cf109e0f7ddf828fee83ea4b1bb492c37094c9b5b1a8` |
| 47 | near | `d1e96939f506aff93f606c96894a14c7363c91ac4c2646b84d8fa9b712c54dc0` | `907bb7893f61fc1d53ff00b7df92e7acf106bd17bd47e7f5479ae55e8fdbf6e8` |
