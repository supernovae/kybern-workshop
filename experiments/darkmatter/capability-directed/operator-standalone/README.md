# ROCm standalone comparison-change control

Follow-up to [the mixed auxiliary and direct-comparison trials](../a2-positive-controls/README.md). Before testing transfer, can a small decoder learn the proposed auxiliary task on its own: does swapping `<` for `<=` change the printed bit for these two integers?

## Protocol

Two independently initialized ~10M decoders (seeds 43 and 47) use the same 384-wide, five-layer, 1,024-token setup as the previous ROCm micro diagnostic. Training runs alongside neither the previous A2 runs nor a new B70 job: AMD RX 7900 XTX, PyTorch 2.15.0+rocm10.0, BF16, Model Lab `f268047b10de2b367104e5b65bea006d3365592d`. Both were trained from scratch for 768 updates, 3,145,728 input positions and 49,152 applied assistant targets. The same prepared training epoch had 18,432 isolated 128-position documents, 2,359,297 positions including the final boundary, and 36,864 masked targets. The 50:50 class balance counts source documents, not optimizer update weights.

The sole training prompt contains both print statements and asks whether the outputs differ. The model never gets either individual result as an answer target. Exact integer labels were evaluated using Python `<` and `<=`. Training examples use signed three-digit operands with differences 0, ±2, ±4, ±8, ±16 or ±32, excluding multiples of 11 as operands. The development panel has 64 disjoint anchor choices (multiples of 11 withheld from training and validation anchors), each tested at differences 0, ±1 and ±12. The other operand may have occurred in training. Neither nonzero development distance appears in training. This measures a narrow signed-integer task, not Python in general.

The predeclared endpoint gate for each seed was: beat the always-no-change baseline (256/320, 80% raw; 50% balanced), reach 75% balanced accuracy, and reach 65% on each distance cell. Step 0 and 384 are descriptive, not alternative checkpoint choices. Balanced accuracy is the mean of equality recall and pooled unequal recall. Invalid output counts as an error.

## Results

| Seed | Step | Equal /64 | −1 /64 | +1 /64 | −12 /64 | +12 /64 | Correct | Balanced accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 0 | 0 | 0 | 0 | 0 | 0 | 0/320 | 0.00% |
| 43 | 384 | 59 | 13 | 16 | 26 | 26 | 140/320 | 61.91% |
| 43 | 768 | 58 | 23 | 20 | 36 | 31 | 168/320 | 66.80% |
| 47 | 0 | 0 | 0 | 0 | 0 | 0 | 0/320 | 0.00% |
| 47 | 384 | 64 | 6 | 3 | 14 | 14 | 101/320 | 57.23% |
| 47 | 768 | 58 | 14 | 11 | 28 | 22 | 133/320 | 59.96% |

At steps 384 and 768 every reply was a valid binary answer for both seeds; none was valid at random initialization. Unequal recall improved from 81 to 110 of 256 for seed 43 and from 37 to 75 of 256 for seed 47, but both still tended to predict a change on unequal operands, especially at distance one. Neither seed passed the standalone gate. **Unhinted transfer was not run**; this is a standalone acquisition failure at this recipe and budget, not a negative transfer result or a claim that more capacity cannot help. A matched follow-up could test close unequal examples while retaining a completely unseen distance and anchor split; this result does not establish whether proximity, exposure, or representation is the main limit.

### Receipt anchors

Protocol SHA-256: `1a80b70b1e33ebd66834dfeb698c704940586a3d861f7f22ca7b2b96d76a5260`. Native checkpoint verification and answer-panel digest checks passed for all six evaluations. Endpoint seals and evaluation-receipt digests:

| Seed | Checkpoint | Evaluation |
| ---: | --- | --- |
| 43 | `d18d9ecd0e06f162d47e8adfe229910d3e428d8ddfb9f103be0bdf48e14787b2` | `b7e58fb77ccdb89d1d9a8ef6ce6676ad7ee547d494b5c876eaf2fc4145278aa7` |
| 47 | `aafc576f62f0980c3bddbb6b3ca60d92201cd084baa14e24972fa874c0347ec3` | `4568a31f1afd6379726367cce01b8737527cf541370104677f7764ad0c523e3d` |
