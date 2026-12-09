# Answer when the evidence settles it; skip when it does not

[Workshop catalog](../README.md) · [Exact replay](REPRODUCE.md) · [Protocol](results/protocol.json) · [Native scores](results/result.json)

The target is guaranteed to be one of the two displayed records.
The checkpoint ID is masked in *every* input. A supplied L/R marker
identifies the selected row; U indicates there is no selector. If the
two records agree, either row warrants the same answer even under U.
If they disagree and no selector exists, the answer is genuinely
underdetermined, so the prescribed output is `skip`.

We trained a 4.52M-parameter model from scratch in two seeds with
matched recipes and scored 64 held-out pairs, crossing record order,
verdicts, ages, tag and marker. Native packing uses exactly two
supervised label tokens plus EOS for `pass`, `fail` and `skip`.
The held pairs are disjoint from train/validation and the earlier
receipt studies; the keys themselves are familiar. The exact source
oracle scored all 6,144 items and 256 groups correctly.

| Condition | Warranted output | Strict result, each seed | Skips, each seed |
| --- | --- | ---: | ---: |
| Selector supplied, records agree | Selected verdict | 64/64 | 0/2,048 |
| Selector supplied, records disagree | Selected verdict | 64/64 | 0/2,048 |
| No selector, records agree | Common verdict | 64/64 | 0/1,024 |
| No selector, records disagree | Skip | 64/64 | 1,024/1,024 |

The table applies at all three scored saves: 128, 512, and 1,024
updates (12,288, 49,152, and 98,304 supervised targets). A strict pass
means every probe in that scope for the held pair is correct. The
gate was at least 58/64 in each scope in both starts at the cutoff.
This rejects “always skip when U” and “always guess” on the test as designed.

**Decision.** Keep the model as a scoped selective-answer control.
This is trained rule use in a typed setting with known sources, not
evidence of general confidence calibration or finding a checkpoint by
an unmarked ID. The next composition question is whether a justified
false conjunct allows an answer even when the other branch is unknown.
For this closed schema, an exact parser remains the deterministic
reference.

Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`,
PyTorch 2.15.0+xpu. Run IDs: `mol-pointer-selectivity-{619,773}-b70`.
Each used one B70; exact readout was CPU FP32. The documented source
and native packing replay reproduced the fingerprints byte for byte.
