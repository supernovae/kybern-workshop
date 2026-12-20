# NASA discovery-year baseline: seed 41, one B70

For runnable study helpers, start from [the pinned replay worktree](REPLAY.md).

The pinned source-supervised task learned output format and some evidence use, but did not qualify as a reliable parent for recursive training. This is development-only, one initialization. No teacher, recursive update, preference update, or final holdout was scored.

All checkpoints were evaluated with the native unmodified greedy first-line answer path on the same 643 supported and 643 withheld cases (493 catalog host components). The paired column requires both the correct label/year and abstention on the corresponding withheld case.

| Step | Supervised targets seen | Supported exact /643 | Withheld abstained /643 | Both correct /643 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 200 | 94,264 | 153 | 300 | 49 |
| 400 | 188,459 | 244 | 430 | 147 |
| 600 | 282,710 | 372 | 347 | 176 |
| 800 | 377,021 | 350 | 416 | 202 |

All outputs were length-limited/malformed at step 0; all met the native form check from step 200 onward. At step 800, 227/643 withheld questions elicited a well-formed label/year assertion without the matching evidence. At step 600, better supported selection coincided with worse withheld abstention than step 400 or 800; no single terminal score captures that tradeoff. The endpoint succeeds on both views of only 31.4% of pairs.

On the supported panel, always copying the displayed A row gets 332/643 correct, compared with 350/643 at the endpoint. That comparator has zero withheld abstentions and is not a model of the full paired task. At the endpoint 35 wrong supported answers were exact copies of the other printed row and 13 well-formed supported assertions used an unprinted year. Shared copies of the only wrong printed row do not by themselves establish inherited teacher bias. Measure new same-wrong errors against frozen and matched updated student controls.

## Native replay

Workshop input recipe `c485408b1d7baaee47b673a00295fe4916ff65d5`; Lab `80dc790cffa5341e4a9d0517b9c05f918e8cef41`; Python 3.14.8, Torch 2.15.0+xpu, one Intel Arc Pro B70, BF16, seed 41. SDPA selected its math fallback on this runtime. Preserve the pinned recipes and frozen NASA inputs documented in the [development receipt](nasa-development-receipt.json). This run stopped at its 800-update cap; 8,192,000 is the configured ceiling, not the measured count of assistant-supervised targets.

After replaying tokenizer and native pack preparation, use an authorized XPU profile pointing at the B70 runtime, device index 0, with BF16 required:

```sh
klab stage qualify.yaml --through warmup --runtime-profile "$PROFILE" --output work/b70-stage
klab train qualify.yaml --runtime-profile "$PROFILE" --run-id nasa-year-seed41
klab eval nasa-year-seed41 --runs-dir work/runs --checkpoint "$GENERATION" \
  --answers generated/answers.json --backend xpu --runtime-profile "$PROFILE"
```

The standalone answer command writes a content-addressed receipt and prints its path; it does not accept `--output`. Development answers SHA256: `ccf019e445f066e08725ce16e29f32d156f2f50f66b9a112c343de529ff16c9d`. Native tokenizer SHA256: `21010afa19bc9bf920fa36d82f3de144d3a0bbb9c64fa47433981c705b756daf`; pack manifest identity: `61f0be6fd94aa1e94a3a34bdf85aeca54c60153d023314c7c57956081cbd135f`. Checkpoints and per-item receipts stay in lab artifact storage, not Git.

| Generation | Checkpoint SHA256 from evaluator | Answer receipt SHA256 |
|---|---|---|
| step_00000000_gen_000001 | 833dd79f2a14a6ea4cb52b4b06961ce8db58bf4cf6673bebe919b5e5d30a9441 | 264c6fffe247e56e2e1da11b98f1975a19bbabbe36fd0cb8815698509d38743a |
| step_00000200_gen_000002 | bf746321a505bc8d55f78f1e17a61fe89383f0362b6fd030ef4c970a3345f460 | 7e6daa496c18639558d0adcb29eb0078648149d3ec65889fb677fbe0d2813115 |
| step_00000400_gen_000003 | a40a6ed44cec905c7f706c0a619c122bb1e5e6da3b6e1b07eac279837f26b791 | c86bad9b16ce975700a77957dac12f3b58db3b3fc7ce2c5fa9da0f293f69c8a6 |
| step_00000600_gen_000004 | bc48d66611cfc3f493d8379b03066634351259a76598018dfc8e8b803b7f538a | 907482a57af1329edaafca6b358c819e7944f0e7350bba72c1b77038c712343d |
| step_00000800_gen_000005 | f1d07845cc499cf4a530c7c6a24b9e3dbf7d7924afb2b81e1ab7e4213466441b | 7b04283795c4ce7a2f4bad4a335faa13466e651d03433c18a3499ed38657025c |

Next discriminating test: use the existing checkpoints and the development data only. Swap which receipt matches while preserving position and formatting; independently change a selected year and an unselected year. Score edits as groups against the exact string-match-plus-year-copy oracle and fixed-position baselines. This distinguishes weak name/receipt binding, year copying, and abstention before paying for another train. Do not convert the present result into evidence for or against collapse.
