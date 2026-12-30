# DarkMatter A2 parent boundary controls

Follow-up to the [20M-target proximity pilot](../RESULTS.md). Is the saved parent ready for a matched comparison, or is the baseline still at the floor?

- Parent: step 2290 of g1-300m-a2-fast-weights, 300,154,880 applied targets. The [receipt](receipt.json) identifies the native checkpoint and tokenizer.
- Model: darkmatter-ablation-a2-hybrid-fast-weights, 187.58M FLOP-bearing active parameters, 151.07M sparse lookup parameters, and 2.014 GFLOP/token at sequence length 4096 as recorded for A2.
- Forward-only evaluation on one Intel Arc Pro B70 via pinned Model Lab. Primary development probes are fixed Python snippets with CPython answer verification. Each equality pair changes only the comparison operator; off-boundary pairs must keep the result. Literal returns check the answer interface separately. The same-layout cells use 32 cases each, not 32 independent template families.
- Before evaluation, the threshold for a proximity branch was 24/32 generated pairs correct in **each** supplied-operand and simple-arithmetic equality and away control. Ranking reports both correct answers strictly ahead of the alternative, excluding ties. Off-boundary same-label pairs are scored separately.
- No exact rendered code-and-call matches were found in the parent raw training source using the development panel's function signature and literal values. The prior pilot packs each matched two such fragments. Therefore these controls are not a blind holdout for future training on those packs, and the scan is not a claim about semantic decontamination. The original one-shot final set was not reopened.

## Prespecified checkpoint controls

| Slice | Both generated right | Both ranked strictly right | Valid binary outputs |
| --- | ---: | ---: | ---: |
| composed-away | 0/32 | 12/32 | 0/64 |
| composed-equality | 0/32 | 0/32 | 0/64 |
| literal | 0/16 | 0/16 | 0/32 |
| one-step-away | 0/32 | 14/32 | 0/64 |
| one-step-equality | 0/32 | 6/32 | 0/64 |
| supplied-away | 0/32 | 15/32 | 0/64 |
| supplied-equality | 0/32 | 0/32 | 0/64 |

## Exploratory explicit-output diagnostic

This changes the interface to compact Python plus two preceding worked examples. It is a diagnostic, not a replacement for the original gate or a controlled estimate of the demonstrations' effect alone.

| Slice | Both generated right | Both ranked strictly right | Valid binary outputs |
| --- | ---: | ---: | ---: |
| direct-copy | 0/12 | 0/12 | 1/24 |
| direct-boundary | 0/12 | 0/12 | 0/24 |
| computed-boundary | 0/12 | 0/12 | 0/24 |

## Decision

The parent did not clear the prespecified controls, so the expensive separated/co-packed continuation was not launched. The next training decision should first establish a tiny positive control for direct comparison on the exact intended output interface, with balanced equal/unequal cases and fresh operands, before interpreting any transfer effect from packing. Keep these development panels out of any future one-shot final.

Use the native evaluator against the original run store and the pinned checkpoint: repeat klab eval with the recorded run ID, explicit checkpoint step_00002290_gen_000004, and --answers or --ranking pointing at the matching saved panel. The model weights are not part of this archive.
