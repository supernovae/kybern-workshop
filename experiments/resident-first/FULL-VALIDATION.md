# DarkMatter resident-first: full shared validation pack

This is a forward-only follow-up to the single-seed matched training study
in [Workshop #188](https://github.com/supernovae/kybern-workshop/pull/188).
No weights changed and no training, new split, or final capability scoring
was performed.

| Terminal checkpoint | Validation loss (nats/target) | Perplexity |
| --- | ---: | ---: |
| A2 width 1024, 338.62M stored parameters | 4.37835 | 79.71 |
| A2 width 768, 282.32M stored parameters | 4.30480 | 74.05 |

Both terminal checkpoints are from step 256, after 33,554,432 applied
targets. The pinned native PyTorch XPU evaluation reports FP32 on one
Intel Arc Pro B70. Each arm scored the **same 771 complete 4,096-target
blocks**, in the same order, for 3,158,016 targets; the incomplete tail
was excluded. The aggregate is summed negative log likelihood divided
by the number of targets. Recomputing it from the recorded sums matched
both receipts. The narrow model led on 754/771 paired blocks, without
ties, with a mean improvement of 0.07355 nats/target and a median paired
block improvement of 0.07150. Blocks from related documents are not
independent replications.

- Wide checkpoint: `9b7c415520aa009a9d94159097f746f004a687aad60ae0c37c3fdc1eaec7d275`.
- Narrow checkpoint: `5cbb3444adf2e0d1f25dfabf1250b2156c24de595aaca440bbc63e79ddb70e0a`.
- Shared prepared validation digest: `f5a1be0478cbf53d3f9057f6a882b12f0b9e33d34fe488716e804d973651200d`.
- Shared tokenizer digest: `c745e8c768cb2ec0b1a08975bd34904e3d11b4f2b992e08f85b250c998d599bc`.

The full pack confirms the loss ordering from the shorter readout. Width,
active compute and parameter count co-vary, so it does not identify a
width-only effect. It does not establish working unseen code repair or
evidence judgment, and doesn't trigger a scale-up.
