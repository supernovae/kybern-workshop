# Exploratory early gradient screen

This is a discovery measurement on the eight completed ROCm trajectories,
not a prediction test on unseen starts or schedules. The two development
panels are disjoint from training prompts, the final confirmation panel
and both pilot panels. They pair otherwise matched lookup prompts with
familiar versus novel label combinations (128 rows and 768 supervised
targets per panel). The native FP32 CPU evaluator computes the gradient
of each mean answer-token loss at the fixed saved checkpoint.

| Start-order | Gradient cosine at 512 | Novel development loss at 512 | Exact novel pairs at 4,096 (/64) |
| --- | ---: | ---: | ---: |
| 101-113 | 0.256 | 0.738 | 1 |
| 101-127 | 0.690 | 0.692 | 0 |
| 103-113 | 0.403 | 0.384 | 64 |
| 103-127 | 0.257 | 0.552 | 23 |
| 107-113 | 0.469 | 0.516 | 64 |
| 107-127 | 0.457 | 0.496 | 26 |
| 109-113 | 0.230 | 0.614 | 51 |
| 109-127 | 0.235 | 0.581 | 53 |

At step 512, higher cosine picked the better final order in both of the
two large contrasts, but one cosine separation is only 0.012. The
highest cosine overall (0.690) belongs to the run with 0/64 novel
answers. Lower novel development loss alone picked one of the two
large-contrast winners. These eight correlated cells do not validate
either signal. A raw two-gradient cosine is not alignment with the
optimizer's actual displacement, and this comparison is not causal.

[Development panels](gradient-panels.json) and
[compact native receipts](gradient-screen.json) are separate from the
final exact-answer panel. To replay, materialize each panel's `rows` to
JSONL using the default Python `json.dumps` separators and a newline per
row. Verify `source_sha256`. Use each as the validation source in a copy
of the main native config; prepare 128 isolated length-64 rows. The
training side of each preparation was the first 256 source rows from
`train.jsonl`, only to satisfy packing, and it is not scored.

Pin each declaration to the native prepared manifest and tokenizer,
the checkpoint hash, and to 128 blocks, 768 targets, batch size 8 and
8,192 maximum forward positions. Use Model Lab's
[native development-panel schema](https://github.com/supernovae/model-lab/blob/6b488cbdbc7796ed57d0d386e35608e60de0acbe/docs/evaluation.md#gradient-alignment-between-panels):

~~~sh
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
  --panel familiar.json --gradient-against novel.json --output alignment.json
~~~

Next, measure the signed projection on the realized update on a
separate calibration split and test incremental prediction on
untouched complete trajectories. Compare against loss, applied
targets, gradient/update norms and development-probe loss or margin;
do not tune the feature using the confirmation outcomes.
