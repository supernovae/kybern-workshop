# DarkMatter 10M: fixed vs gap-directed base mix

This is a base-training experiment: all tokens in the prepared plain-text
stream are next-token targets. It uses no chat mask, teacher or RL. It is
not a larger re-run of [the tiny reserve task](../results/README.md).

## Matched comparison

Train a 10,424,448-parameter dense decoder from scratch on one local RX
7900 XTX. Use one shared 4,096-token BPE, seed 41, and the same 4,194,304
target parent checkpoint for both branches. The parent uses about 70%
TinyStories and equal shares of three synthetic mechanisms: state updates,
eligibility, and identifying an item by its label. The smallest count is
one run seed per arm, not independent evidence across training seeds.

Each branch takes three 512-update intervals (1,048,576 targets per
interval). Each interval uses the exact same ordered story documents
in both arms and the same eligible mechanism pools. The fixed arm splits
the remaining ~40% evenly. The adaptive arm budgets ~24% to the worst
development family and ~8% to each other family. Score joint pair accuracy
first, then break ties by higher choice NLL and finally alphabetical stratum
ID. Recheck after each interval. Keep both arms' optimizer resets and ramps
identical. This measures **segmented weights-only continuation**, not
uninterrupted adaptive pretraining.

The native ranking panels each contain 72 answer-changing pairs, 24 per
family. Only the development panel can select data. Score all saved
boundary checkpoints on the transfer panel after the run order and
checkpoint IDs are frozen. Transfer uses distinct vocabulary and
templates, and adds an extra state update in its state task. This is
narrow template/lexical transfer, not evidence of broad reasoning or a
new-domain generalization result. Report joint pair accuracy, answer
margin, two-option NLL and binary Brier, and story-retention NLL. A fixed
answer wins no pair; two uniform choices have an expected 25% joint score.
Conditional Brier is for the two declared one-token words, not calibration
of unconstrained generation.

## Native Lab commands

Pin Model Lab to
[24a27304](https://github.com/supernovae/model-lab/commit/24a273040abd3f3d011b185f53e4c0717e6c548b).
Keep the corpus and tokenizer outside Git. Use the prior converted
TinyStories dataset at the revision in [study.json](study.json) with
source-order prefixes of 22,000 training and 1,024 validation records.
Do not split or reuse validation as training. See the result for file
hashes, document counts, schedules, and checkpoint identity. Public
declarations do not ship the local TinyStories snapshot or checkpoints.

Use ordinary `local_text` JSONL: one `{"text": "..."}` record per
document. Before tokenization, the synthetic stratum rows are the completed
prompts in the [fixture manifest](fixtures.json). Fit the tokenizer on all
1,152 mechanism rows (stratum order as in study.json) followed by the first
5,000 story rows. Stage distinct story partitions by source ranges
`[0,13500), [13500,16400), [16400,19200), [19200,22000)`. Shuffle each
stratum with Python Random seed `100000 * (interval + 1) + stratum_index`
(replay is index 0); mechanism decks cycle in that order. Count encoded
tokens plus one EOS per document. Reserve the same whole-story prefix to the
60% target in both arms; use whole mechanism documents and cap the trailing
unconsumed positions below a 128-token block. Interleave by lowest packed
tokens divided by planned weight, breaking ties in stratum order. See
[study.json](study.json) for the policy. At each intervention interval,
fully allocate the ordered replay prefix without going over 60%, then
fill state-update and eligibility decks to their whole-document quotas.
Use the reference deck to close the residual, reserving its last record
for the final partial block. This keeps the replay supply exact across arms.

```sh
klab tokenizer train "$RECIPE/tokenizer.yaml"
klab train "$RECIPE/model.yaml" --run-id base-10m-bootstrap \
  --backend rocm --runtime "$ROCM_RUNTIME"
klab checkpoint verify "$PARENT" --json
klab config compose "$RECIPE/model.yaml" "$RECIPE/interval.overlay.yaml" \
  "$LOCAL_INTERVAL_BINDINGS" --output interval.yaml
klab train interval.yaml --run-id "$RUN_ID" --backend rocm \
  --runtime "$ROCM_RUNTIME" --promote "$PARENT"
klab eval "$RUN_ID" --runs-dir "$RUNS" --checkpoint "$GENERATION" \
  --backend rocm --runtime "$ROCM_RUNTIME" --ranking "$DEVELOPMENT"
```

Data bindings must set the source path and exact document count for that
interval. Verify committed optimizer targets and the ordered replay bytes
before interpreting scores. The pilot used a bounded checkpoint-level
materializer, not a native adaptive scheduler. Native reusable receipts,
scheduler integration and replay are tracked in
[Model Lab #810](https://github.com/supernovae/model-lab/issues/810).

See the [checkpoint curves and diagnostics](RESULTS.md).
