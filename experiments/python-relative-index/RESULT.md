# Frozen checkpoints did not qualify the signed-index comparison

[Source audit and design](README.md)

Both models could still do the ordinary four-value task. Neither reliably
handled the longer list and the explicit-plus control. This battery
does not isolate a failure to count from the end of a list.

## Results

The primary slice takes `k=3,4` across 64 worlds: a triple passes if the
original, prepended and appended lists all get the correct value. Every
equivalent positive index in this slice is among 0, 1, and 2, the only
indices used in the training prompts. The remaining two indices are
diagnostic because some five-value cases require an unseen nonnegative
index. Each model must get at least 96/128 on both the ordinary and
explicit-plus controls before a negative-specific deficit is actionable.

| Training seed | Ordinary | Explicit plus | Negative |
| --- | ---: | ---: | ---: |
| 43 | 53/128 | 0/128 | 0/128 |
| 47 | 2/128 | 2/128 | 2/128 |

The ordinary results by view identify where the control failed:

| Seed | Query | Four-value original /64 | Five-value prepend /64 | Five-value append /64 |
| --- | --- | ---: | ---: | ---: |
| 43 | Equivalent to −3 | 64 | 3 | 5 |
| 43 | Equivalent to −4 | 59 | 58 | 57 |
| 47 | Equivalent to −3 | 64 | 5 | 7 |
| 47 | Equivalent to −4 | 64 | 4 | 10 |

Across all four indices, the explicit-plus and negative completions
were byte-for-byte identical in **768/768** cases for seed 43 and
**764/768** for seed 47. The 768 corresponding prompt pairs had equal
token counts but distinct token IDs, so this was not an identical-input
artifact. The signed forms also change how the digit is tokenized
relative to the ordinary prompt. The result does not attribute the
failure to a sign token, a particular positional mechanism, or a
capability limit.

## Reproduction and scope

- Ran exact-answer evaluation on Threadripper CPU (PyTorch
  `2.15.0+xpu`, FP32 evaluator) with Model Lab
  `f268047b10de2b367104e5b65bea006d3365592d`. Both 9,982,080-parameter
  varied-name runs were trained on ROCm to 393,216 supervised targets.
  Replayed the 384-item historical ordinary-lookup witness on each model.
  Every raw output and correctness decision matched its retained replay.
- The native panel uses 64 development worlds, 27 historical
  held-out assignment names and 48 literals present in both training
  answer vocabularies. The two 1,152-item shards are grouped by world
  to keep every triple intact. The unordered lists exclude those
  extracted from 16 checked original and related source manifests.
  The exact integrity receipts, evaluation hashes and all cell
  counts are in [the record](results/development.json). The native model
  shards depend on retained historical source artifacts. The
  [source-only audit](README.md#rebuild-the-source-audit) has no such
  dependency.
- With a verified copy of the historical run and matching development
  shards, replay with:
  ```sh
  klab checkpoint verify "$CHECKPOINT" --json
  klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" \
    --backend cpu --answers "$DEVELOPMENT_SHARD" > "$REPLAY"
  ```
  Join native item IDs to their three-view groups and count a pass only
  when every item is correct. Never mix the exploratory and primary indices.
- No models were trained or changed. Earlier saves were not scored
  because the endpoint positive controls did not qualify. The
  independently materialized confirmation shards remain unscored.

**Decision:** Close this signed-index assay at the tested setting. Do
not spend GPU time adapting these checkpoints on this comparison.
Reopen only with an ordinary baseline that transfers to the new list
length and a matched punctuation control that already works. For an
implementation with a genuine Python list and an in-range index,
normalizing the index is already an exact operation.
