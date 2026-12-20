# NASA feedback pilot: closed loop vs source refresh

For runnable study helpers, start from [the pinned replay worktree](REPLAY.md).

**Independent record labels improved receipt selection in this pilot, not reliable end-to-end answers. The closed loop did not collapse.**

## Contrast

Both arms started from the same frozen 27.4M-parameter sibling-coverage
checkpoint (seed 67, update 800). They used the same 384 prompts, ordered
batches, fresh AdamW state, and 192 optimizer updates each: four rounds
of two passes, batch 16, learning rate 0.0001. Every round relabeled from
that arm's current model. The model chose the highest-logit next token
among A, B and unknown. Training used full-vocabulary cross-entropy on
that first token only, so both arms had exactly 3,072 supervised targets.

The refreshed arm instead used source-verified targets for one quarter of
the prompts per round, selected by rotating whole hosts before looking at
the predictions. Across rounds this replaced 16, 18, 12 and 13 proposed
labels, respectively. The record-based verifier checks the exact planet
against both displayed NASA rows and returns unknown when neither row
matches. The source information was independent of the model's outputs;
this was label correction on fixed prompts, not adding new documents or
testing acquisition of new facts. The closed arm never receives verifier
labels. Evaluation uses the original development partition (20 eligible
hosts, 120 items), disjoint by host from the pilot's 64 seed hosts. No final
holdout was opened. Each host's six prompts test both query/receipt orders
and the absent sibling. All 20 eligible development hosts are included.

## Result

| Round | Closed: all six | Refreshed: all six | Closed: correct items | Refreshed: correct items |
| --- | ---: | ---: | ---: | ---: |
| 0 (frozen) | 4/20 | 4/20 | 72/120 | 72/120 |
| 1 | 5/20 | 6/20 | 83/120 | 92/120 |
| 2 | 3/20 | 8/20 | 75/120 | 97/120 |
| 3 | 4/20 | 9/20 | 81/120 | 93/120 |
| 4 | 4/20 | 13/20 | 81/120 | 104/120 |

At round four, supported choices were 48/80 closed and 69/80 refreshed;
exact absent-case abstention was 33/40 and 35/40, respectively (38/40
before training). The refreshed fit improved selection but did not
uniformly improve abstention.

The original greedy decoder, scored independently with exact receipt-label
and year requirements and native stopping, got **1/20, 1/20, 2/20** whole
groups for the frozen parent, closed endpoint and refreshed endpoint.
Exact individual answers were **57/120, 60/120, 73/120**, respectively:
supported 19, 27, 38 out of 80; absent 38, 33, 35 out of 40. Thus the 13/20
result is a constrained decision readout, not a result for generated
answers. The closed loop's small item-level improvement and unchanged
whole-group endpoint do not demonstrate drift to noise or collapse.
One checkpoint and four rounds cannot establish a general threshold.
No external teacher, preference update, or neural source-of-truth claim
is evaluated here. The causal contrast is access to verified targets in
this specific loop; there is no fixed-teacher or once-only supervision
arm to establish that recursion uniquely helped.

## Replay

Follow [the coverage replay](NASA-COVERAGE-REPLAY.md) to rebuild the
seed-67 sibling parent, using Model Lab
`80dc790cffa5341e4a9d0517b9c05f918e8cef41`. Place it under
`coverage-v1/runs/coverage-v1-67-sibling` and provide the authorized
`coverage-v1/profile-0.yaml`. The scripts expect the same frozen source
CSVs and tokenizer from that recipe. From this experiment directory:

```sh
PYTHONPATH="$PWD:$PYTHONPATH" python feedback-v1/nasa_feedback.py unused --preflight
PYTHONPATH="$PWD:$PYTHONPATH" python feedback-v1/nasa_feedback.py feedback-v1/replay67
python feedback-v1/summarize.py feedback-v1/replay67
```

Run with the pinned Model Lab environment (PyTorch 2.15.0+xpu in this
receipt) on an idle XPU. The training loop uses the native model loader
and independent AdamW adaptation; endpoint generation uses the native
Model Lab scorer. The full source fingerprint, parent weights, tokenizer,
round data/order, prediction traces, exact generation receipts and
checkpoint hashes are retained. The original run names its parent in
loader metadata; adapted endpoint receipts separately identify the
actual adapted weights. Intermediate checkpoints are weights only;
optimizer state is carried between rounds in memory, not exported.
