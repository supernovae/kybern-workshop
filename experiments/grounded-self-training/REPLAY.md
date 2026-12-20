# Replaying the completed grounded self-training study

The Workshop default branch keeps the experiment design, native declarations and result receipts. The exact 11 study helpers remain in the [immutable pilot snapshot](https://github.com/supernovae/kybern-workshop/tree/f039dc5b9349c9d548ca505e20ed2ce759e45544/experiments/grounded-self-training); they are not installed Model Lab commands. Use that snapshot for every shell block that calls a local Python helper. Do not substitute new generators or execute old CI workflows.

From a Workshop clone with `origin` pointing to this repository:

```sh
REPLAY_ROOT="$(mktemp -d)"
SNAPSHOT=f039dc5b9349c9d548ca505e20ed2ce759e45544
git fetch origin "$SNAPSHOT"
git worktree add --detach "$REPLAY_ROOT/workshop" "$SNAPSHOT"
cd "$REPLAY_ROOT/workshop/experiments/grounded-self-training"
```

Pin [Model Lab](https://github.com/supernovae/model-lab/tree/80dc790cffa5341e4a9d0517b9c05f918e8cef41) to `80dc790cffa5341e4a9d0517b9c05f918e8cef41`. The recorded B70 runtime used Python 3.14.8 and PyTorch 2.15.0+xpu. The two NASA CSV inputs are separate from Git; recover the exact exports or verify regenerated exports against the hashes in the [preflight](nasa-ps-preflight.json) and [development receipt](nasa-development-receipt.json). A newer NASA export is a new input, not an exact replay. Do not generate the sealed final panel.

- CPU-only control: `python drift_control.py`; this is finite resampling, not a model result.
- Native source-supervised training: [prepare inputs and tokenizer](README.md#native-qualification-replay), then use the [recorded B70 commands](NASA-B70-BASELINE.md#native-replay).
- Coverage and width comparisons: [rebuild the matched packs and score the checkpoints](NASA-COVERAGE-REPLAY.md).
- Neural feedback: [resume from the specified seed-67 sibling parent and run the two arms](NASA-FEEDBACK-PILOT.md#replay). The pilot uses an experiment-local optimizer loop and native Model Lab loading and scoring; it is not a general trainer.

Published reports contain the aggregate outcomes. Raw runs, model weights and per-item receipts were retained in lab storage, not checked into Git. Intermediate feedback saves carry weights only; optimizer state is not a published resume artifact. The procedure is pinned; it is not a claim of independent or cross-hardware reproduction.
