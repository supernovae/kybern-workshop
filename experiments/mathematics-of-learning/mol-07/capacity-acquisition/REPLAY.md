# Replay the frozen capacity experiments

Workshop's current tree keeps the native configurations, recorded numbers
and reproduction commands, not study-specific executable helpers. The exact
sources used for the public B70 replay and four-pair test remain in the
[immutable study snapshot](https://github.com/supernovae/kybern-workshop/tree/527b1d172c601b8f3d0fe6fb4b73ed423b6fd898/experiments/mathematics-of-learning/mol-07/capacity-acquisition).
Use that revision to regenerate the synthetic inputs and strict-pair
receipts, rather than substituting a new generator or a new scorer.

From a Workshop clone, create a detached worktree at that revision:

```bash
REPLAY_ROOT="$(mktemp -d)"
SNAPSHOT=527b1d172c601b8f3d0fe6fb4b73ed423b6fd898
git fetch origin "$SNAPSHOT"
git worktree add --detach "$REPLAY_ROOT/workshop" "$SNAPSHOT"
cd "$REPLAY_ROOT/workshop/experiments/mathematics-of-learning/mol-07/capacity-acquisition"
```

Then use the baseline, wording or population commands documented in this
study, with Model Lab pinned to
[`6b488cb`](https://github.com/supernovae/model-lab/tree/6b488cbdbc7796ed57d0d386e35608e60de0acbe)
and a local B70 runtime profile. The snapshot supplies the original
helper files, and generated inputs remain under its ignored `work/`.
There is no need to merge or execute an old Workshop workflow.

The [recorded input checksums](results/public-replay-sha256.txt) distinguish
an exact rebuild from a similar fixture. After rendering the decisions
and fitting the tokenizer, run `sha256sum -c results/public-replay-sha256.txt`
from the frozen experiment directory. See the
[public B70 replay receipt](results/public-b70-replay.json) for verified
same-device checkpoint parity. These are replay instructions for a
completed experiment, not a request to rerun it during CI.
