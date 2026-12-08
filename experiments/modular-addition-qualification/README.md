# Can we measure acquisition on a known rule?

[Mathematics of Learning](../mathematics-of-learning/README.md) | [Learning Collider proposal](https://github.com/supernovae/kybern-workshop/pull/199)

The four-pair wording screen in [Workshop #198](https://github.com/supernovae/kybern-workshop/pull/198)
did not reach reliable transfer. Before crossing initialization with data order,
qualify a new detector on one explicit rule: map the residues 0 through 12 to
symbols A through M and predict `(a + b) % 13` from two visible operands.

This is a native Model Lab adaptation of a task studied in
[Nanda et al.](https://arxiv.org/html/2301.05217). It is not a reproduction of
the paper's architecture, full-batch protocol or acquisition time. The answer
must be generated without options or retries. The exact oracle defines the
labels and never serves the learner's answers at evaluation.

## Design and decision

- Training sees 117 ordered queries from 65 unordered groups. Development and
  confirmation each have 26 ordered queries from 13 separate unordered groups.
  Both orientations always stay in the same split; every held-out split has two
  ordered examples per residue. All diagonals are in training.
- Shuffle control permutes training labels within equal-sized groups, preserves
  the output histogram and commutativity, and changes 111 of 117 labels.
  Initial seed, input sequence, template, target masks, label frequencies,
  batch and update budget are shared. The oracle's labels score both arms on
  held-out queries. The shuffle arm's own labels score whether it fit the training data.
- Advance only if the true-label run generates at least 106/117 trained answers
  and both orientations are right on at least 11/13 development groups, at two
  consecutive 512-step checkpoints after initialization. Then evaluate only the
  second selected checkpoint on confirmation and require 11/13 there too.
- The untrained control must be at or below 3/13 full development groups. At
  the 4,096-update budget the shuffled arm must fit at least 106/117 seen
  labels but get no more than 3/13 full development groups.
- This is qualification on seed 17. It cannot attribute differences to order
  or initialization, test a Fourier predictor, or justify any DarkMatter change.

## Reproduce

Use Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe` with a
registered Intel XPU BF16 runtime and the standard CPU evaluation path. Run
from this recipe directory. Put generated material under ignored `work/`.
The inline construction is the task oracle and split definition; no weights,
prepared data, or generated panels are tracked in Git.

```sh
mkdir -p work/panels work/oracle/chat work/shuffle/chat
python3 - <<'PY'
from collections import Counter
from pathlib import Path
import hashlib
import json
import random

p = 13
tokens = "ABCDEFGHIJKLM"
groups = {"train": [], "development": [], "confirmation": []}
for r in range(p):
    off = [(a, b) for a in range(p) for b in range(a + 1, p) if (a + b) % p == r]
    off.sort(key=lambda pair: hashlib.sha256(f"mol-split-v1:{pair}".encode()).digest())
    groups["train"] += off[:4] + [(r * pow(2, -1, p) % p,) * 2]
    groups["development"].append(off[4])
    groups["confirmation"].append(off[5])
assert len(set(sum(groups.values(), []))) == p * (p + 1) // 2
train = sorted(groups["train"])
labels = {pair: sum(pair) % p for pair in train}
shuffled = {}
# Shuffle independently within equal-size commutation groups, preserving label counts.
for diagonal in (False, True):
    keys = [pair for pair in train if (pair[0] == pair[1]) == diagonal]
    target = [labels[pair] for pair in keys]
    random.Random(130443 + diagonal).shuffle(target)
    shuffled.update(zip(keys, target, strict=True))
def expand(keys):
    return sorted(set(keys) | {(b, a) for a, b in keys})
assert Counter(labels[tuple(sorted(k))] for k in expand(train)) == Counter(
    shuffled[tuple(sorted(k))] for k in expand(train))
assert sum(labels[k] != shuffled[k] for k in labels) >= 55

def question(a, b):
    return f"{tokens[a]} + {tokens[b]} ="

def row(a, b, answer):
    return {"format_version": 2, "loss_mode": "assistant_only", "messages": [
        {"role": "user", "content": question(a, b)},
        {"role": "assistant", "content": tokens[answer]},
    ]}

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True) + "\n")

def dump_rows(path, rows):
    Path(path).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

for arm, mapping in (("oracle", labels), ("shuffle", shuffled)):
    dump_rows(f"work/{arm}/chat/train.jsonl",
        [row(a, b, mapping[tuple(sorted((a, b)))]) for a, b in expand(train)])
    dump_rows(f"work/{arm}/chat/validation.jsonl",
        [row(a, b, (a + b) % p) for a, b in expand(groups["development"])])
    for split in (*groups,):
        items = []
        for a, b in expand(groups[split]):
            answer = mapping[tuple(sorted((a, b)))] if split == "train" else (a + b) % p
            items.append({"id": f"{a}-{b}", "category": split,
                "prompt": f"<|im_start|>user\n{question(a,b)}<|im_end|>\n<|im_start|>assistant\n",
                "kind": "text", "accepted": [tokens[answer]]})
        dump(f"work/panels/{arm}-{split}.json", {
            "schema_version": 1, "name": f"mod13-{arm}-{split}", "max_new_tokens": 6,
            "split": "final" if split == "confirmation" else "development", "items": items})
dump("work/inputs.json", {split: {"unordered": len(keys), "ordered": len(expand(keys))}
    for split, keys in groups.items()} | {"shuffled_changed_ordered":
    sum(labels[tuple(sorted(k))] != shuffled[tuple(sorted(k))] for k in expand(train))})
PY
```

Set `STUDY_RUNTIME_PROFILE` to the local profile file. Fit once on training
inputs only; do not fit a second tokenizer on shuffled labels. The intended
native fit has 288 entries. An existing tokenizer is not interchangeable.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export KLAB_WORK_DIR="$PWD/work/lab"
klab tokenizer train tokenizer.yaml
klab inspect oracle.yaml --explain
klab data prepare oracle.yaml
klab data prepare shuffle.yaml
klab train oracle.yaml --require-prepared --run-id mod13-smoke-17 \
  --runtime-profile "$STUDY_RUNTIME_PROFILE" --stop-after-step 2
klab train oracle.yaml --require-prepared --run-id mod13-oracle-17 \
  --runtime-profile "$STUDY_RUNTIME_PROFILE"
klab train shuffle.yaml --require-prepared --run-id mod13-shuffle-17 \
  --runtime-profile "$STUDY_RUNTIME_PROFILE"
```

Use every saved point from 0 to 4,096 in steps of 512. The scoring unit is an
unordered operand pair. Its strict credit is one only if both ordered items
have `correct: true` in the native answer receipt. Seen accuracy counts
ordered examples. Read the shuffle train panel at step 4,096. Keep
confirmation sealed unless the prespecified development gate selects a point.

```sh
ARM=oracle STEP=512 SPLIT=development
TAG=$(printf '%08d' "$STEP")
RUN="mod13-$ARM-17"
CP=$(find "work/runs/$RUN/checkpoints" -maxdepth 1 -type d -name "step_${TAG}_gen_*" | sort | tail -1)
test -n "$CP"
klab checkpoint verify "$CP" --json
klab eval "$RUN" --runs-dir "$PWD/work/runs" --checkpoint "$CP" \
  --backend cpu --answers "work/panels/$ARM-$SPLIT.json"
```

## Results

See [qualification status](RESULT.md).
