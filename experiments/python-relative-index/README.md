# Does learned Python lookup transfer to negative indices?

[All experiments](../README.md) · [Mathematics of Learning](../mathematics-of-learning/README.md)

A learned model may know how to select a value by position without knowing
how Python counts from the end of a list. Check that distinction before
training another curriculum. The
[Python sequence rule](https://docs.python.org/3.15/library/stdtypes.html#common-sequence-operations)
normalizes a negative index to `len(sequence) + index` in the in-range
cases tested here. Related prior evidence is the
[four-value lookup control](../darkmatter/capability-directed/iterator-state/lookup-controls.md):
two roughly 10M-parameter models kept exact lookup on most fresh groups.

**Result:** [The frozen comparison missed its controls](RESULT.md). No training followed.

## Source audit (completed)

For each four-value list, query every index from −1 to −4. Prepend a
new value and repeat the same query; the answer should stay put.
Append a different new value to the original list and repeat; the answer
should change. Score all three cases together. For each case also
record the equivalent nonnegative query so the model check can separate
negative-index interpretation from trouble with the longer list.

| Method | Development triples | Independent triples |
| --- | ---: | ---: |
| Normalize the index first | 256/256 | 256/256 |
| Pick the same absolute slot as if the list had length four | 0/256 | 0/256 |
| Discard the minus sign and wrap into range | 0/256 | 0/256 |
| Always pick the last value | 64/256 | 64/256 |

Both panels were checked on CPython 3.12.16; each contains 64 base lists,
four indices per list, and 768 cases. No unordered value set occurs on
both panels. Always-last passes exactly the −1 triples, so retain
per-index scores; aggregate correctness alone would hide that shortcut.
The source audit did not evaluate or train a model.

### Rebuild the source audit

Run this with Python 3.12 or later. It needs no model or dependencies.
The printed SHA-256 values bind the sorted-key, compact JSON row lists
with their final newline. Neither list file needs to be committed.

```bash
python3 - <<'PY'
import hashlib
import json

def sha(data):
    return hashlib.sha256(data).hexdigest()

seen = set()
for split in ("dev", "replication"):
    rows, worlds = [], set()
    scores = dict(normalize=0, fixed_four=0, drop_minus=0, last=0)
    for g in range(64):
        six = sorted(range(10, 100), key=lambda n: sha(
            f"mol-relative-index-v1:{split}:{g}:{n}".encode()
        ))[:6]
        x, a, b = six[:4], six[4], six[5]
        views = {"original": x, "prepend": [a, *x], "append": [*x, b]}
        worlds.update(tuple(sorted(s)) for s in views.values())
        for k in range(1, 5):
            want = [s[-k] for s in views.values()]
            assert want[0] == want[1] != want[2]
            scores["normalize"] += all(s[len(s)-k] == s[-k] for s in views.values())
            scores["fixed_four"] += all(s[4-k] == s[-k] for s in views.values())
            scores["drop_minus"] += all(s[k % len(s)] == s[-k] for s in views.values())
            scores["last"] += all(s[-1] == s[-k] for s in views.values())
            for arm, s in views.items():
                rows.append(dict(group=g, arm=arm, negative=-k, positive=len(s)-k,
                                 values=s, answer=s[-k]))
    assert len(rows) == len({(tuple(r["values"]), r["negative"]) for r in rows}) == 768
    assert not seen & worlds
    seen |= worlds
    data = (json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n").encode()
    print(split, sha(data), scores)
PY
```

Development digest: `86dff2f9869f53130cbd0e9e98d28659a63dfd63fbf35de0c0c19d66ec25c174`.
Independent digest: `b981cbdb6253909d73232ce8ca213b27a1291789341a2a59dccb9bf3f8d97879`.

## Next decision: qualify the frozen model comparison

Use the exact prompt conventions and known value vocabulary of the
qualified lookup checkpoints. Verify the retained weights and tokenizer
with Model Lab, audit source and fixture overlap against the actual
historical training, validation, and evaluation inputs, and bind a
separate native evaluation to those verified artifacts. The numeric
source sketches above demonstrate index semantics; they do not establish
that those literals are in a checkpoint's trained answer vocabulary.
Choose and record the native development and confirmation groups before
any model scoring. Do not treat the historical quarter-step readouts as a
qualification of the new panel.

- Compare direct nonnegative queries and equivalent negative queries
  over the same lists. Report exact joint and per-index behavior, separate
  from in-list ranking. Keep the ordinary comparison by list length.
- If ordinary lookup fails on five values, a five-value negative miss
  does not diagnose signed indexing. Qualify a narrower four-value
  comparison or stop the branch. If both signed and ordinary controls
  pass, record transfer and skip another training run.
- A sign-specific drop only warrants a training comparison after the
  ordinary capability has a measured non-ceiling acquisition interval.
  Keep source worlds, exposure, masks, initialization and native
  comparison clock matched between a paired-coverage treatment and a
  shuffled pairing of the same examples. Reserve untouched confirmation
  worlds; use the development results to decide if this contrast is
  informative, never to claim final transfer.
