from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys
import numpy as np

base = Path(sys.argv[1])
original = (base / "sham/train.jsonl").read_text().splitlines()
labels = json.loads((base / "rows.json").read_text())
assert Counter(labels) == {"A": 62720, "R": 640, "I": 640}
assert len(original) == len(labels) == 64000
rows = original.copy()
rho = Random(808619)
def gold(line):
    return json.loads(line)["messages"][-1]["content"]
names = ("fail", "pass")
pool = {y: [s for s, f in zip(original, labels, strict=True) if f == "R" and gold(s) == y] for y in names}
pending = {y: [] for y in names}
assert all(len({*s}) == len(s) == 320 for s in pool.values())
swaps = []
for b in range(0, len(rows), 1000):
    for y in names:
        choices = [i for i in range(b, b + 1000) if labels[i] == "A" and gold(original[i]) == y]
        for i in rho.sample(choices, 35):
            if not pending[y]:
                pending[y] = pool[y].copy()
                rho.shuffle(pending[y])
            rows[i] = pending[y].pop()
            swaps.append(i)
changed = set(swaps)
assert len(changed) == 4480
assert all((x != y) == (i in changed) and gold(x) == gold(y)
           for i, (x, y) in enumerate(zip(original, rows, strict=True)))
new_labels = ["R" if i in changed else f for i, f in enumerate(labels)]
assert Counter(new_labels) == {"A": 58240, "R": 5120, "I": 640}
assert set(Counter(s for s, f in zip(rows, new_labels, strict=True) if f == "R").values()) == {8}

if len(sys.argv) == 2:
    Path("sham/train.jsonl").write_text("\n".join(rows) + "\n")
else:
    # Audit both the raw replacement recipe and the exact inputs Model Lab consumes.
    def packed(root):
        (manifest,) = (root / "sham/prepared").glob("*/manifest.json")
        return manifest.parent
    before, after = packed(base), packed(Path("."))
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    assert Path("sham/train.jsonl").read_text().splitlines() == rows
    for f in ("validation.npy", "validation_supervision.npy"):
        assert digest(before / f) == digest(after / f)
    ids, origmask = (np.load(before / f) for f in ("train.npy", "train_supervision.npy"))
    newids, mask = (np.load(after / f) for f in ("train.npy", "train_supervision.npy"))
    assert len(ids) == len(newids) == len(mask) == len(origmask) == 64000 * 64 + 1
    assert ids[-1] == newids[-1] and origmask[-1] == mask[-1] == 0
    orig_t, new_t, orig_m, new_m = (x[:-1].reshape(-1, 64) for x in (ids,newids,origmask,mask))
    rematerialized = np.flatnonzero(np.any(orig_t != new_t, axis=1) | np.any(orig_m != new_m, axis=1))
    assert set(rematerialized.tolist()) == changed
    assert np.all(orig_m.sum(axis=1) == 3) and np.all(new_m.sum(axis=1) == 3)
    assert np.array_equal(orig_t[orig_m.astype(bool)], new_t[new_m.astype(bool)])
    db = {s: j for j, s in enumerate(original) if labels[j] == "R"}
    for i in changed:
        j = db[rows[i]]
        assert np.array_equal(new_t[i], orig_t[j]) and np.array_equal(new_m[i], orig_m[j])
    print(json.dumps({"supervised_targets": {k: 3*v for k,v in Counter(new_labels).items()},
      "unique_related":len(db), "related_exposures_each":8, "replaced_rows":len(changed),
      "replaced_positions_sha256":sha256(json.dumps(sorted(changed)).encode()).hexdigest(),
      "original_packed":{f:digest(before/f) for f in ("train.npy", "train_supervision.npy")},
      "dense_packed":{f:digest(after/f) for f in ("train.npy", "train_supervision.npy","validation.npy","validation_supervision.npy")},
      "development_sha256":digest(Path("development.json"))}, sort_keys=True))
