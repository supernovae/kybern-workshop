# Replay the ordinary two-hop exposure comparison

[Result](DENSITY.md) · [Base recipe](REPRODUCE.md)

Run the [base recipe](REPRODUCE.md) far enough to create the source files
and the prepared 1% pack. Set `BASELINE` to that scratch directory;
it must still have the original documented `prepare.sh`, `launch.sh`
and `collect.py`. Use the same `CPU_PY`, `XPU_PY` and `PROFILE`.
Use a new empty working directory and a verified idle B70 for training.

Copy the following to a shell in that directory. It writes the bounded
source transformation and a replay script alongside a separate work
directory. Only the ordinary arm is ever trained.

~~~sh
set -euo pipefail
export BASELINE CPU_PY XPU_PY PROFILE
cat > density.py <<'PY'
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
PY
cat > replay-density.sh <<'SH'
#!/usr/bin/env bash
# Execute in a new empty scratch directory, with an idle B70 for run mode.
set -euo pipefail
B=$(realpath "${BASELINE:?Set BASELINE to the rebuilt 1% study scratch directory}")
P=${CPU_PY:?Set CPU_PY to the Model Lab CPU interpreter}
D=$(pwd)
test "$D" != "$B"
test -z "$(find . -mindepth 1 -maxdepth 1 -print -quit)"
test "$(cat "$B/model-lab.sha")" = 1622e7eb591e483b3357d76c7f9e7e421e8f3047
if [ "${1:-run}" != run ] && [ "$1" != prepare ]; then
  printf 'Usage: bash %s [prepare|run]\n' "$0" >&2
  exit 2
fi
export CPU_PY
mkdir sham
cp "$B"/{development.json,source.json} .
cp "$B/sham/validation.jsonl" sham/
ln -s "$B/pinned" pinned
cp "$B/model-lab.sha" .
export PYTHONPATH="$D/pinned/src" KLAB_WORK_DIR="$D/sham/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
c=$(dirname "$(realpath "$0")")
"$P" "$c/density.py" "$B"
"$P" -m klab config derive "$B/sham/run.yaml" \
  --set "dataset.cache_dir=\"$D/sham/prepared\"" --set "dataset.train_path=\"$D/sham/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/sham/validation.jsonl\"" --set "logging.root_dir=\"$D/sham/runs\"" \
  --output "$D/sham/run.yaml"
"$P" -m klab config validate "$D/sham/run.yaml" --kind run
"$P" -m klab data prepare "$D/sham/run.yaml"
"$P" "$c/density.py" "$B" audit | tee packed.json
date -u +%FT%TZ > PACKED
if [ "${1:-run}" = prepare ]; then exit 0; fi
# Reuse the native train/verify/eval with identical seed, cadence, and panel.
# Baseline scripts must come from REPRODUCE.md, with the documented interpreter/profile variables.
for f in launch.sh collect.py; do
  grep -Fq mol-sparse-canary-sham-619-b70 "$B/$f"
  sed 's/mol-sparse-canary-sham-619-b70/mol-canary-density-r08-619-b70/g' "$B/$f" > "$f"
done
bash launch.sh
SH
mkdir work
cd work
# To check packed inputs only, append the argument 'prepare'.
bash ../replay-density.sh
~~~

The native `packed.json` (SHA-256
`df52a84fad7575ea297f6f448094f2b6cd8fc1cbfe82ec48702ada144d913e42`)
was rebuilt byte-for-byte using `prepare` in a separate scratch
directory. Native GPU trajectory hashes are not assumed portable
across backend, runtime, or accelerator changes.

## Replay seed 631 with earlier saves

Set `DENSE` to the completed 8% work directory from the previous section.
Both `BASELINE` and `DENSE` must use the documented portable launch script.
From a new empty directory, run the two arms sequentially on one verified
idle B70. This reuses both prepared packs without reordering either pack.
The early 8, 16 and 24 reads are additive and use the same cadence in both
arms.

~~~sh
export BASELINE DENSE CPU_PY XPU_PY PROFILE
cat > replicate.sh <<'SH'
set -euo pipefail
trap 'r=$?; printf "%s\n" "$r" > EXIT; date -u +%FT%TZ > END' EXIT
D=$(pwd)
P=${CPU_PY:?Set the Model Lab CPU interpreter}
for dose in r01 r08; do
  b=$1
  if [ "$dose" = r08 ]; then b=$2; fi
  (
    mkdir -p "$D/$dose/sham"
    cd "$D/$dose"
    cp "$b"/{source.json,development.json,model-lab.sha,PACKED} .
    ln -s "$b/pinned" pinned
    export PYTHONPATH="$PWD/pinned/src"
    "$P" -m klab config derive "$b/sham/run.yaml" --set 'seed=631' --set 'checkpoint.every_steps=8' \
      --set "logging.root_dir=\"$PWD/sham/runs\"" --output "$PWD/sham/run.yaml"
    # Reuse the exact existing packs; this changes seed and save cadence, not recipe.
    "$P" -m klab config validate sham/run.yaml --kind run
    old_id=$(basename "$(find "$b/sham/runs" -mindepth 1 -maxdepth 1 -type d -name 'mol-*' | head -n 1)")
    test -n "$old_id"
    new_id="mol-canary-density-$dose-631-b70"
    sed -e "s/$old_id/$new_id/g" -e 's/0 32 64/0 8 16 24 32 64/' "$b/launch.sh" > launch.sh
    sed -e "s/$old_id/$new_id/g" -e 's/(0,32,64,/(0,8,16,24,32,64,/' \
        -e 's/qualified=all(s is not None and s>32 for s in firsts.values()) and/qualified=all(firsts[c] is not None and any(0 < j < firsts[c] and readout[j][c][0] < bar for j in steps) for c,bar in (("related",108),("independent",27))) and/' "$b/collect.py" > collect.py
    bash launch.sh
  ) > "$D/$dose.log" 2>&1
done
SH
bash replicate.sh "$(realpath "$BASELINE")" "$(realpath "$DENSE")"
~~~

Compare the initial `weights-00001.safetensors` files at step 0. The
same-seed pair must agree but different seeds need not. Replay the late
diagnostic in the `r08` arm by verifying checkpoint steps 1960, 1968,
1976 and 1992 and running the exact same `klab eval` command as in
`launch.sh` on each. Group membership and slot order are declared in
`development.json`; no new test examples are used. These extra
checkpoints are diagnostic only, not substitutions for the fixed cutoff.

## Replay the one late cooldown

From a new scratch directory set `FLAT_631` to the seed-631 8% directory
(previous section, `r08`) and `FLAT_619` to the original 8% work
directory. Reuse their documented native launch scripts. Run:

~~~sh
export FLAT_631 FLAT_619 CPU_PY XPU_PY PROFILE
cat > cooldown.sh <<'SH'
set -euo pipefail
ROOT=$(pwd)
trap 'r=$?; printf "%s\n" "$r" > EXIT; date -u +%FT%TZ > END' EXIT
P=${CPU_PY:?Set the CPU interpreter}
export CPU_PY
for seed in 631 619; do
  old=$1
  if [ "$seed" = 619 ]; then old=$2; fi
  (
    mkdir -p "$ROOT/$seed/sham"
    cd "$ROOT/$seed"
    cp "$old"/{source.json,development.json,model-lab.sha,PACKED} .
    ln -s "$old/pinned" pinned
    export PYTHONPATH="$PWD/pinned/src" KLAB_WORK_DIR="$PWD/sham/lab"
    "$P" -m klab config derive "$old/sham/run.yaml" --set 'checkpoint.every_steps=8' \
     --set 'training.stable_steps=1520' --set 'optimizer.lr_schedule="wsd"' \
     --set 'optimizer.wsd_decay_steps=464' --set 'optimizer.floor=0.0001' \
     --set "logging.root_dir=\"$PWD/sham/runs\"" --output "$PWD/sham/run.yaml"
    "$P" -m klab config validate sham/run.yaml --kind run
    oldid="mol-canary-density-r08-$seed-b70"
    newid="mol-canary-density-wsd-$seed-b70"
    sed -e "s/$oldid/$newid/g" -e 's/0 32 64/0 8 16 24 32 64/' \
        -e 's/1952 1984 2000/1952 1960 1968 1976 1984 1992 2000/' "$old/launch.sh" > launch.sh
    sed -e "s/$oldid/$newid/g" -e 's/"seeds":\[619\]/"seeds":['"$seed"']/' \
        -e 's/(0,32,64,/(0,8,16,24,32,64,/' -e 's/1952,1984,2000/1952,1960,1968,1976,1984,1992,2000/' \
        -e 's/qualified=all(s is not None and s>32 for s in firsts.values()) and/qualified=all(firsts[c] is not None and any(0 < j < firsts[c] and readout[j][c][0] < bar for j in steps) for c,bar in (("related",108),("independent",27))) and/' "$old/collect.py" > collect.py
    bash launch.sh
    for step in 00000000 00001536; do
      p=("$old/sham/runs/$oldid/checkpoints/step_${step}"_gen_*/weights-00001.safetensors)
      n=("$PWD/sham/runs/$newid/checkpoints/step_${step}"_gen_*/weights-00001.safetensors)
      test "${#p[@]}" -eq 1 && test "${#n[@]}" -eq 1
      cmp "${p[0]}" "${n[0]}"
      printf '%s ' "$step"
      sha256sum "${n[0]}" | cut -d' ' -f1
    done > prefix-weights.txt
  ) > "$ROOT/$seed.log" 2>&1
done
SH
bash cooldown.sh "$(realpath "$FLAT_631")" "$(realpath "$FLAT_619")"
~~~

Do not treat a run as a matched schedule contrast unless its prefix
weight comparisons pass.
