# Reliable hint: two-start neural qualification

The 7900 XTX ROCm runs `rare-hint-positive-271` and
`rare-hint-positive-277` both completed the
[frozen plan](rare-evidence-positive-plan.json), using Model Lab
`6b488cbdbc7796ed57d0d386e35608e60de0acbe` in BF16. Held-out greedy
exact answers were scored with Model Lab on CPU. A quad is correct only
if both choices are selected correctly under each of the two irrelevant
tags.

| Updates | Assistant targets | Seed 271 exact items / strict quads | Seed 277 exact items / strict quads |
| ---: | ---: | ---: | ---: |
| 512 | 98,304 | 250/256 · 61/64 | 178/256 · 26/64 |
| 1,024 | 196,608 | 256/256 · 64/64 | 256/256 · 64/64 |
| 1,536 | 294,912 | 256/256 · 64/64 | 256/256 · 64/64 |

Both passed the predeclared endpoint threshold of 58/64. The first
observed pass differed across starts, but both were perfect at the next
saved checkpoint. The intervals do not locate the actual transition
or separate initialization from order. The packed train and validation
tokens and masks matched across starts. The [compact result](rare-evidence-positive-result.json)
records the input plan, checkpoint and native score digests; an independent
recount checked the accepted answers and every native response against
the held-out panel.

**Decision:** Keep exact hint use as a qualification control. It shows
compositional use of the visible L/R cue on unseen pairs of familiar
values. It does not show whether a rare fact is learned, retained,
or used when a common shortcut predicts the opposite answer. A rare-vs-weak
visible cue run would primarily test calibration under stochastic labels;
defer it while the live question is about learning stable relationships.

## Exact native replay

Use the [lookup environment](../../lookup-order-confirmation/REPRODUCE.md)
with the pinned Lab, tokenizer, and ROCm profile (`PY` and `PROFILE`).
Run from `experiments/lookup-order-confirmation`. Generate only this
fixture in its own scratch directory. If `work/` is a symlink, set `D`
to a real absolute scratch path before running the commands:

~~~sh
: "${PY:=python}"
: "${PROFILE:?Set PROFILE to a verified ROCm runtime profile}"
D=${D:-"$PWD/work/rare-hint-positive"}
mkdir -p "$D"
export KLAB_WORK_DIR="$D/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
"$PY" - "$D" <<'PY'
import hashlib, json, pathlib, random, sys

out = pathlib.Path(sys.argv[1])
ring = [f"{a}_{b}" for a in "abcdefgh" for b in "mnpqrstw"]

def rows(hops):
    for hop in hops:
        for i, left in enumerate(ring):
            right = ring[(i + hop) % len(ring)]
            for hint, answer in (("L", left), ("R", right)):
                for tag in "AB":
                    yield i, hint, tag, f"Choices: {[left, right]!r}\nHint: {hint}\nTag: {tag}", repr(answer)

def line(obj):
    return json.dumps(obj, sort_keys=True) + "\n"

for name, hops in (("train", range(1, 21)), ("validation", [21])):
    split = [
        line(dict(format_version=2, loss_mode="assistant_only", messages=[
            dict(role="user", content=prompt), dict(role="assistant", content=answer)
        ]))
        for _, _, _, prompt, answer in rows(hops)
    ]
    random.Random(2026120842).shuffle(split)
    (out / f"{name}.jsonl").write_bytes("".join(split).encode())

items = [
    dict(id=f"{i}-{h}-{t}", category=t, kind="text",
         prompt=prompt + "\nResult:", accepted=[answer])
    for i, h, t, prompt, answer in rows([27])
]
(out / "panel.json").write_bytes(line(dict(
    schema_version=1, name="reliable-hint-positive-v1", split="final",
    max_new_tokens=12, items=items,
)).encode())
(out / "quads.json").write_bytes(line([
    [item["id"] for item in items[i:i+4]] for i in range(0, len(items), 4)
]).encode())
p = pathlib.Path("../mathematics-of-learning/methodology/rare-evidence-positive-plan.json")
plan = json.loads(p.read_bytes())
for name, expected in plan["data_sha256"].items():
    assert hashlib.sha256((out / name).read_bytes()).hexdigest() == expected, name
assert hashlib.sha256(pathlib.Path("assets/tokenizer.json").read_bytes()).hexdigest() == plan["tokenizer_sha256"]
PY

for seed in 271 277; do
  klab config derive run.yaml --set "seed=$seed" \
    --set 'optimizer.floor=0.001' --set 'training.max_steps=1536' \
    --set "dataset.train_path=\"$D/train.jsonl\"" \
    --set "dataset.validation_path=\"$D/validation.jsonl\"" \
    --set "dataset.cache_dir=\"$D/prepared\"" --set "logging.root_dir=\"$D/runs\"" \
    --set 'dataset.train_max_documents=5120' --set 'dataset.train_max_tokens=327681' \
    --set 'dataset.validation_max_documents=256' --set 'dataset.validation_max_tokens=16385' \
    --output "$D/seed-$seed.yaml"
  klab data prepare "$D/seed-$seed.yaml"
  name="rare-hint-positive-$seed"
  klab train "$D/seed-$seed.yaml" --require-prepared --run-id "$name" --runtime-profile "$PROFILE"
  for step in 512 1024 1536; do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$D/runs/$name/checkpoints/$stem"*
    [ "$#" = 1 ] && [ -d "$1" ] || exit 1
    klab eval "$name" --runs-dir "$D/runs" --checkpoint "$1" --backend cpu \
      --answers "$D/panel.json" > "$D/$seed-$step.eval.json"
  done
done
~~~

For each output read `answers.items`, checking that the run ID,
checkpoint step and target count match. Count exact items and count
each group in `quads.json` only when all four item IDs are correct.
The result hashes identify the original receipts; machine-specific
runtime metadata can differ in a replay.
