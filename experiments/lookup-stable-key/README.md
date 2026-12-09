# Stable key binding: an ordinary-frequency control

Can a small neural model recover a stable relationship from supervision and
carry it into new candidate contexts? The [reliable-hint qualification](../mathematics-of-learning/methodology/rare-evidence-positive-result.md)
showed that the model can apply an explicit answer cue. This experiment
keeps the surface format and replaces the answer cue with an arbitrary
key-to-side relationship that must be learned from examples.

**Result:** [Both arms missed the strict transfer gate; a one-token
neighbor edit isolated a shortcut](RESULT.md).
[Matched follow-up: balance the candidate components](BALANCED.md).
[Retained neural reference specimens and native replay](REFERENCE-SPECIMENS.md).
[Position-swap diagnostic](POSITION-SWAP.md).

## What is held fixed

Each candidate pair is crossed with eight keys, both L/R hint values,
and two target exposures per resulting prompt. In **stable**, a key
always selects the same side, regardless of hint. In **volatile**, both
distinct targets occur once for **every** identical prompt. Keyless
labels balance for every candidate pair and hint in both arms. There is
no relationship to recover in the volatile source, even if the entire
input is available. The aggregate counts of the actual packed target
strings, the packed prefixes, and the masks match exactly. We used
only 31-token prompts, including after a one-token change in either
the key or hint. Two candidate-pair distances supply 128 distinct
contexts per key; the duplicate labels do not create new contexts.

Both arms use the same 5-layer lookup configuration, BF16 on ROCm,
the same 1,536 updates and 294,912 applied targets per run, and a fixed
checkpoint cadence. Within each seed only the target assignment
changes; do not substitute a warm start, a different native
optimizer or a different data-order seed.

Test 16 separately held-out candidate pairs. For each of four
opposite-key pairs, score every distinct key × hint combination.
A group earns credit only when both keys select their assigned answers
under both hints. The formerly decisive cue now has no information.
A predictor that ignores the key, or follows only the hint, cannot
pass a group. The [frozen decision](plan.json) requires at least 58/64
strict groups, at least 13/16 for every opposite-key pair, and at
least 32/64 more than the same-seed volatile arm at the endpoint,
for both independent seeds. Score both arms on this same stable
holdout. Volatile's own irreducible per-prompt error is not a model
failure. Record acquisition at updates 512, 1,024 and 1,536.

This is an ordinary-frequency positive control, not a test of rarity
or of whether an existing model retains ordinary lookup alongside an
exception. If it qualifies, test frequency and competition with an
established default next. If it does not, diagnose frequent binding
first; do not sweep the low-frequency regime.

## Native reproduction

Use the pinned Lab and ROCm profile in the [reliable-hint replay](../mathematics-of-learning/methodology/rare-evidence-positive-result.md#exact-native-replay).
From `experiments/lookup-order-confirmation`, set up an absolute real
scratch directory `D`, and define `klab` using the same Python, threads
and profile. Run the source construction below. It uses no external data
and no alternate learning engine.

~~~sh
mkdir -p "$D"
"$PY" - "$D" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json, random, sys

out = Path(sys.argv[1])
ring = [f"{a}_{b}" for a in "abcdefgh" for b in "mnpqrstw"]
key_pairs = [("A", "F"), ("G", "B"), ("C", "D"), ("E", "I")]
left = {a for a, _ in key_pairs}
keys = sorted(x for pair in key_pairs for x in pair)
def dump(obj):
    return json.dumps(obj, sort_keys=True) + "\n"
def write(name, obj):
    (out / name).write_bytes(dump(obj).encode())
def contexts(hops, ids=range(64)):
    for hop in hops:
        for i in ids:
            yield i, [ring[i], ring[(i + hop) % 64]]
def prompt(values, hint, key):
    return f"Choices: {values!r}\nHint: {hint}\nTag: {key}"
def row(p, y):
    return dump(dict(format_version=2, loss_mode="assistant_only",
        messages=[dict(role="user", content=p), dict(role="assistant", content=repr(y))]))
for split, hops in (("train", [1, 5]), ("validation", [21])):
    stable, volatile = [], []
    counts = Counter()
    for i, pair in contexts(hops):
        for key in keys:
            for cue in "LR":
                p = prompt(pair, cue, key)
                side = int(key not in left)
                stable.extend([row(p, pair[side])] * 2)
                # Two contradictory labels per identical prefix. The order of
                # the two answers alternates independently of the assigned key.
                a = (i + (cue == "R")) % 2
                volatile.extend([row(p, pair[a]), row(p, pair[1-a])])
                counts[p] += 2
    assert set(counts.values()) == {2}
    order = list(range(len(stable)))
    random.Random(2026120819).shuffle(order)
    for label, rows in (("stable", stable), ("volatile", volatile)):
        (out / f"{label}-{split}.jsonl").write_bytes("".join(rows[j] for j in order).encode())
items, quads = [], []
for i, pair in contexts([27], range(0, 64, 4)):
    for k0, k1 in key_pairs:
        group = []
        for key, answer in ((k0, pair[0]), (k1, pair[1])):
            for cue in "LR":
                ident = f"{i}-{key}-{cue}"
                items.append(dict(id=ident, category=key, kind="text",
                    prompt=prompt(pair, cue, key) + "\nResult:", accepted=[repr(answer)]))
                group.append(ident)
        quads.append(group)
write("panel.json", dict(schema_version=1, split="final", name="stable-key-binding-v1",
                         max_new_tokens=12, items=items))
write("quads.json", quads)
sets = [{tuple(sorted(p)) for _, p in contexts(h)} for h in ([1,5],[21],[27])]
assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))
write("plan.json", dict(schema_version=1, starts=[281,283], arms=["stable","volatile"],
    steps=[512,1024,1536], applied_targets_per_run=294912,
    endpoint_min_stable_quads=58, endpoint_min_advantage_quads=32, total_quads=64,
    endpoint_min_quads_per_key_pair=13, key_pairs=key_pairs,
    sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.jsonl"))}
        | {n:sha256((out/n).read_bytes()).hexdigest() for n in ("panel.json","quads.json")}))
PY
cmp "$D/plan.json" ../lookup-stable-key/plan.json
for seed in 281 283; do
  for arm in stable volatile; do
    klab config derive run.yaml --set "seed=$seed" \
      --set 'optimizer.floor=0.001' --set 'training.max_steps=1536' \
      --set "dataset.train_path=\"$D/$arm-train.jsonl\"" \
      --set "dataset.validation_path=\"$D/$arm-validation.jsonl\"" \
      --set "dataset.cache_dir=\"$D/prepared\"" --set "logging.root_dir=\"$D/runs\"" \
      --set 'dataset.train_max_documents=4096' --set 'dataset.train_max_tokens=262145' \
      --set 'dataset.validation_max_documents=2048' --set 'dataset.validation_max_tokens=131073' \
      --output "$D/$seed-$arm.yaml"
    klab data prepare "$D/$seed-$arm.yaml"
    name="stable-key-$seed-$arm"
    klab train "$D/$seed-$arm.yaml" --require-prepared --run-id "$name" --runtime-profile "$PROFILE"
    for step in 512 1024 1536; do
      stem=$(printf 'step_%08d_gen_' "$step")
      set -- "$D/runs/$name/checkpoints/$stem"*
      [ "$#" = 1 ] && [ -d "$1" ] || exit 1
      klab eval "$name" --runs-dir "$D/runs" --checkpoint "$1" --backend cpu \
        --answers "$D/panel.json" > "$D/$seed-$arm-$step.eval.json"
    done
  done
done
~~~

Compare the prepared arrays against [the measured input hashes](native-audit.json):
hash the first `rows * 64` token IDs and the same slice of supervision
as a boolean array, using their NumPy byte strings. For each native
receipt, verify run ID, checkpoint step, applied targets and eval
panel hash. Score strict groups from the four declared IDs in
`quads.json`; group positions modulo four identify the key pair.
