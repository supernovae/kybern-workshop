# A halfway shuffle did not rescue novel lookup

Two new ROCm runs switched between the same flat-rate batch orders
after 2,048 of 4,096 updates. Each used 786,432 supervised targets and
the same start-79 weights. No example was added, removed, or moved
between optimizer batches. Before the switch, each crossed run
reproduced its no-switch counterpart's five saved weight files.
At the switch the optimizer state, RNG, schedule and data cursor
also matched exactly. All 4,096 applied batches and group rates
per arm matched the planned streams.

| First half | Second half | Novel exact pairs at 2,048 → 2,560 → 3,072 → 3,584 → 4,096 (/64) | Familiar at 4,096 (/64) |
| --- | --- | --- | ---: |
| Reference | Reference | 52 → — → — → — → 64 | 64 |
| Reference | Reordered | 52 → 58 → 49 → 64 → 61 | 64 |
| Reordered | Reference | 19 → 28 → 20 → 32 → 30 | 62 |
| Reordered | Reordered | 19 → — → — → — → 33 | 63 |

Both switched runs finished three pairs below the no-switch run
that shared their **first** half. Both pass the familiar control
and the [frozen six-pair criterion](FLAT-LR-RESULT.md#next-test-switch-only-the-order-after-2048-updates).
In this comparison the second-half order neither recovered the
weaker path nor erased the stronger one. The weaker path still
learned more after halfway, so this is not evidence that it is
irreversible at another budget, learning rate, or starting weight.
The intervention changed a training history, not optimizer moments
independently of weights.

[Compact native receipt](results/flat-lr-midpoint.json).

## Reproduce the halfway switch

Start with the already prepared flat-rate reference and reordered
streams in `$CHRONOLOGY`. Work in that directory using the environment
and native controls from [the chronology recipe](CHRONOLOGY-REPRODUCE.md).
The flat streams are already materialized in the inverse of the
loader's epoch-zero permutation. Copy the stored rows belonging to
the first 2,048 applied updates from the prefix stream, then the
remaining rows from the suffix stream. No shuffle is added.

~~~sh
cd "$CHRONOLOGY"
mkdir -p work/midpoint
"$STUDY_PY" - <<'PY'
from collections import Counter
import json
from pathlib import Path
from klab.data.packing import epoch_order

a, b = "reference", "chronology"
streams = {x: Path(f"work/inputs/{x}.jsonl").read_bytes().splitlines(keepends=True)
           for x in (a, b)}
ledgers = {x: [json.loads(row) for row in Path(f"work/audit/{x}.expected.ndjson").read_text().splitlines()]
           for x in (a, b)}
assert all(len(streams[x]) == 131072 and len(ledgers[x]) == 4096 for x in (a, b))
for lo, hi in ((0, 2048), (2048, 4096)):
    assert Counter(tuple(z[1:]) for z in ledgers[a][lo:hi]) == Counter(tuple(z[1:]) for z in ledgers[b][lo:hi])
first = set(epoch_order(131072, 113, 0).tolist()[:65536])
for prefix, suffix in ((a, b), (b, a)):
    tag = f"{prefix}-then-{suffix}"
    rows = [streams[prefix if i in first else suffix][i] for i in range(131072)]
    assert Counter(rows) == Counter(streams[prefix])
    Path(f"work/inputs/{tag}.jsonl").write_bytes(b"".join(rows))
    ledger = ledgers[prefix][:2048] + ledgers[suffix][2048:]
    Path(f"work/midpoint/{tag}.expected.ndjson").write_text("".join(json.dumps(row) + "\n" for row in ledger))
PY
for tag in reference-then-chronology chronology-then-reference; do
  prefix=${tag%%-then-*}
  "$STUDY_PY" -m klab config derive "flat-$prefix.yaml" \
    --set "dataset.train_path=\"work/inputs/$tag.jsonl\"" --output "flat-$tag.yaml"
  "$STUDY_PY" -m klab data prepare "flat-$tag.yaml"
done
~~~

Train both `flat-$tag.yaml` with the same verified start-79 donor, using
the [native train and observer](FLAT-LR-RESULT.md#reproduce) with run IDs `flat-midpoint-79-$tag`.
Check actual applied batches against the crossed ledgers and the rate
trace against the flat-rate control. At update 2,048 compare weights and
optimizer tensors, counters, parameter grouping, schedule, cursor and RNG
with the no-switch prefix run. Use the lab's checkpoint verification before
loading either local training state for comparison. Score updates 2,048,
2,560, 3,072, 3,584 and 4,096 with the same native exact panel.

