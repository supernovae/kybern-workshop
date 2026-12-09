# Re-run the read-only spillover audit

Use the verified retained native answers from the
[receipt-pointer recipe](../../../receipt-pointer/REPRODUCE.md) and
[unmarked receipt-binding recipe](../../../receipt-binding/REPRODUCE.md).
The supplied input file below pins the published ledger's expected checkpoints,
counts and native receipt hashes. Run using Model Lab
`a23cddc74ca25b1d2ec43a8ca713d8d2b36d332e` (read-only coherence utility).
The result stores full slot marginals; the checked-in summary omits those arrays.
The full audit SHA-256 is `5a2b17dae2c60a1938a17cd2da6cf8345a5e3eb6f120a890df895f7f9b189b34`.

```sh
python - input-reference.json "$RECEIPT_POINTER_ROOT" "$UNMARKED_ROOT" > full-audit.json <<'PY'
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from klab.evaluation.coherence import summarize_coherence

reference, valid_root, neutral_root = map(Path, sys.argv[1:])
spec = json.loads(reference.read_text())
root = {**{arm: valid_root / arm for arm in ("valid", "sham")}, "neutral": neutral_root}

def read(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()

groups, sha = read(root["valid"] / "groups.json")
assert sha == spec["protocol_group"]
summary = {}
for arm in ("valid", "sham", "neutral"):
    current_groups, group_digest = read(root[arm] / "groups.json")
    assert current_groups == groups, arm
    cells = spec["arms"][arm] if arm in spec["arms"] else spec["neutral"]
    for step, ref in sorted(cells.items(), key=lambda x: int(x[0])):
        rows = {}
        eval_ids = []
        for filename, expected in sorted(ref["files"].items()):
            receipt, digest = read(root[arm] / filename)
            assert digest == expected
            ident = receipt["identity"]
            assert ident["checkpoint_sha256"] == ref["checkpoint"]
            assert ident["tokens_seen"] == ref["targets"] and ident["step"] == int(step)
            panel_path = root[arm] / f"held.{filename.split('.')[-3]}.json"
            panel, panel_sha = read(panel_path)
            assert panel_sha == receipt["answers"]["sha256"]
            assert {r["id"]:r["accepted"] for r in panel["items"]} == {r["id"]:r["accepted"] for r in receipt["answers"]["items"]}
            for r in receipt["answers"]["items"]:
                assert r["id"] not in rows
                rows[r["id"]] = r
            eval_ids.append(digest)
        record = dict(step=int(step), targets=ref["targets"], group_sha256=group_digest,
                      checkpoint_sha256=ref["checkpoint"], receipt_hashes=eval_ids, scopes={})
        for scope in ("agree","opposite"):
            worlds, strata = {}, {}
            for group in groups:
                if group["scope"] != scope:
                    continue
                label = {rows[m]["category"].removesuffix("-"+scope) for m in group["items"]}
                assert len(label) == 1
                ident = str(group["world"])
                worlds[ident] = tuple(rows[m]["correct"] for m in group["items"])
                strata[ident] = label.pop()
            scored = summarize_coherence(worlds,strata=strata,draws=1999,seed=441)
            pooled = scored["pooled"]
            correct = sum(map(sum, worlds.values()))
            assert correct == ref["by_scope"][scope]["items_correct"]
            assert pooled["complete_worlds"] == ref["by_scope"][scope]["strict"]
            record["scopes"][scope] = dict(correct=correct, worlds=pooled["worlds"], all_correct=pooled["complete_worlds"],
                                           distribution=pooled["correct_member_counts"], slot_accuracy=pooled["slot_accuracy"],
                                           pooled=pooled["normalized_excess"], adjusted=scored["difficulty_adjusted"],
                                           source_strata={k:v["worlds"] for k,v in scored["strata"].items()})
        summary.setdefault(arm,[]).append(record)
buckets={0:Counter(),1:Counter()}
for a in range(10):
    for b in range(10):
        n=a+b
        buckets[n//10][n%10]+=1
assert all(sum(c[k] for c in buckets.values())==10 for k in range(10))
print(json.dumps({"schema_version":1,"pointer":summary,
                  "uniform_units_pair_control":{"worlds":100,"without_bit":10,"with_bit":sum(max(c.values()) for c in buckets.values()),
                                                "counts_by_carry_and_units":buckets}},sort_keys=True))
PY
```
