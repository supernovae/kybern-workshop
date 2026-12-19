"""Score fictional receipt edits paired to the original frozen-model outputs."""
import collections
import hashlib
import json
from pathlib import Path
import sys

panel_path, baseline_path, edited_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_bytes())
baseline = json.loads(baseline_path.read_bytes())
edited = json.loads(edited_path.read_bytes())
variants = ("identity_swap", "selected_year", "unselected_year")


def index(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate item ID")
    return indexed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if edited["answers"]["sha256"] != digest(panel_path):
    raise ValueError("edited answer key does not match")
if baseline["answers"]["sha256"] != "ccf019e445f066e08725ce16e29f32d156f2f50f66b9a112c343de529ff16c9d":
    raise ValueError("original answer key does not match")
if baseline["identity"]["checkpoint_sha256"] != edited["identity"]["checkpoint_sha256"]:
    raise ValueError("checkpoints do not match")
original = index([x for x in baseline["answers"]["items"] if x["category"] == "supported"])
key = index(panel["items"])
predicted = index(edited["answers"]["items"])
if predicted.keys() != key.keys() or len(original) != 643:
    raise ValueError("incomplete panel")
result = {kind: collections.Counter() for kind in variants}
all_pass = 0
for name, anchor in original.items():
    passed = bool(anchor["correct"])
    for kind in variants:
        new = predicted[f"{name}.{kind}"]
        declared = key[new["id"]]
        assert new["accepted"] == declared["accepted"] and new["category"] == kind
        c = result[kind]
        c["exact"] += new["correct"]
        c["original_and_edit_exact"] += anchor["correct"] and new["correct"]
        c["original_exact_edit_wrong"] += anchor["correct"] and not new["correct"]
        c["original_wrong_edit_exact"] += not anchor["correct"] and new["correct"]
        c["original_exact_frozen_answer"] += (
            anchor["correct"] and anchor["normalized_answer"] is not None
            and anchor["normalized_answer"] == new["normalized_answer"]
        )
        c["label_exact"] += str(new["normalized_answer"]).startswith(new["accepted"][0][:3])
        c["year_exact"] += str(new["normalized_answer"]).endswith(new["accepted"][0][-4:])
        passed &= bool(new["correct"])
    all_pass += passed
print(json.dumps({
    "step": edited["identity"]["step"],
    "checkpoint_sha256": edited["identity"]["checkpoint_sha256"],
    "baseline_receipt_sha256": digest(baseline_path),
    "edited_receipt_sha256": digest(edited_path),
    "n": len(original), "original_exact": sum(x["correct"] for x in original.values()),
    "original_and_all_edits_exact": all_pass,
    "variants": {k: dict(v) for k, v in result.items()},
}, indent=2, sort_keys=True))
