"""Re-score pinned carry-bit development receipts; no model calls."""

import hashlib
import json
import re
import sys
from pathlib import Path

from klab.evaluation.coherence import summarize_coherence

root, expected = map(Path, sys.argv[1:])
published = json.loads(expected.read_text())
reference = {
    condition: {
        str(row["step"]): (row["eval_sha"], row["complete_sums"])
        for row in trajectory["history"]
    }
    for condition, trajectory in published["results"].items()
}


def read(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


groups, group_sha = read(root.parent / "tens-control" / "groups.json")
assert len(groups) == 80 and all(len(x) == 4 for x in groups.values())
panels, gold, row_args = {}, {}, {}
for arm in ("cue", "sham"):
    panel, digest = read(root / f"{arm}.development.answers.json")
    panels[arm] = digest
    inputs = {}
    targets = {}
    for row in panel["items"]:
        prompt = row["prompt"].splitlines()[0]
        pattern = r"Add: ([0-9]) ([0-9]) ([0-9]) \+ ([0-9]) ([0-9]) ([0-9])"
        match = re.fullmatch(pattern, prompt)
        assert match, prompt
        inputs[row["id"]] = tuple(map(int, match.groups()))
        targets[row["id"]] = row["accepted"][0]
    if row_args:
        assert row_args == inputs and gold == targets
    row_args, gold = inputs, targets
assert set(gold) == {member for members in groups.values() for member in members}

# A units-to-tens carry propagates into hundreds exactly when the two
# tens digits sum to nine. The split uses source operands, never output.
strata = {}
for world, members in groups.items():
    tens_sums = {row_args[m][1] + row_args[m][4] for m in members}
    assert len(tens_sums) == 1
    strata[world] = (
        "propagates_into_hundreds" if tens_sums == {9} else "does_not_propagate"
    )


def units(value):
    return (
        value[0]
        if isinstance(value, str) and re.fullmatch(r"[0-9]( [0-9]){3}", value)
        else None
    )


result = {}
for condition, trajectory in sorted(reference.items()):
    arm, seed = condition.split("-")
    for step, (digest, exact) in sorted(
        trajectory.items(), key=lambda pair: int(pair[0])
    ):
        r, h = read(root / condition / f"{step}.eval.json")
        assert h == digest
        identity = r["identity"]
        pack = r["answers"]
        assert identity["step"] == int(step)
        assert identity["tokens_seen"] == 320 * int(step)
        assert identity["config"]["seed"] == int(seed)
        assert pack["sha256"] == panels[arm]
        rows = {x["id"]: x for x in pack["items"]}
        assert len(rows) == len(pack["items"]) == len(gold) == 320
        assert set(rows) == set(gold)
        assert all(rows[key]["accepted"] == [answer] for key, answer in gold.items())
        worlds = {
            w: tuple(rows[key]["correct"] for key in ids) for w, ids in groups.items()
        }
        assert sum(map(sum, worlds.values())) == exact == pack["overall"]["correct"]
        readout = summarize_coherence(worlds, strata=strata, draws=1999, seed=4351)
        lower_scope = sum(
            all(
                units(rows[key]["normalized_answer"]) == units(gold[key]) for key in ids
            )
            for ids in groups.values()
        )
        item = {
            "step": int(step),
            "applied_targets": identity["tokens_seen"],
            "correct_items": exact,
            "units_correct_worlds": lower_scope,
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "receipt_sha256": h,
            **readout,
        }
        result.setdefault(condition, []).append(item)
matched = []
for seed in ("937", "941"):
    for cue, sham in zip(result["cue-" + seed], result["sham-" + seed], strict=True):
        assert cue["applied_targets"] == sham["applied_targets"]
        matched.append(
            {
                "seed": int(seed),
                "step": cue["step"],
                "applied_targets": cue["applied_targets"],
                "item_match": cue["correct_items"] == sham["correct_items"],
                "invariant_match": cue["units_correct_worlds"]
                == sham["units_correct_worlds"],
            }
        )
print(
    json.dumps(
        {
            "schema_version": 1,
            "panel_sha256": panels,
            "group_sha256": group_sha,
            "strata_source_counts": {
                label: list(strata.values()).count(label)
                for label in sorted(set(strata.values()))
            },
            "matched_fixed_saves": matched,
            "conditions": result,
        },
        sort_keys=True,
        indent=2,
    )
)
