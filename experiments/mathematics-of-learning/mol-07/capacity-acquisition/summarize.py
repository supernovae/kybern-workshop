"""Strict paired decision scores from native klab evaluation JSON."""
import argparse
import collections
import json
import math
from pathlib import Path

def best(p):
    v = max(p.values())
    winners = [k for k, x in p.items() if math.isclose(x, v, abs_tol=1e-10, rel_tol=1e-8)]
    return winners[0] if len(winners) == 1 else None

def score(a, rows, diagnostic=False):
    remaining = set(rows)
    groups = collections.defaultdict(list)
    counts = collections.defaultdict(list)
    for item in a["decisions"]["items"]:
        key = item["id"]
        remaining.remove(key)
        row = rows[key]
        assert item["group"] == row["group"]
        gold = row["options"][row["target"].index(1)]
        p, q = item["probabilities"], item["rotated_probabilities"]
        assert set(p) == set(q) == set(row["options"])
        groups[row["group"]].append((row["category"], gold, best(p) == best(q) == gold))
    assert not remaining
    for entries in groups.values():
        assert len(entries) == 2 and len({x[0] for x in entries}) == 1
        assert {x[1] for x in entries} == {"yes", "no"}
        counts[entries[0][0]].append(all(x[2] for x in entries))
    nslices, per_slice = (2, 12) if diagnostic else (4, 8)
    assert len(counts) == nslices and all(len(v) == per_slice for v in counts.values())
    return {
        "step": a["identity"]["step"],
        "supervised_targets": a["identity"]["tokens_seen"],
        "checkpoint_sha256": a["identity"]["checkpoint_sha256"],
        "pairs": {k: [sum(v), len(v)] for k, v in sorted(counts.items())},
        "passes_at_this_checkpoint": None if diagnostic else all(sum(v) >= 7 for v in counts.values()),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("declarations", type=Path)
    ap.add_argument("native_evals", type=Path, nargs="+")
    ap.add_argument("--known-wording-diagnostic", action="store_true")
    args = ap.parse_args()
    rows = {}
    for line in args.declarations.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        count = json.loads(row["state"].split(": ", 1)[1])["unreserved_slots"]
        expected = "yes" if count > 0 else "no"
        assert row["options"][row["target"].index(1)] == expected
        assert row["id"] not in rows
        rows[row["id"]] = row
    print(json.dumps([score(json.loads(p.read_text(encoding="utf-8")), rows, args.known_wording_diagnostic)
                      for p in args.native_evals], indent=2))
