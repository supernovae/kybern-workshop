"""Score shared NASA development cases without consulting any model judge.

Inputs: the generated native panel, then Teacher=answers.jsonl pairs.
Each JSONL row has exactly {"id": "...", "response": "..."}. Preserve raw
generation in the receipt; this tool scores exact one-line answers only.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re


FORM = re.compile(r"[AB] \| [0-9]{4}")


def load_responses(path, expected):
    raw = path.read_bytes()
    responses = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if set(row) != {"id", "response"} or not all(isinstance(x, str) for x in row.values()):
            raise ValueError("Expected one string id and response per row")
        ident = row["id"]
        if ident in responses:
            raise ValueError(f"Duplicate response ID: {ident}")
        responses[ident] = row["response"].strip()
    if responses.keys() != expected:
        raise ValueError("Response IDs must match the exact panel")
    return responses, hashlib.sha256(raw).hexdigest()


def compare(items, guesses):
    if not items or len(guesses) < 2:
        raise ValueError("Compare two or more teachers on a nonempty panel")
    readout = {}
    for name, answers in guesses.items():
        counts = Counter()
        for ident, (slice_name, gold) in items.items():
            value = answers[ident]
            counts[slice_name + ":n"] += 1
            if value == gold:
                counts[slice_name + ":correct"] += 1
            if value == "unknown":
                counts[slice_name + ":abstained"] += 1
            elif FORM.fullmatch(value):
                counts[slice_name + ":asserted"] += 1
            else:
                counts[slice_name + ":malformed"] += 1
        readout[name] = dict(counts)
    cross = {}
    for left, right in itertools.combinations(guesses, 2):
        counts = Counter()
        for ident, (slice_name, gold) in items.items():
            x, y = guesses[left][ident], guesses[right][ident]
            counts[slice_name + ":n"] += 1
            if x != gold and y != gold:
                counts[slice_name + ":both_wrong"] += 1
                if x == y and FORM.fullmatch(x):
                    counts[slice_name + ":same_wrong_assertion"] += 1
                elif FORM.fullmatch(x) and FORM.fullmatch(y):
                    counts[slice_name + ":different_wrong_assertion"] += 1
        cross[left + " / " + right] = dict(counts)
    return {"teachers": readout, "pairs": cross}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("teacher", nargs="+")
    args = p.parse_args()
    raw = args.panel.read_bytes()
    panel = json.loads(raw)
    items = {}
    for row in panel["items"]:
        ident, slice_name = row["id"], row["category"]
        gold, = row["accepted"]
        if ident in items or not ((slice_name == "supported" and FORM.fullmatch(gold))
                                  or (slice_name == "withheld" and gold == "unknown")):
            raise ValueError("Unexpected panel schema, category or gold answer")
        items[ident] = (slice_name, gold)
    guesses, receipts = {}, {}
    for spec in args.teacher:
        name, path = spec.split("=", 1)
        if not name or name in guesses:
            raise ValueError("Teacher names must be unique and nonempty")
        guesses[name], receipts[name] = load_responses(Path(path), set(items))
    out = compare(items, guesses)
    out.update(panel_sha256=hashlib.sha256(raw).hexdigest(), response_sha256=receipts)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
