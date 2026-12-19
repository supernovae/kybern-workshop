"""Build development-only fictional receipt edits from the pinned NASA panel."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

source, output = map(Path, sys.argv[1:])
raw = source.read_bytes()
expected = "ccf019e445f066e08725ce16e29f32d156f2f50f66b9a112c343de529ff16c9d"
if hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError("not the pinned development panel")
base = json.loads(raw)
rows = []
oracle, fixed_ab, fixed_original = collections.Counter(), collections.Counter(), collections.Counter()
years = (2008, 2011, 2014, 2016, 2018, 2021, 2024)
for item in base["items"]:
    if item["category"] != "supported":
        continue
    match = re.fullmatch(r'(.*?\n)Planet: (.*?)\nA (.*?) ([0-9]{4})\nB (.*?) ([0-9]{4})(\n\nAssistant:)', item["prompt"], re.S)
    prefix, query, a, y_a, b, y_b, suffix = match.groups()
    q = json.loads(query)
    names, dates = [a, b], [y_a, y_b]
    select, = [i for i,n in enumerate(names) if json.loads(n) == q]
    original = f'{"AB"[select]} | {dates[select]}'
    assert item["accepted"] == [original]
    replacements = [str(y) for y in years if str(y) not in dates]
    i = int(item["id"].split("-")[0])
    for kind in ("identity_swap", "selected_year", "unselected_year"):
        pair_names, pair_dates = names.copy(), dates.copy()
        wanted = select
        if kind == "identity_swap":
            pair_names.reverse()
            wanted = 1 - select
        else:
            edit = select if kind == "selected_year" else 1 - select
            pair_dates[edit] = replacements[i % len(replacements)]
        # Independent string-match oracle on the serialized rows.
        prompt = f"{prefix}Planet: {query}\nA {pair_names[0]} {pair_dates[0]}\nB {pair_names[1]} {pair_dates[1]}{suffix}"
        found = [
            (m[1], m[3])
            for line in prompt.splitlines()
            if (m := re.fullmatch(r'([AB]) (".*") ([0-9]{4})', line))
            and json.loads(m[2]) == q
        ]
        actual, = [f"{label} | {year}" for label, year in found]
        answer = f'{"AB"[wanted]} | {pair_dates[wanted]}'
        assert actual == answer
        oracle[kind] += 1
        for k in range(2):
            fixed_ab[f"{kind}:always_{'AB'[k]}"] += int(k == wanted)
        fixed_original[kind] += int(original == answer)
        rows.append({**item, "id": f'{item["id"]}.{kind}', "category": kind,
                     "prompt": prompt, "accepted": [answer]})
if len(rows) != 1929 or len({r["id"] for r in rows}) != len(rows):
    raise ValueError("unexpected row coverage")
panel = {**base, "name": "nasa-year-fictional-receipt-edits-development", "items": rows}
encoded = (json.dumps(panel, ensure_ascii=False) + "\n").encode()
with output.open("xb") as f:
    f.write(encoded)
print(json.dumps({"input_sha256": expected, "output_sha256": hashlib.sha256(encoded).hexdigest(),
                  "per_variant_n": 643, "oracle_exact": dict(oracle),
                  "position_copy_exact": dict(fixed_ab),
                  "freeze_original_answer_exact": dict(fixed_original)}, indent=2, sort_keys=True))
