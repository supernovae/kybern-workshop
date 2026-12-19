"""Score frozen sibling panels. Resample entire hosts, not individual items."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


def score(panel, groups, receipt):
    if receipt["answers"]["name"] != panel["name"]:
        raise ValueError("Wrong panel")
    expected = {i["id"]: i for i in panel["items"]}
    rows = {r["id"]: r for r in receipt["answers"]["items"]}
    if len(rows) != len(receipt["answers"]["items"]) or rows.keys() != expected.keys():
        raise ValueError("Missing or duplicate evaluation row")
    if sorted(i for g in groups for i in g["item_ids"]) != sorted(expected):
        raise ValueError("Groups do not partition the panel")
    correct = {}
    for ident, r in rows.items():
        i = expected[ident]
        if r["accepted"] != i["accepted"] or r["category"] != i["category"]:
            raise ValueError("Changed answer key or stratum")
        correct[ident] = bool(r["correct"])
    strata = defaultdict(lambda: defaultdict(Counter))
    for g in groups:
        host = g["host"]
        ids = g["item_ids"]
        supported = [i for i in ids if expected[i]["category"] != "absent"]
        absent = [i for i in ids if expected[i]["category"] == "absent"]
        if len(supported) != 4 or len(absent) not in (0, 2):
            raise ValueError("Unexpected group shape")
        for t, item_ids in (("supported/items", supported), ("absent/items", absent)):
            if item_ids:
                strata[t][host].update(total=len(item_ids), right=sum(correct[i] for i in item_ids))
        year = "same-year" if g["same_year"] else "different-year"
        for t, item_ids in (("supported/all-four", supported), (year + "/all-four", supported),
                            ("absent/both-orders", absent), ("supported-and-absent/all-six", ids if absent else [])):
            if item_ids:
                strata[t][host].update(total=1, right=int(all(correct[i] for i in item_ids)))
    rng = random.Random(772136)
    out = {}
    for label, h in sorted(strata.items()):
        observed = list(h.values())
        n = len(observed)
        counts = sum(observed, Counter())
        draws = []
        for _ in range(2000):
            sample = rng.choices(observed, k=n)
            draws.append(sum(c["right"] for c in sample) / sum(c["total"] for c in sample))
        draws.sort()
        out[label] = dict(right=counts["right"], total=counts["total"], hosts=n,
                          host_bootstrap_95=[draws[49], draws[1949]])
    return {"step": receipt["identity"]["step"], "checkpoint_sha256": receipt["identity"]["checkpoint_sha256"],
            "tokens_seen": receipt["identity"]["tokens_seen"], "strata": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "groups", "receipt"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    inputs = (json.loads(path.read_text(encoding="utf-8")) for path in (a.panel, a.groups, a.receipt))
    print(json.dumps(score(*inputs), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
