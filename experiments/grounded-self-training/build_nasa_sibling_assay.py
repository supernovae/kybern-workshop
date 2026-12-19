"""Build a frozen NASA development assay with two same-host receipts.

Enumerate unordered planet pairs, query both siblings in both receipt orders,
and query one absent sibling where available. Score by independent host family.
"""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re

from audit_nasa_ps import key, split
from build_nasa_assay import oracle, read, reconcile


def build(facts, identities):
    hosts = reconcile(facts, identities)
    by_host = defaultdict(list)
    for row in facts:
        host = hosts[key(row["hostname"])]
        if split(host) == "development" and re.fullmatch(r"[0-9]{4}", row["disc_year"]):
            by_host[host].append(row)
    panel, groups = [], []
    prefix = ("Use only the receipts. Give receipt label, then discovery year, "
              "as A | 2020. If neither receipt names the planet, reply unknown.")
    for host, rows in sorted(by_host.items()):
        rows.sort(key=lambda r: key(r["pl_name"]))
        for first, second in itertools.combinations(rows, 2):
            group = str(len(groups))
            same = first["disc_year"] == second["disc_year"]
            absent = next((row for row in rows if row is not first and row is not second), None)
            ids = []
            for order, pair in enumerate(((first, second), (second, first))):
                receipts = "\n".join(f'{label} {json.dumps(row["pl_name"], ensure_ascii=False)} {row["disc_year"]}'
                                     for label, row in zip("AB", pair))
                for slot, row in enumerate((first, second, absent)):
                    if row is None:
                        continue
                    prompt = f'{prefix}\nPlanet: {json.dumps(row["pl_name"], ensure_ascii=False)}\n{receipts}'
                    answer = f'{"AB"[pair.index(row)]} | {row["disc_year"]}' if slot < 2 else "unknown"
                    if oracle(prompt) != answer:
                        raise ValueError("Oracle disagreement")
                    ident = f"{group}-{order}-{slot}"
                    ids.append(ident)
                    panel.append(dict(id=ident, kind="text",
                                      category="absent" if slot == 2 else ("same-year" if same else "different-year"),
                                      prompt="User: " + prompt + "\n\nAssistant:", accepted=[answer]))
            groups.append(dict(id=group, host=host, same_year=same, item_ids=ids))
    if not 0 < len(panel) <= 2000:
        raise ValueError("Unexpected panel size")
    return dict(schema_version=1, name="nasa-year-development-siblings",
                max_new_tokens=16, items=panel), groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("facts", "identities", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    panel, groups = build(read(args.facts), read(args.identities))
    args.output.mkdir(parents=True)
    for name, value in (("answers.json", panel), ("groups.json", groups)):
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"items": Counter(i["category"] for i in panel["items"]),
                      "groups": len(groups), "hosts": len({g["host"] for g in groups}),
                      "absent_hosts": len({g["host"] for g in groups if len(g["item_ids"]) == 6})},
                     sort_keys=True))


if __name__ == "__main__":
    main()
