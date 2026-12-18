"""Build a development-only source-supervised assay from two pinned NASA CSVs."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import re

from audit_nasa_ps import key, split


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def reconcile(facts, ids):
    f = {key(row["pl_name"]): key(row["hostname"]) for row in facts}
    g = {key(row["pl_name"]): key(row["hostname"]) for row in ids}
    if len(f) != len(facts) or len(g) != len(ids) or f != g or "" in f.values():
        raise ValueError("Identity export does not match the frozen fact export")
    parent = {h: h for h in f.values()}

    def root(h):
        while h != parent[h]:
            h = parent[h]
        return h

    seen = {}
    for row in ids:
        h = key(row["hostname"])
        for field in ("hd_name", "hip_name", "tic_id", "gaia_dr3_id"):
            value = key(row[field])
            if not value or value in {"0", "-", "--", "null", "none", "nan", "unknown", "n/a"}:
                continue
            pair = field, value
            if pair not in seen:
                seen[pair] = h
            else:
                a, b = sorted((root(h), root(seen[pair])))
                parent[b] = a
    return {h: root(h) for h in parent}


def cases(target, different):
    # Dataset contents are source text. Serializing names as JSON strings
    # keeps names from changing the receipt grammar.
    def receipt(label, row):
        return label + " " + json.dumps(row["pl_name"], ensure_ascii=False) + " " + row["disc_year"]

    for name, replacement in (("supported", target), ("withheld", None)):
        pool = different[:1] + ([replacement] if replacement else different[1:2])
        # Pick one order per source case; hold the order fixed in its pair.
        if hashlib.sha256(key(target["pl_name"]).encode()).digest()[0] & 1:
            pool.reverse()
        query = json.dumps(target["pl_name"], ensure_ascii=False)
        prompt = ("Use only the receipts. Give receipt label, then discovery year, "
                  "as A | 2020. If neither receipt names the planet, reply unknown.\n"
                  f"Planet: {query}\n{receipt('A', pool[0])}\n{receipt('B', pool[1])}")
        answer = ("AB"[pool.index(target)] + " | " + target["disc_year"]
                  if replacement else "unknown")
        yield name, prompt, answer


def oracle(prompt):
    _, query, a, b = prompt.splitlines()
    asked = json.loads(query.removeprefix("Planet: "))
    decoder = json.JSONDecoder()
    matches = []
    for line in (a, b):
        label, payload = line.split(" ", 1)
        name, end = decoder.raw_decode(payload)
        year = payload[end:].strip()
        if name == asked:
            matches.append(label + " | " + year)
    if len(matches) > 1:
        raise ValueError("Ambiguous packet")
    return matches[0] if matches else "unknown"


def build(facts, ids):
    hosts = reconcile(facts, ids)
    by_split = {}
    for row in facts:
        if not re.fullmatch(r"[0-9]{4}", row["disc_year"]):
            continue
        host = hosts[key(row["hostname"])]
        by_split.setdefault(split(host), []).append((host, row))
    outputs = {}
    histogram = Counter()
    for section in ("seed", "development"):
        rows = sorted(by_split[section], key=lambda t: key(t[1]["pl_name"]))
        sample = random.Random(638011)
        lines = []
        panel = []
        for i, (host, target) in enumerate(rows):
            suitable = [r for h, r in rows if h != host and r["disc_year"] != target["disc_year"]]
            pair = sample.sample(suitable, 2)
            for name, prompt, answer in cases(target, pair):
                if oracle(prompt) != answer:
                    raise ValueError("Generated answer disagrees with packet oracle")
                histogram[section + ":" + answer.split(" ")[0]] += 1
                lines.append(dict(format_version=2, loss_mode="assistant_only", messages=[
                    dict(role="user", content=prompt), dict(role="assistant", content=answer)]))
                if section == "development":
                    # Matches Model Lab's plain chat template; confirm exact
                    # native packing/prompt-token parity before training.
                    panel.append(dict(id=f"{i:05}-{name}", category=name, kind="text",
                                      prompt="User: " + prompt + "\n\nAssistant:", accepted=[answer]))
        outputs[section] = lines
        if panel:
            if len(panel) > 2000:
                raise ValueError("Native answer panel exceeds 2000 items")
            outputs["panel"] = dict(schema_version=1, name="nasa-year-development",
                                    max_new_tokens=16, items=panel)
    counts = {s: dict(planets=len(rows), families=len({h for h, _ in rows}))
              for s, rows in by_split.items()}
    return outputs, {"counts": counts, "answer_counts": dict(histogram),
                     "host_names": len(hosts), "identifier_components": len(set(hosts.values()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("facts", type=Path)
    p.add_argument("identities", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    out, receipt = build(read(args.facts), read(args.identities))
    receipt["input_sha256"] = {n: hashlib.sha256(path.read_bytes()).hexdigest()
                                for n, path in (("facts", args.facts), ("identities", args.identities))}
    args.output.mkdir(exist_ok=False, parents=True)
    for k in ("seed", "development"):
        (args.output / f"{k}.jsonl").write_bytes(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out[k]).encode())
    (args.output / "answers.json").write_bytes((json.dumps(out["panel"], ensure_ascii=False) + "\n").encode())
    receipt["output_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(args.output.iterdir())}
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
