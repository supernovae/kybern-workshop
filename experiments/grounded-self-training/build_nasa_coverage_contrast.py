"""Generate a length-matched cross-host versus sibling NASA training contrast."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

from tokenizers import Tokenizer

from audit_nasa_ps import key, split
from build_nasa_assay import oracle, read, reconcile

PREFIX = ("Use only the receipts. Give receipt label, then discovery year, "
          "as A | 2020. If neither receipt names the planet, reply unknown.")


def dump(path, data):
    path.write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data).encode())


def build(facts, ids, tokenizer, common):
    domains = reconcile(facts, ids)
    rows = defaultdict(list)
    bins = defaultdict(list)
    for row in sorted(facts, key=lambda r: key(r["pl_name"])):
        host = domains[key(row["hostname"])]
        if split(host) != "seed" or not re.fullmatch(r"[0-9]{4}", row["disc_year"]):
            continue
        name = json.dumps(row["pl_name"], ensure_ascii=False)
        year = row["disc_year"]
        rows[host].append((name, year))
    rng = random.Random(147305)
    for host, planets in sorted(rows.items()):
        for name, year in planets:
            bins[year].append((host, name))
    for entries in bins.values():
        rng.shuffle(entries)

    @lru_cache(maxsize=65536)
    def length(s):
        return len(tokenizer.encode(s, add_special_tokens=False).ids)

    def prompt(q, a, b):
        return f"{PREFIX}\nPlanet: {q}\nA {a[0]} {a[1]}\nB {b[0]} {b[1]}"

    def signature(text, answer):
        s = "User: " + text + "\n\nAssistant:"
        n = length(s)
        return n, length(s + " " + answer) - n

    def matched(host, q, packet, slot, answer):
        text = prompt(q, *packet)
        sig = signature(text, answer)
        options = []
        for i, (name, year) in enumerate(packet):
            if i == slot:
                options.append([(host, name)])
                continue
            label = "AB"[i]
            row_len = length(f"\n{label} {name} {year}")
            choices = [(h, n) for h, n in bins[year] if h != host
                       and length(f"\n{label} {n} {year}") == row_len]
            options.append(choices[:20])
        for ((ha, a), (hb, b)) in itertools.product(*options):
            if ha == hb:
                continue
            ctrl = prompt(q, (a, packet[0][1]), (b, packet[1][1]))
            if signature(ctrl, answer) == sig:
                if oracle(ctrl) != answer or oracle(text) != answer:
                    raise ValueError("Oracle mismatch")
                return ctrl, text, sig

    def chat(text, answer):
        return dict(format_version=2, loss_mode="assistant_only", messages=[
            dict(role="user", content=text), dict(role="assistant", content=answer)])

    available = sorted(rows)
    rng.shuffle(available)
    targets = {(True, True): 50, (True, False): 50,
               (False, True): 50, (False, False): 50}
    accepted = Counter()
    pairs = []
    ledger = []
    for host in available:
        planets = rows[host]
        combos = list(itertools.combinations(planets, 2))
        rng.shuffle(combos)
        for a, b in combos:
            same = a[1] == b[1]
            others = [p for p in planets if p not in (a, b)]
            flag = (bool(others), same)
            if accepted[flag] >= targets[flag]:
                continue
            c = rng.choice(others) if others else None
            group = []
            for packet in ((a, b), (b, a)):
                for query in (a, b, c):
                    if query is None:
                        continue
                    slot = packet.index(query) if query in packet else -1
                    answer = f'{"AB"[slot]} | {query[1]}' if slot >= 0 else "unknown"
                    m = matched(host, query[0], packet, slot, answer)
                    if m:
                        group.append((chat(m[0], answer), chat(m[1], answer), m[2]))
            if len(group) == (6 if others else 4):
                pairs.extend(group)
                ledger.append(dict(host=host, same_year=same, absent=bool(others), examples=len(group)))
                accepted[flag] += 1
                break
    if min(accepted.values(), default=0) < 12 or len(accepted) != 4:
        raise ValueError(f"Insufficient overlap: {accepted}")
    # Keep arms exactly equal in examples, ordered supervised targets, and tokenizer length.
    indices = sorted(rng.sample(range(len(common)), len(pairs)))
    ctrl, cue = list(common), list(common)
    for i, (a, b, _) in zip(indices, pairs):
        ctrl[i], cue[i] = a, b
    return ctrl, cue, dict(groups=ledger, cells={str(f): n for f,n in sorted(accepted.items())},
                           replacements=len(indices), examples=len(common),
                           replacement_indices=indices,
                           replacement_lengths=[s for _,_,s in pairs])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("facts", "identities", "tokenizer", "common", "output"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    common = [json.loads(l) for l in a.common.read_text(encoding="utf-8").splitlines()]
    ctrl, treatment, receipt = build(read(a.facts), read(a.identities),
                                     Tokenizer.from_file(str(a.tokenizer)), common)
    a.output.mkdir()
    dump(a.output / "cross-host.jsonl", ctrl)
    dump(a.output / "sibling.jsonl", treatment)
    receipt["sha256"] = {n: hashlib.sha256(path.read_bytes()).hexdigest()
                         for n, path in [("facts",a.facts),("identities",a.identities),
                                         ("tokenizer",a.tokenizer),("common",a.common),
                                         ("cross_host",a.output/"cross-host.jsonl"),
                                         ("sibling",a.output/"sibling.jsonl")]}
    dump(a.output / "receipt.json", [receipt])
    print({k: receipt[k] for k in ("cells", "replacements", "examples", "sha256")})


if __name__ == "__main__":
    main()
