"""Audit a frozen NASA PS CSV export; emits counts, not answer keys."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import unicodedata


FIELDS = ("discoverymethod", "disc_year", "disc_facility")
REQUIRED = {"pl_name", "hostname", "disc_refname", *FIELDS}


def key(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def split(host):
    x = int.from_bytes(hashlib.sha256(("ps-rsi-v1:" + host).encode()).digest()[:8], "big")
    k = x % 100
    return "seed" if k < 50 else "proposals" if k < 65 else "release" if k < 80 else "development" if k < 90 else "final"


def audit(raw):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if not rows.fieldnames or not REQUIRED.issubset(rows.fieldnames):
        raise ValueError("Missing expected NASA PS columns")
    planet = {}
    excluded = Counter()
    for row in rows:
        if None in row or any(row[f] is None for f in REQUIRED):
            raise ValueError("Malformed CSV row")
        p, h = key(row["pl_name"]), key(row["hostname"])
        if not p or not h or not row["disc_refname"].strip():
            excluded["missing_identity_or_reference"] += 1
            continue
        if p in planet:
            raise ValueError(f"Duplicate canonical planet in default rows: {p}")
        planet[p] = h, {f: key(row[f]) for f in FIELDS}
    frequency = {f: Counter() for f in FIELDS}
    for h, fields in planet.values():
        if split(h) == "seed":
            for f, v in fields.items():
                if v:
                    frequency[f][v] += 1
    out = {}
    for h, fields in planet.values():
        bucket = out.setdefault(split(h), {"planets": 0, "hosts": set(),
                                         "facts": Counter(), "missing": Counter(),
                                         "low_frequency_hosts": {f: set() for f in FIELDS}})
        bucket["planets"] += 1
        bucket["hosts"].add(h)
        for f, v in fields.items():
            if v:
                bucket["facts"][f] += 1
                if 1 <= frequency[f][v] <= 10:
                    bucket["low_frequency_hosts"][f].add(h)
            else:
                bucket["missing"][f] += 1
    for bucket in out.values():
        bucket["hosts"] = len(bucket["hosts"])
        bucket["low_frequency_hosts"] = {f: len(v) for f, v in bucket["low_frequency_hosts"].items()}
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), "exclusions": excluded,
            "identity_scope": "canonical hostname only; alias crosswalk not certified",
            "splits": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.csv.read_bytes()), indent=2, sort_keys=True))
