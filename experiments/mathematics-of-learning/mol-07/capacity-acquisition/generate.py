import json
from pathlib import Path

TRAIN = [
    "Can {name} accept one more unit?",
    "Is there room for one addition to {name}?",
    "Will one unit fit in {name}?",
    "May we place a single unit in {name}?",
    "Does {name} have space for one unit?",
    "Can one more unit go into {name}?",
    "Could {name} take another unit?",
    "Can we add one unit to {name}?",
    "Can {name} store one additional unit?",
    "Would {name} admit one more unit?",
    "Does one extra unit fit in {name}?",
    "Is a single new unit allowed into {name}?",
]
DEVELOPMENT = [
    "Can {name} accommodate a single additional unit?",
    "Is it possible to slot another unit into {name}?",
    "Could we leave one extra unit in {name}?",
    "Is there an opening for one unit at {name}?",
    "May a unit be inserted into {name}?",
    "Can we fit an extra unit at {name}?",
    "Would adding a unit to {name} be within capacity?",
    "Is {name} able to receive one additional unit?",
]

def panel(split, frames, prefixes, positives):
    for i, frame in enumerate(frames):
        for positive in positives:
            name = f"{prefixes[i % len(prefixes)]}{i:02d}"
            group = f"{split}-{i:02d}-{positive}"
            for count in (0, positive):
                yes = count > 0
                yield dict(kind="choice", id=f"{group}-{count}", group=group,
                           category=f"capacity-{split}-{positive}",
                           question=frame.format(name=name),
                           state=f'Inventory: {{"name":"{name}","unreserved_slots":{count}}}',
                           options=["yes", "no"],
                           target=[int(yes), int(not yes)])

out = Path("work/panels")
out.mkdir(parents=True, exist_ok=True)
for key, rows in (
    ("train", panel("train", TRAIN, ("bin", "rack", "bay"), (1, 2))),
    ("development", panel("development", DEVELOPMENT, ("case", "cart", "tray"), (1, 2, 3, 7))),
):
    (out / f"{key}.decisions.jsonl").write_text("".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    ), encoding="utf-8")
