"""Build a paired wording intervention from the frozen capacity fixture."""
import copy, itertools, json, runpy
from pathlib import Path
from tokenizers import Tokenizer

def encode_json(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))

def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(encode_json(r) + "\n" for r in rows), encoding="utf-8")

g = runpy.run_path(str(Path(__file__).with_name("generate.py")))
p = Path("work/panels")
rows = load_rows(p/"train.decisions.jsonl")
dev = load_rows(p/"development.decisions.jsonl")
tokenizer = Tokenizer.from_file("work/tokenizer/tokenizer.json")
seen = [r["question"] for r in rows+dev]
def length(row, question, options):
    payload = dict(kind=row["kind"], state=row["state"], question=question, options=options)
    return len(tokenizer.encode(encode_json(payload)).ids)

drafts = [f"{modal} {{name}} {verb} {quantifier} unit?" for modal,verb,quantifier in itertools.product(
    ("Can","Could","May","Will","Would"), ("accept","take","receive","fit","hold","store"),
    ("another","one more","a single","one extra","one new","one additional"))]
replacement = copy.deepcopy(rows)
chosen_templates = set()
for k in range(len(g["TRAIN"])):
    positive = 1 if k % 2 == 0 else 2
    ix = [i for i,r in enumerate(rows) if r["group"] == f"train-{k:02d}-{positive}"]
    assert len(ix) == 2
    name = json.loads(rows[ix[0]]["state"].split(": ",1)[1])["name"]
    choices = (dict(A="yes",B="no"),dict(A="no",B="yes"))
    for draft in drafts:
        q = draft.format(name=name)
        if draft in chosen_templates or draft in (*g["TRAIN"], *g["DEVELOPMENT"]) or q in seen:
            continue
        if all(length(rows[i],q,o)==length(rows[i],rows[i]["question"],o) for i in ix for o in choices):
            for i in ix:
                replacement[i]["question"] = q
            chosen_templates.add(draft)
            break
    else:
        raise ValueError(f"no same-length variant for source family {k}")
assert len(chosen_templates)==12
# Additional wordings and object names are neither trained nor used to tune.
confirm = [
    "If I add one unit to {name}, will it fit?",
    "Could a further unit be stored in {name}?",
    "Can a unit still be put inside {name}?",
    "If we add another unit, can {name} hold it?",
    "Is {name} open to a one-unit addition?",
    "Can we assign one extra unit to {name}?",
    "Is one unit within the space remaining in {name}?",
    "If one unit arrives, can it go in {name}?",
]
confirmation = list(g["panel"]("confirmation", confirm, ("pod","slot","box"), (1,2,3,7)))
assert not {r["question"] for r in rows+replacement+dev} & {r["question"] for r in confirmation}
save(p/"repetition.decisions.jsonl", rows)
save(p/"coverage.decisions.jsonl", replacement)
save(p/"confirmation.decisions.jsonl", confirmation)
print(json.dumps({"rows":len(rows),"changed_rows":sum(a!=b for a,b in zip(rows,replacement)),
                  "unique_questions":[len({r["question"] for r in panel}) for panel in (rows,replacement)]}))
