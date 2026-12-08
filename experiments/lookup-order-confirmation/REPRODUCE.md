# Reproduce the lookup order confirmation

Run from this recipe directory on Linux (or WSL). Use Model Lab at
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`, CPython 3.14 and
`tokenizers==0.22.2`. Set `PY` to the Python executable in an activated
Model Lab environment, and `PROFILE` to its verified local ROCm/BF16
runtime profile. The original hardware is one Radeon RX 7900 XTX; other
runtimes can test portability but are not a bitwise replay. No ensemble
trainer, accelerator dependency, or external checkpoint is required.

~~~sh
: "${PY:=python}"
: "${PROFILE:?Set PROFILE to a verified native ROCm runtime profile}"
export KLAB_WORK_DIR="$PWD/work/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
mkdir -p work/inputs work/audit work/scores
git -c core.autocrlf=false init work/cpython
git -C work/cpython fetch --depth=1 https://github.com/python/cpython.git \
  df793163d5821791d4e7caf88885a2c11a107986
git -C work/cpython -c core.autocrlf=false checkout --detach FETCH_HEAD
~~~

## Build the original task rows and tokenizer inputs

The task generator evaluates symbolic bindings directly; it does not
execute training text. Its original row order and tuning-independent
validation sampler reproduce source bytes exactly. The tokenizer's
historical training source is **separate**: typed synthetic iterator
primers and 44 pinned CPython source documents. The supplied tokenizer
and manifest are verified against that source; tokenizer validation
text is provenance plumbing, not fit data.

~~~sh
"$PY" - <<'PY'
from pathlib import Path
import hashlib,json,random
from klab.data.packing import epoch_order

out=Path("work/inputs")
out.mkdir(parents=True,exist_ok=True)
def friendly(fam,names,values,k):
    if fam=="binding":
        ops=[f"{name} = {value!r}" for name,value in zip(names,values,strict=True)]
        query=names[k]
    else:
        ops=[f"{names[0]} = {values!r}"]
        query=f"{names[0]}[{k}]"
    return "\n".join(">>> "+s for s in ops+[query]),repr(values[k])
def row(prompt,answer):
    return json.dumps(dict(format_version=2,loss_mode="assistant_only",
        messages=[dict(role="user",content=prompt),dict(role="assistant",content=answer)]))+"\n"
name_sets={"binding":[("a","b","c","d"),("p","q","r","s"),("j","k","m","n"),("w","x","y","z")],
           "index":[(x,) for x in ("data","values","entries","items")]}
def label(i,o):return "abcdefgh"[i]+"_"+"mnpqrstw"[(i+o)%8]
n=65536
rng=random.Random(43+270113)
offset_rng=random.Random(43+397127)
indices=epoch_order(n,43,0).tolist()
data=[None]*n
for start in range(0,n,8):
    fam=rng.choice(list(name_sets))
    names=rng.choice(name_sets[fam])
    k=rng.randrange(4)
    off=offset_rng.choice([0,1,2,3,4,5])
    ranks=list(range(8));rng.shuffle(ranks)
    delta=rng.sample(range(8),4)
    off_seq=[off]+[offset_rng.randrange(6) for _ in range(3)]
    off_seq[k],off_seq[0]=off_seq[0],off_seq[k]
    members=list(range(8));rng.shuffle(members)
    for j,x in enumerate(members):
        values=[label(ranks[(x+delta[p])%8],off_seq[p]) for p in range(4)]
        data[indices[start+j]]=row(*friendly(fam,names,values,k))
assert all(data)
train=out/"train.jsonl";train.write_text("".join(data),encoding="utf-8")

# Replay the archived validation sampler including its RNG consumption before validation.
rng=random.Random(63041)
vocab="red blue green one two cat dog sun moon day night tree star bird gold rain hill rock wind snow".split()
names=[("a","b","c","d","data"),("x","y","u","v","values"),("p","q","r","s","items"),("j","k","m","n","entries")]
seen=set()
def draw(i):
    fam=("binding","index")[i%2]
    while True:
        values=rng.sample(vocab,4)
        ns=rng.choice(names)
        p,a=friendly(fam,ns[:4] if fam=="binding" else ns[-1:],values,rng.randrange(4))
        if p not in seen:
            seen.add(p)
            return p,a
prefix=[draw(i) for i in range(9600)]
rng.shuffle(prefix)
validation=out/"validation.jsonl"
validation.write_text("".join(row(*draw(i)) for i in range(512)),encoding="utf-8")

expected={"train.jsonl":"f688f6142c5496e1c23d89660c083f02ffc1cf17b1ea112c413f9bf79a8d2a0a",
          "validation.jsonl":"b7710934a15427c85b35a7a8000a138beb27624333a84e6a62b327fe3fafec98"}
for name,digest in expected.items():
    observed=hashlib.sha256(out.joinpath(name).read_bytes()).hexdigest()
    if observed!=digest: raise ValueError(f"{name}: expected {digest}, got {observed}")
    print(digest,name)
companion = out / "tokenizer-validation.jsonl"
with validation.open() as source, companion.open("w", encoding="utf-8") as dest:
    for line in source:
        user, assistant = json.loads(line)["messages"]
        text = user["content"] + "\nResult: " + assistant["content"]
        dest.write(json.dumps({"text": text}) + "\n")
assert hashlib.sha256(companion.read_bytes()).hexdigest() == (
    "bb47d9fa6859e93118d74d11b12f25db942012118bcfdd8966ed619884be1559"
)
PY
"$PY" - work/cpython <<'PY'
"""Typed iterator primers. Composition probes never enter these training rows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from pathlib import Path
import hashlib, json, sys

from klab.canonical import domain_digest

_ANCHOR_ROOT = (
    "https://github.com/python/cpython/blob/df793163d5821791d4e7caf88885a2c11a107986"
)
_RULES = {
    "identity": (
        (
            "Two references to the same iterator share its position. "
            "Creating a new iterator from the same list gives it a separate position."
        ),
        f"{_ANCHOR_ROOT}/Doc/library/stdtypes.rst#L886-L935",
    ),
    "zip-output": (
        "Plain zip is lazy and emits complete tuples until an input is exhausted.",
        f"{_ANCHOR_ROOT}/Doc/library/functions.rst#L2134-L2166",
    ),
}


# A fixed menu of naturally worded layouts, all with identical fields. Training
# admits a case only at equal encoded length; no masked or supervised filler.
_PROSE = (
    ("Running step {i} means {code}.", "In step {i}, {code} gives {result}."),
    ("Step {i} runs {code}.", "Step {i} runs {code} and observes {result}."),
    ("Step {i} runs {code}.", "Step {i} runs {code}; it observes {result}."),
    ("Step {i} executes {code}.", "Step {i} executes {code}. It observes {result}."),
    ("Run {code} in step {i}.", "Step {i} runs {code} and returns {result}."),
    ("Step {i} runs {code}.", "Step {i} runs {code}. The observation is {result}."),
)
_TRACE = (
    ("Step {i}: {code}", "Step {i}: {code}\nObserved: {result}"),
    ("Step {i}: {code}", "Step {i}: {code}; observed: {result}"),
    ("Step {i}: {code}", "Step {i}: {code}\nObserved value: {result}"),
    ("Step {i} | {code}", "Step {i} | {code} => {result}"),
    ("Step {i}: {code}", "Step {i}: {code}\nResult: {result}"),
)


@dataclass(frozen=True)
class Step:
    code: str
    observed: str | None = None


@dataclass(frozen=True)
class IteratorLesson:
    id: str
    family: str
    transition: tuple
    anchor: str
    rule: str
    steps: tuple[Step, ...]

    def receipt(self) -> dict:
        """Keep the semantic evidence as the single source for both renders."""
        return asdict(self)

    def render_variants(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        def render(layout):
            return "\n".join(
                [
                    self.rule,
                    *[
                        layout[s.observed is not None].format(
                            i=i, code=s.code, result=s.observed
                        )
                        for i, s in enumerate(self.steps, 1)
                    ],
                ]
            )

        return tuple(map(render, _PROSE)), tuple(map(render, _TRACE))

    def render(self) -> tuple[str, str]:
        prose, trace = self.render_variants()
        return prose[0], trace[0]


def _case(family: str, transition: tuple, steps: list[Step]) -> IteratorLesson:
    rule, anchor = _RULES[family]
    key = domain_digest("python-iterator-lesson-v1", (family, transition))
    return IteratorLesson(key, family, transition, anchor, rule, tuple(steps))


def _identity(
    mode: str, read_order: tuple[str, ...], values: list[int]
) -> IteratorLesson:
    size = len(values)
    setup = {"assign": "b = a", "iterator": "b = iter(a)", "fresh": "b = iter(data)"}
    same = mode != "fresh"
    steps = [
        Step(f"data = {values!r}"),
        Step("a = iter(data)"),
        Step(setup[mode]),
        Step("a is b", repr(same)),
    ]
    # Independent of CPython's iterator execution: cursor indices model the answer.
    loc = {"a": 0, "b": 0}
    labels = []
    for target in read_order:
        owner = "a" if same else target
        current = loc[owner]
        labels.append(current < size)
        steps.append(
            Step(
                f"next({target}, None)",
                repr(values[current] if current < size else None),
            )
        )
        loc[owner] = min(size, current + 1)
    remaining_a = values[loc["a"] :]
    remaining_b = [] if same else values[loc["b"] :]
    steps.extend(
        [Step("list(a)", repr(remaining_a)), Step("list(b)", repr(remaining_b))]
    )
    # Exclude literal values from identity. A positive residual length is observable.
    return _case(
        "identity",
        (mode, read_order, tuple(labels), len(remaining_a), len(remaining_b)),
        steps,
    )


def _zip_output(left: list[int], right: list[int], pulls: int) -> IteratorLesson:
    complete = min(len(left), len(right))
    steps = [
        Step(f"a = iter({left!r})"),
        Step(f"b = iter({right!r})"),
        Step("z = zip(a, b)"),
    ]
    for i in range(pulls):
        item = (left[i], right[i]) if i < complete else None
        steps.append(Step("next(z, None)", repr(item)))
    remaining = [(left[i], right[i]) for i in range(pulls, complete)]
    steps.append(Step("list(z)", repr(remaining)))
    # Only complete zip output is observable here; never inspect a or b after zip.
    relation = (len(left) > len(right)) - (len(left) < len(right))
    return _case("zip-output", (relation, complete, pulls), steps)


def build_primers(seed: int = 41) -> tuple[IteratorLesson, ...]:
    """Deterministically enumerate distinct transitions without literal churn."""
    rng = Random(seed)
    rows = {}
    for mode, n, size in product(
        ("assign", "iterator", "fresh"), range(2, 5), range(1, 5)
    ):
        for read_order in product(("a", "b"), repeat=n):
            if set(read_order) != {"a", "b"}:
                continue
            case = _identity(mode, read_order, rng.sample(range(10, 80), size))
            rows.setdefault(case.id, case)
    for left, right in product(range(6), repeat=2):
        for pulls in range(min(left, right) + 2):
            case = _zip_output(
                rng.sample(range(10, 80), left),
                rng.sample(range(10, 80), right),
                pulls,
            )
            rows.setdefault(case.id, case)
    return tuple(rows.values())



fit=Path("work/inputs/tokenizer-fit.jsonl")
ordinary=Path(sys.argv[1])
manifest=json.loads(Path("assets/tokenizer-fit-sources.json").read_text())
with fit.open("w",encoding="utf-8") as f:
    for primer in build_primers():
        prose,trace=primer.render_variants()
        for document in (*prose,*trace,trace[0]):
            f.write(json.dumps({"text":document},separators=(",",":"),ensure_ascii=False)+"\n")
    for item in manifest["files"]:
        p=ordinary/item["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"CPython source mismatch: {item['path']}")
        f.write(json.dumps({"text":p.read_text(encoding="utf-8")},separators=(",",":"),ensure_ascii=False)+"\n")
digest=hashlib.sha256(fit.read_bytes()).hexdigest()
if digest!="8eef95ae323ddf9c8a28d7a7c141d9e31d122c04e7785253c2ff7ae685ba82c1":
    raise ValueError(f"Historical tokenizer fit hash mismatch: {digest}")
print(digest)
PY
klab data prepare run.yaml | tee work/prepare.log
~~~

The active confirmation uses the supplied tokenizer. An independent
refit from the fresh public build also reproduced the tokenizer and its
manifest byte-for-byte. To check it without touching the training assets:

~~~sh
"$PY" - <<'PYTHON'
import json
from pathlib import Path
import yaml

origin = yaml.safe_load(Path("run.yaml").read_text())["tokenizer"]["origin"]
refit = {
    "schema_version": 1, "vocab_size": 1024, "min_frequency": 1,
    "max_documents": 5000, "output_dir": "work/tokenizer-refit",
    "dataset": origin["dataset"],
}
Path("work/refit-config.json").write_text(json.dumps(refit, indent=2) + "\n")
PYTHON
# Runtime paths in Lab configs are relative to the config file. Keep the refit
# config beside run.yaml when invoking klab; write all products under work/.
cp work/refit-config.json tokenizer-refit.local.json
klab tokenizer train tokenizer-refit.local.json --workers 1
cmp assets/tokenizer.json work/tokenizer-refit/tokenizer.json
cmp assets/tokenizer_manifest.json work/tokenizer-refit/tokenizer_manifest.json
~~~

## Derive the independent controls and audit the accepted batches

Run the following block in the same shell. Donors save an initialized
checkpoint at update 0; discard the one training update in each donor.
Promotion at update 0 replaces parameters but does not inherit optimizer
state or steps. Verify the paired step-zero tensor files match their
donor and that all four donors differ. The two row orders change both
batch membership and chronology; this experiment does not separate them.

The diagnostic snippets below are study readouts at a pinned native
boundary. They do not reimplement packing, loading, stepping or scoring.
The batch identity includes ordered input IDs, supervised target IDs
(including ignored positions), and the position mask. Hash the data sent
to the engine, not a manifest claiming which rows should have been read.

~~~sh
for seed in 101 103 107 109 113 127; do
  klab config derive run.yaml --set "seed=$seed" --output "run-$seed.yaml"
done
cat >work/expected_batches.py <<'PY'
from pathlib import Path
import hashlib,json,sys
import numpy as np
from klab.data.packing import TokenBlockDataset,epoch_order

seed=int(sys.argv[1])
steps=int(sys.argv[2])
prep=Path(Path("work/prepare.log").read_text().splitlines()[-1])
idx=np.load(prep/"train.npy")
mask=np.load(prep/"train_supervision.npy")
for file,sha in {"train.npy":"8cb1497ac81422ba92924b2ad4e07776dfb4802a2eacd3faba2035f24a4a3549",
                 "train_supervision.npy":"b230de359ee31d18e9604dca6bbb11f19c8963edfebafebc6f676bf56b304716",
                 "validation.npy":"83b4ba662ff8d18856e68d297510d68a660109e241b07d49bf01437143283290",
                 "validation_supervision.npy":"2851b8a35707465603ecee3253dbf2fe0a2188e3bd91cffe7430e04f7789ee2f"}.items():
    assert hashlib.sha256((prep/file).read_bytes()).hexdigest()==sha,file
ds=TokenBlockDataset(idx,64,supervision=mask)
assert len(ds)==65536
orders=[epoch_order(len(ds),seed,e).tolist() for e in range(2)]
assert all(len(set(o))==65536 for o in orders)
seq=sum(orders,[])
for s in range(steps):
    blocks=[ds.numpy_microblock(i) for i in seq[32*s:32*(s+1)]]
    x=np.stack([r[0] for r in blocks]).astype("<i8")
    y=np.stack([r[1] for r in blocks]).astype("<i8")
    assert np.count_nonzero(y!=-100)==192
    d=hashlib.sha256(x.tobytes()+y.tobytes()+(x!=0).astype("u1").tobytes())
    print(json.dumps([s+1,192,d.hexdigest()]))
PY
cat >work/observe_update.py <<'PY'
"""Observe accepted batch bytes at the native optimizer boundary; never change an update."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from klab.engines.pytorch import PyTorchEngine
from klab.cli.entry import main

train = PyTorchEngine.train_update
path=Path(os.environ["MOL_BATCH_TRACE"])
with path.open("x",encoding="utf-8") as audit:
    def audited(self, microbatches, step, valid_targets):
        assert len(microbatches)==1
        mb=microbatches[0]
        assert mb.inputs.shape==mb.targets.shape==(32,64)
        assert mb.loss_weights is None and mb.decision_targets is None
        assert mb.position_mask is not None
        digest=hashlib.sha256()
        for array,dtype in [(mb.inputs,"<i8"),(mb.targets,"<i8"),(mb.position_mask,"u1")]:
            digest.update(np.ascontiguousarray(array,dtype=dtype).tobytes())
        result=train(self,microbatches,step,valid_targets)
        if result.outcome=="APPLIED":
            assert valid_targets==result.committed_targets==192
            audit.write(json.dumps([step,valid_targets,digest.hexdigest()])+"\n")
        return result
    PyTorchEngine.train_update=audited
    try:
        main()
    finally:
        PyTorchEngine.train_update=train
PY
for order in 113 127; do
  "$PY" work/expected_batches.py "$order" 4096 >"work/audit/order-$order.expected.ndjson"
done
for init in 101 103 107 109; do
  klab train "run-$init.yaml" --require-prepared --run-id "confirm-init-$init" \
    --runtime-profile "$PROFILE" --stop-after-step 1
  for cp in work/runs/"confirm-init-$init"/checkpoints/step_00000000_gen_*; do
    klab checkpoint verify "$cp" --json
    sha256sum "$cp"/weights-*.safetensors
  done
done
for cell in 101-113 101-127 103-127 103-113 107-113 107-127 109-127 109-113 replay-101-113; do
  key=${cell#replay-}
  init=${key%-*}
  order=${key#*-}
  for cp in work/runs/"confirm-init-$init"/checkpoints/step_00000000_gen_*; do
    MOL_BATCH_TRACE="$PWD/work/audit/$cell.ndjson" "$PY" work/observe_update.py train \
      "run-$order.yaml" --require-prepared --run-id "confirm-$cell" \
      --runtime-profile "$PROFILE" --promote "$cp"
    cmp "$cp/weights-00001.safetensors" \
      work/runs/"confirm-$cell"/checkpoints/step_00000000_gen_*/weights-00001.safetensors
  done
  cmp "work/audit/$cell.ndjson" "work/audit/order-$order.expected.ndjson"
done
~~~

## Replay the frozen panels

~~~sh
for cell in 101-113 101-127 103-127 103-113 107-113 107-127 109-127 109-113 replay-101-113; do
  for cp in "$PWD"/work/runs/"confirm-$cell"/checkpoints/step_*_gen_*; do
    name=${cp##*/}
    klab eval "confirm-$cell" --runs-dir "$PWD/work/runs" --checkpoint "$cp" \
      --backend cpu --answers assets/answers.json >"work/scores/$cell-$name-exact.json"
    if [ "${name#step_00004096_}" != "$name" ]; then
      klab eval "confirm-$cell" --runs-dir "$PWD/work/runs" --checkpoint "$cp" \
        --backend cpu --ranking assets/foils.ranking.json >"work/scores/$cell-$name-foils.json"
    fi
  done
done
~~~

For each score file, join answer items by ID to `assets/pairs.json` and
credit a pair only when both bits are correct. `shared` denotes familiar
combinations. Do not drop missing items, infer pair score from aggregate
accuracy, or treat checkpoints as independent replicates.
