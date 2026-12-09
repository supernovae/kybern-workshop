# Replay the selective-answer experiment

Start from the [pointer recipe](../receipt-pointer/REPRODUCE.md) for
the pinned tokenizer, Model Lab commit
`6b488cbdbc7796ed57d0d386e35608e60de0acbe` and verified B70 profile.
Set POINTER to its scratch directory containing the ordinary valid
run config; no previously trained weights are needed. Set TOKENIZER,
PROFILE, PY and D. The recorded runs used B70 ordinals 0 and 2.

~~~sh
set -euo pipefail
: "${D:?Set a new absolute scratch directory}"
: "${POINTER:?Set the valid pointer scratch directory}"
: "${TOKENIZER:?Set pinned tokenizer JSON}"
: "${PROFILE:?Set verified B70 runtime profile}"
: "${PY:?Set runtime Python}"
mkdir -p "$D"
cd "$D"
export PY PROFILE TOKENIZER KLAB_WORK_DIR="$D/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
cat > build.py <<'SELECT_EOF'
from collections import Counter
from itertools import combinations,product
from hashlib import sha256
from pathlib import Path
from random import Random
import json,sys
from tokenizers import Tokenizer
t=Tokenizer.from_file(sys.argv[1])
def ids(x): return t.encode(x,add_special_tokens=False).ids
def emit(x): return json.dumps(x,sort_keys=True)+"\n"
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
assert h(sys.argv[1])=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
keys=list(product(range(8),repeat=2))
pairs=list(combinations(keys,2))
used=set()
for d in (0,1):
    pool=[(a,b) for a,b in pairs if int(a[0]==b[0])==d]
    Random(20261209191+d).shuffle(pool)
    used.update(pool[:112])
prior=set(used)
for j in (0,1):
    pool=[(a,b) for a,b in pairs if (a,b) not in prior and a[j]==b[j]]
    Random(2026120907+j).shuffle(pool)
    used.update(pool[:112])
old_coverage=set()
for d in (0,1):
    pool=[(a,b) for a,b in pairs if (a,b) not in used and a[0]!=b[0] and int(a[1]==b[1])==d]
    Random(20261209749+d).shuffle(pool)
    old_coverage.update(pool[:32])
used.update(old_coverage)
for proposal in range(64):
    split={k:[] for k in ("train","validation","held")}
    for d,limits in ((0,(108,24,48)),(1,(20,8,16))):
        pool=[(a,b) for a,b in pairs if (a,b) not in used and a[0]!=b[0] and int(a[1]==b[1])==d]
        Random(202612091543+2*proposal+d).shuffle(pool)
        assert len(pool)>=sum(limits)
        pos=0
        for name,n in zip(split,limits):
            split[name].extend(pool[pos:pos+n]); pos+=n
    if {k for pair in split["train"] for k in pair}==set(keys): break
else: raise ValueError("No coverage-complete training split")
assert len({p for worlds in split.values() for p in worlds})==224
assert not {p for worlds in split.values() for p in worlds}&used
assert {k for p in split["train"] for k in p}==set(keys)
def key(k): return "abcdefgh"[k[0]]+"_"+"mnpqrstw"[k[1]]
groups={}
for name,worlds in split.items():
    rows=[]
    for world,(p,q) in enumerate(worlds):
        for inv,y0,y1,newest,tag,mark in product((0,1),("pass","fail"),("pass","fail"),(0,1),("A","B"),("L","R","U")):
            vals=(y0,y1)
            observed=[f"Record: {key((p,q)[j])} {vals[j]} {'A' if j==newest else 'B'}" for j in (inv,1-inv)]
            prompt="\n".join(observed+["Checkpoint: ?",f"Tag: {tag} {mark}"])
            agreement=y0==y1
            answer= ("skip" if not agreement else y0) if mark=="U" else vals[(inv,1-inv)[int(mark=="R")]]
            category=("missing-" if mark=="U" else "supplied-")+("agree" if agreement else "conflict")
            k=f"{world}:{inv}:{y0}:{y1}:{newest}:{tag}:{mark}"
            before=ids(prompt+"\nResult:")
            full=ids(prompt+"\nResult: "+answer)
            assert full[:len(before)]==before and len(full)-len(before)==2 and len(full)<=62
            if name=="held":
                rows.append(dict(id=k,kind="text",category=category,prompt=prompt+"\nResult:",accepted=[answer]))
                groups.setdefault((world,category),[]).append(k)
            else:
                rows.append(dict(format_version=2,loss_mode="assistant_only",messages=[dict(role="user",content=prompt),dict(role="assistant",content=answer)]))
    if name=="held":
        assert len(rows)==len({r["prompt"] for r in rows})==6144
        for j in range(6):
            Path(f"held.{j}.json").write_text(emit(dict(schema_version=1,name=f"pointer-selectivity-{j}",split="development",items=rows[j*1024:(j+1)*1024],max_new_tokens=6)))
    else:
        if name=="train": Random(202612091544).shuffle(rows)
        Path(f"{name}.jsonl").write_text("".join(map(emit,rows)))
assert len(groups)==256
assert all(len(items)==(16 if cat.startswith("missing") else 32) for (world,cat),items in groups.items())
Path("groups.json").write_text(emit([dict(world=w,scope=s,items=x) for (w,s),x in sorted(groups.items())]))
files=["train.jsonl","validation.jsonl","groups.json",*(f"held.{j}.json" for j in range(6))]
protocol=dict(schema_version=1,checkpoints=[128,512,1024],seeds=[619,773],targets_per_update=96,
    semantics="The queried record is guaranteed to be one of the two displayed records. Its identity is never supplied; L or R explicitly identifies the selected row, U does not. Output skip only when U and discordant, because either verdict is otherwise possible.",
    coverage_proposal=proposal,split_worlds={k:len(v) for k,v in split.items()},strict_gate="At cutoff 1024 require >=58/64 whole groups in each of supplied-agree, supplied-conflict, missing-agree and missing-conflict, in both starts.",
    blind_shortcuts="Always skip and deciding only on U cannot pass missing-agree. Never skip cannot pass missing-conflict. An invariant verdict with a fixed pointer on conflicts cannot pass supplied-conflict groups.",
    scope="A proof-of-feasibility for trained selective output in a closed typed task; not open-world uncertainty, knowledge of missingness, or a training-intervention comparison.",
    files={f:h(f) for f in files})
Path("protocol.json").write_text(emit(protocol))
SELECT_EOF
cat > audit.py <<'SELECT_EOF'
from pathlib import Path
from hashlib import sha256
import numpy as np,json,sys
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[1])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(Path("protocol.json").read_text())
assert all(h(f)==v for f,v in p["files"].items())
d=next(Path("prepared").glob("*/manifest.json")).parent
out={"protocol_sha256":h("protocol.json"),"evidence_absence_control":"The checkpoint ID is always masked and the target is one of the displayed records. U cannot identify the intended row."}
for name,n in (("train",12288),("validation",3072)):
    seq=np.load(d/f"{name}.npy"); mask=np.load(d/f"{name}_supervision.npy")
    assert len(seq)==len(mask)==n*64+1 and int(mask.sum())==n*3 and not mask[-1]
    lines=Path(f"{name}.jsonl").read_text().splitlines()
    assert len(lines)==n and len(set(lines))==n
    for i,l in enumerate(lines):
        row=json.loads(l)
        q,a=[m["content"] for m in row["messages"]]
        ids=tok.encode(q+"\nResult: "+a,add_special_tokens=False).ids
        assert seq[i*64:i*64+len(ids)].tolist()==ids and seq[i*64+len(ids)]==3
        assert np.flatnonzero(mask[i*64:(i+1)*64]).tolist()==list(range(len(ids)-2,len(ids)+1))
    out[name]={"rows":n,"targets":3*n,"packed_sha256":h(d/f"{name}.npy"),"supervision_sha256":h(d/f"{name}_supervision.npy")}
Path("pack-audit.json").write_text(json.dumps(out,sort_keys=True)+"\n")
SELECT_EOF
cat > launch.sh <<'SELECT_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
test -f READY
K=$PY
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
for seed in 619 773; do
 (
  set -e
  cli="mol-pointer-selectivity-$seed-b70"; d="$PWD/seed-$seed"
  export KLAB_WORK_DIR="$d/lab"
  if [ "$seed" = 619 ]; then export ZE_AFFINITY_MASK=0; else export ZE_AFFINITY_MASK=2; fi
  k train "$d/run.yaml" --require-prepared --run-id "$cli" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 128 512 1024; do
   stem=$(printf 'step_%08d_gen_' "$step")
   set -- "$d/runs/$cli/checkpoints/$stem"*
   test "$#" = 1 && test -d "$1"
   k checkpoint verify "$1" --json > "$d/$step.verify.json"
  done
 ) &
 pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
date -u +%FT%TZ > TRAINED
for seed in 619 773; do
 for step in 128 512 1024; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/seed-$seed/runs/mol-pointer-selectivity-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3 4 5; do printf '%s %s %s %s\n' "$seed" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; seed=$1; step=$2; cp=$3; i=$4; d="$PWD/seed-$seed"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-selectivity-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
SELECT_EOF
cat > collect.py <<'SELECT_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
def rd(s): return json.loads(Path(s).read_text())
def h(s): return sha256(Path(s).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==s for f,s in p["files"].items())
groups=rd("groups.json")
scopes=("supplied-agree","supplied-conflict","missing-agree","missing-conflict")
assert len(groups)==256 and set(Counter(x["scope"] for x in groups).values())=={64}
truth={}
for j in range(6):
    for x in rd(f"held.{j}.json")["items"]:
        a,b,q,z,r=x["prompt"].splitlines()
        verdict0,verdict1=(s.split()[2] for s in (a,b))
        assert q=="Checkpoint: ?" and r=="Result:"
        m=z.split()[-1]
        out={"L":verdict0,"R":verdict1,"U":verdict0 if verdict0==verdict1 else "skip"}[m]
        assert x["accepted"]==[out] and x["id"] not in truth
        truth[x["id"]]=x
assert len(truth)==6144
res={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),
     "oracle":{"items_correct":len(truth),"groups_correct":len(groups)},"runs":{}}
for seed in p["seeds"]:
    d=Path(f"seed-{seed}")
    results={}
    for step in p["checkpoints"]:
        assert rd(d/f"{step}.verify.json")["valid"]
        outcome={}; skip={}; hashes={}; match=None
        for i in range(6):
            panel=f"held.{i}.json"; q=d/f"{step}.{i}.eval.json"
            r=rd(q); ident=r["identity"]
            assert ident["run_id"]==f"mol-pointer-selectivity-{seed}-b70"
            assert ident["config"]["seed"]==seed and ident["step"]==step and ident["tokens_seen"]==step*96
            assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
            assert r["answers"]["sha256"]==h(panel) and (match is None or match==ident)
            match=ident
            assert {x["id"] for x in rd(panel)["items"]}=={x["id"] for x in r["answers"]["items"]} and len(r["answers"]["items"])==1024
            for x in r["answers"]["items"]:
                k=x["id"]; assert k not in outcome and x["accepted"]==truth[k]["accepted"] and x["category"]==truth[k]["category"]
                outcome[k]=x["correct"]
                skip[k]=x["normalized_answer"]=="skip"
            hashes[str(q)]=h(q)
        assert set(outcome)==set(truth)
        by={}
        for scope in scopes:
            parts=[g["items"] for g in groups if g["scope"]==scope]
            assert len(parts)==64
            by[scope]={"strict":sum(all(outcome[i] for i in group) for group in parts),
                       "correct_items":sum(outcome[i] for group in parts for i in group),
                       "skips":sum(skip[i] for group in parts for i in group),"items":sum(map(len,parts)),"groups":64}
        results[step]={"scopes":by,"checkpoint_sha256":match["checkpoint_sha256"],"eval_sha256":hashes}
        print(seed,step,{k:[x["strict"],x["skips"]] for k,x in by.items()},flush=True)
    res["runs"][seed]={"trajectory":results,"qualified":all(x["strict"]>=58 for x in results[1024]["scopes"].values())}
res["passed_both"]=all(x["qualified"] for x in res["runs"].values())
Path("result.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n")
SELECT_EOF

"$PY" build.py "$TOKENIZER"
klab config derive "$POINTER/valid/run.yaml" \
  --set 'name="mol-pointer-selectivity"' \
  --set "dataset.cache_dir=\"$D/prepared\"" --set "dataset.train_path=\"$D/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/validation.jsonl\"" \
  --set dataset.train_max_documents=12288 --set dataset.validation_max_documents=3072 \
  --set dataset.train_max_tokens=786433 --set dataset.validation_max_tokens=196609 \
  --set training.max_steps=1024 --set checkpoint.every_steps=128 --output base.yaml
klab config validate base.yaml --kind run
klab data prepare base.yaml --cold-verify
"$PY" audit.py "$TOKENIZER"
for seed in 619 773; do
  cell="$PWD/seed-$seed"
  mkdir "$cell"
  klab config derive base.yaml --set "seed=$seed" \
    --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml"
done
date -u +%FT%TZ > READY
bash launch.sh
~~~

Do not compare aggregate accuracy alone. The readout verifies held
answers against an exact source oracle and scores all four groups
separately. Preserve per-item observations in scratch, not in Git.
