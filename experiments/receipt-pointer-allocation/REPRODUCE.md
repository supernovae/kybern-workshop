# Replay the two allocation comparisons

Use Model Lab at commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`.
Use the [pointer recipe](../receipt-pointer/REPRODUCE.md) to build its
source through the native pack audit. Set POINTER to that scratch
directory, TOKENIZER to the pinned tokenizer, PROFILE to a verified
B70 runtime profile with logical device 0, PY to its Python, and D
to a new absolute scratch path. Run only on idle GPUs.

The first comparison uses two B70s, visible device ordinals 0 and 1.
Its 50% condition keeps the verified pointer training stream; the
100% condition replaces each agreement row with its answer-preserving
conflict counterpart. The supplied answer and tag do not change.

~~~sh
set -euo pipefail
: "${D:?Set a new absolute scratch directory}"
: "${POINTER:?Set the verified pointer recipe scratch directory}"
: "${TOKENIZER:?Set pinned tokenizer JSON}"
: "${PROFILE:?Set verified B70 runtime profile}"
: "${PY:?Set runtime Python}"
export TOKENIZER PROFILE PY
mkdir -p "$D"
cd "$D"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
export KLAB_WORK_DIR="$D/lab"
cat > build.py <<'RECIPE_EOF'
from collections import Counter
from itertools import combinations,product
from pathlib import Path
from random import Random
from hashlib import sha256
import json,sys
from tokenizers import Tokenizer
P=Path(sys.argv[1])
tokenizer=Tokenizer.from_file(sys.argv[2])
def ids(x): return tokenizer.encode(x,add_special_tokens=False).ids
def emit(x): return json.dumps(x,sort_keys=True)+"\n"
def digest(p): return sha256(p.read_bytes()).hexdigest()
valid=P/"valid"
pr=json.loads((P/"protocol.json").read_text())
assert digest(valid/"train.jsonl")==pr["input_sha256"]["valid/train.jsonl"]
assert digest(valid/"validation.jsonl")==pr["input_sha256"]["valid/validation.jsonl"]
src=(valid/"train.jsonl").read_text().splitlines(keepends=True)
assert len(set(src))==len(src)==8192
original=set(src)
changed=0
plus=[]
for line in src:
    r=json.loads(line)
    prompt,answer=[m["content"] for m in r["messages"]]
    a,b,q,tag=prompt.splitlines()
    rec=[a.split(),b.split()]
    query=q.split()[1]
    selected,=[i for i,x in enumerate(rec) if x[1]==query]
    assert rec[selected][2]==answer and tag.split()[-1]=="LR"[selected]
    other=rec[1-selected]
    if other[2]==answer:
        changed+=1
        other[2]="pass" if answer=="fail" else "fail"
    new="\n".join([" ".join(x) for x in rec]+[q,tag])
    r["messages"][0]["content"]=new
    path=emit(r)
    assert path in original
    x,y=[ids(text+"\nResult: "+answer) for text in (prompt,new)]
    assert len(x)==len(y) and x[-2:]==y[-2:]
    assert sum(a!=b for a,b in zip(x,y))==(2 if new!=prompt else 0)
    plus.append(path)
assert changed==4096 and Counter(Counter(plus).values())=={2:4096}
for arm, lines in (("ordinary",src),("enriched",plus)):
    d=Path(arm); d.mkdir()
    (d/"train.jsonl").write_text("".join(lines))
    (d/"validation.jsonl").write_bytes((valid/"validation.jsonl").read_bytes())
pairs=list(combinations(list(product(range(8),repeat=2)),2))
used=set()
for shared in (0,1):
    pool=[pair for pair in pairs if int(pair[0][0]==pair[1][0])==shared]
    Random(20261209191+shared).shuffle(pool)
    used.update(pool[:112])
prior=set(used)
for j in (0,1):
    pool=[(a,b) for a,b in pairs if (a,b) not in prior and a[j]==b[j]]
    Random(2026120907+j).shuffle(pool)
    used.update(pool[:112]) # ID study: deterministic proposal 0, all selected rows
held=[]
for shared in (0,1):
    pool=[(a,b) for a,b in pairs if (a,b) not in used and a[0]!=b[0] and (a[1]==b[1])==bool(shared)]
    Random(20261209749+shared).shuffle(pool)
    assert len(pool)>=32
    held.extend(pool[:32])
assert len(set(held))==64 and not set(held)&used
def label(key): return "abcdefgh"[key[0]]+"_"+"mnpqrstw"[key[1]]
rows=[];groups={}
for world,(p,q) in enumerate(held):
    stat="shared-suffix" if p[1]==q[1] else "different"
    for inv,y0,y1,newest,query,tag in product((0,1),("pass","fail"),("pass","fail"),(0,1),(0,1),("A","B")):
        scope="agree" if y0==y1 else "opposite"
        item=f"{world}:{inv}:{y0}:{y1}:{newest}:{query}:{tag}"
        records=[f"Record: {label((p,q)[j])} {(y0,y1)[j]} {'A' if j==newest else 'B'}" for j in (inv,1-inv)]
        prompt="\n".join(records+[f"Checkpoint: {label((p,q)[query])}",f"Tag: {tag} {'LR'[query!=inv]}","Result:"])
        answer=(y0,y1)[query]
        assert len(ids(prompt+" "+answer))-len(ids(prompt))==2 and len(ids(prompt+" "+answer))<63
        rows.append(dict(id=item,kind="text",accepted=[answer],category=f"{stat}-{scope}",prompt=prompt))
        groups.setdefault((world,scope),[]).append(item)
assert len(rows)==len({r["prompt"] for r in rows})==4096
for i in range(4):
    Path(f"held.{i}.json").write_text(emit(dict(schema_version=1,name=f"pointer-coverage-{i}", split="development",items=rows[1024*i:1024*(i+1)],max_new_tokens=6)))
Path("groups.json").write_text(emit([dict(world=w,scope=s,items=x) for (w,s),x in sorted(groups.items())]))
parts=[*Path(".").glob("held.*.json"),Path("groups.json"),*Path(".").glob("*/*.jsonl")]
Path("protocol.json").write_text(emit(dict(schema_version=1,seed=619,checkpoints=[32,64,128,256,512],targets_per_step=96,
    train_rows_per_arm=8192,unique_ordinary=8192,unique_enriched=4096,enriched_conflict_replacement=4096,held_worlds=64,
    held_note="Fresh pairs of familiar keys; 32 shared suffix and 32 sharing neither component.",
    gate="An acquisition snapshot passes at >=58/64 strict conflict groups. Keep agreement retention separate; demand >=58/64 agreement groups at endpoint and replicate a useful advantage on an untouched seed before promotion.",
    scope="Exposure allocation at fixed budget, not an independently controlled diversity or architecture effect.",
    files={str(p):digest(p) for p in sorted(parts)})))
RECIPE_EOF
cat > audit.py <<'RECIPE_EOF'
from pathlib import Path
from hashlib import sha256
import json,numpy as np,sys
from tokenizers import Tokenizer
def h(p): return sha256(p.read_bytes()).hexdigest()
tok=Tokenizer.from_file(sys.argv[1])
base=Path(".")
plan=json.loads(Path("protocol.json").read_text())
assert all(h(Path(p))==d for p,d in plan["files"].items())
p,q=[next((base/a/"prepared").glob("*/manifest.json")).parent for a in ("ordinary","enriched")]
res={"protocol_sha256":h(Path("protocol.json"))}
for kind,expected in (("train",4096),("validation",0)):
    u,v=[np.load(x/f"{kind}.npy") for x in (p,q)]
    a,b=[np.load(x/f"{kind}_supervision.npy") for x in (p,q)]
    assert np.array_equal(a,b) and np.array_equal(u[a.astype(bool)],v[b.astype(bool)])
    n=len(u[:-1])//64
    diff=(u[:-1].reshape(n,64)!=v[:-1].reshape(n,64)).sum(axis=1)
    assert int((diff==2).sum())==expected and int((diff==0).sum())==n-expected
    assert int(a.sum())==n*3 and u[-1]==v[-1]
    for a0,x in [("ordinary",u),("enriched",v)]:
        for j,l in enumerate(Path(a0,f"{kind}.jsonl").read_text().splitlines()):
            s,y=[m["content"] for m in json.loads(l)["messages"]]
            tokens=tok.encode(s+"\nResult: "+y,add_special_tokens=False).ids
            assert tokens==x[j*64:j*64+len(tokens)].tolist()
    res[kind]={"n":n,"changed":expected,"targets":n*3,
        "ordinary":h(p/f"{kind}.npy"),"enriched":h(q/f"{kind}.npy"),"same_masks":h(p/f"{kind}_supervision.npy")}
Path("pack-audit.json").write_text(json.dumps(res,sort_keys=True)+"\n")
RECIPE_EOF
cat > launch.sh <<'RECIPE_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
test -f READY
K=$PY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
for arm in ordinary enriched; do
 (
  set -e
  export KLAB_WORK_DIR="$PWD/$arm/lab"
  if [ "$arm" = ordinary ]; then export ZE_AFFINITY_MASK=0; else export ZE_AFFINITY_MASK=1; fi
  d="$PWD/$arm"
  run="mol-pointer-coverage-$arm-619-b70"
  date -u +%FT%TZ > "$d/START"
  k train "$d/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 32 64 128 256 512; do
   stem=$(printf 'step_%08d_gen_' "$step")
   set -- "$d/runs/$run/checkpoints/$stem"*
   test "$#" = 1 && test -d "$1"
   k checkpoint verify "$1" --json > "$d/$step.verify.json"
  done
 ) &
 pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
date -u +%FT%TZ > TRAINED
for arm in ordinary enriched; do
 for step in 32 64 128 256 512; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/$arm/runs/mol-pointer-coverage-$arm-619-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s\n' "$arm" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; arm=$1; step=$2; cp=$3; i=$4
export KLAB_WORK_DIR="$PWD/$arm/lab"
"$k" -m klab eval "mol-pointer-coverage-$arm-619-b70" --runs-dir "$PWD/$arm/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$arm/$step.$i.eval.part" 2> "$arm/$step.$i.eval.log"
mv "$arm/$step.$i.eval.part" "$arm/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
RECIPE_EOF
cat > collect.py <<'RECIPE_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(s): return json.loads(Path(s).read_text())
def h(s): return sha256(Path(s).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==x for f,x in p["files"].items())
g=rd("groups.json")
assert len(g)==128 and all(len(x["items"])==32 for x in g)
w=[]
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),"arms":{}}
for a in ("ordinary","enriched"):
    init=rd(f"{a}/0.verify.json")
    assert init["valid"]
    w.append([x["sha256"] for x in init["files"] if x["name"].endswith(".safetensors")])
    scores={}
    for step in p["checkpoints"]:
        assert rd(f"{a}/{step}.verify.json")["valid"]
        ok={}; hashes={}; ident0=None
        for i in range(4):
            ref=f"held.{i}.json"; path=f"{a}/{step}.{i}.eval.json"
            v=rd(path); ident=v["identity"]
            assert ident0 is None or ident==ident0
            ident0=ident
            assert ident["step"]==step and ident["tokens_seen"]==step*96 and ident["config"]["seed"]==619
            assert ident["run_id"]==f"mol-pointer-coverage-{a}-619-b70" and ident["runtime"]["backend"]=="cpu"
            assert v["answers"]["sha256"]==h(ref)
            truth={x["id"]:x for x in rd(ref)["items"]}
            assert len(truth)==len(v["answers"]["items"])==1024
            for x in v["answers"]["items"]:
                j=x["id"]; assert j not in ok and x["accepted"]==truth[j]["accepted"] and x["category"]==truth[j]["category"]
                ok[j]=x["normalized_answer"] in x["accepted"]
                assert ok[j]==x["correct"]
            hashes[path]=h(path)
        assert set(ok)=={i for x in g for i in x["items"]} and len(ok)==4096
        by={}
        for s in ("agree","opposite"):
            use=[x["items"] for x in g if x["scope"]==s]
            by[s]={"strict":sum(all(ok[i] for i in z) for z in use),"right":sum(ok[i] for z in use for i in z),"groups":64,"items":2048}
        scores[step]=dict(scopes=by,eval_sha256=hashes,checkpoint_sha256=ident0["checkpoint_sha256"])
        print(a,step,by,flush=True)
    out["arms"][a]=dict(scores=scores,first_conflict_threshold=next((s for s,v in scores.items() if v["scopes"]["opposite"]["strict"]>=58),None),
                       retains_agreement_at_endpoint=scores[512]["scopes"]["agree"]["strict"]>=58)
assert len(w[0])==1 and w[0]==w[1]
out["initial_weights_sha256"]=w[0][0]
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
RECIPE_EOF
cat > decisive-exposure.py <<'RECIPE_EOF'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys,numpy as np
from tokenizers import Tokenizer
from klab.data.packing import epoch_order
root=Path(".")
tok=Tokenizer.from_file(sys.argv[1])
def rd(p): return json.loads(p.read_text())
def h(p): return sha256(p.read_bytes()).hexdigest()
p=rd(root/"protocol.json")
out={"schema_version":1,"native_loader":"klab.data.packing.epoch_order; applied checkpoint cursors and copied training data bound by native exposure protocol", "arms":{}}
for arm in ("ordinary","enriched"):
    d=root/arm
    raw=d/"train.jsonl"
    assert h(raw)==p["files"][str(raw)]
    rows=[]; flags=[]; worlds=[]
    for line in raw.read_text().splitlines():
        record=json.loads(line)
        prompt,answer=[x["content"] for x in record["messages"]]
        a,b=[x.split() for x in prompt.splitlines()[:2]]
        flags.append(a[2]!=b[2])
        worlds.append(tuple(sorted((a[1],b[1]))))
        rows.append(prompt)
    run,=list((d/"runs").glob("mol-pointer-coverage-*"))
    data=run/"data/train.npy"; mask=run/"data/train_supervision.npy"
    tokens=np.load(data); supervision=np.load(mask)
    assert len(tokens)==len(supervision)==8192*64+1
    for i,line in enumerate(raw.read_text().splitlines()):
        r=json.loads(line)
        a,b=[x["content"] for x in r["messages"]]
        want=tok.encode(a+"\nResult: "+b,add_special_tokens=False).ids
        assert tokens[64*i:64*i+len(want)].tolist()==want
        assert int(supervision[64*i:64*(i+1)].sum())==3
    counts={}
    for checkpoint in sorted((run/"checkpoints").glob("step_*")):
        m=rd(checkpoint/"manifest.json")
        e=m["exposure"]
        steps=m["step"]; seed=e["protocol"]["shuffle_seed"]; length=e["supply"]["eligible_blocks"]
        cursor=e["cursor"]
        epoch,off=cursor["epoch"],cursor["next_block"]
        assert length==len(rows)==8192 and e["protocol"]["sequence_length"]==64 and seed==619
        assert e["protocol"]["identities"]["train_tokens_sha256"]==h(data)
        assert e["protocol"]["identities"]["supervision_sha256"]==h(mask)
        order=[int(x) for z in range(epoch+1) for x in epoch_order(length,seed,z)[:off if z==epoch else length]]
        assert len(order)==steps*32 and e["committed_supervised_targets"]==m["tokens_seen"]==3*len(order)
        occ=[i for i in order if flags[i]]
        counts[steps]={"applied_targets":m["tokens_seen"],"applied_rows":len(order),"conflict_rows":len(occ),
            "distinct_conflict_prompts":len({rows[i] for i in occ}),"distinct_conflict_worlds":len({worlds[i] for i in occ}),
            "cursor":[epoch,off],"checkpoint_sha256":m["sha256"]}
    out["arms"][arm]=counts
Path("decisive-exposure.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
for a,v in out["arms"].items(): print(a,{i:(v[i]["conflict_rows"],v[i]["distinct_conflict_prompts"],v[i]["distinct_conflict_worlds"]) for i in p["checkpoints"]})
RECIPE_EOF

"$PY" build.py "$POINTER" "$TOKENIZER"
for arm in ordinary enriched; do
  work="$D/$arm"
  klab config derive "$POINTER/valid/run.yaml" \
    --set "name=\"mol-pointer-coverage-$arm\"" \
    --set "dataset.cache_dir=\"$work/prepared\"" \
    --set "dataset.train_path=\"$work/train.jsonl\"" \
    --set "dataset.validation_path=\"$work/validation.jsonl\"" \
    --set "logging.root_dir=\"$work/runs\"" \
    --set training.max_steps=512 --set checkpoint.every_steps=32 --output "$work/run.yaml"
  klab config validate "$work/run.yaml" --kind run
  klab data prepare "$work/run.yaml" --cold-verify
done
"$PY" audit.py "$TOKENIZER"
date -u +%FT%TZ > READY
bash launch.sh
"$PY" decisive-exposure.py "$TOKENIZER"
~~~


## Keep all examples in the follow-up

The follow-up needs the sources and result of the first comparison. It
uses four B70s, visible ordinals 0 through 3, for matched seeds 619
and 773. Do not change device order during a run. Compare the verified
weight hashes within each seed, and read the two exposure clocks
separately from the endpoint gate.

~~~sh
cd "$D"
mkdir support-preserving
cd support-preserving
export KLAB_WORK_DIR="$PWD/lab"
cat > build.py <<'RECIPE_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json, shutil, sys
root=Path(".")
parent=Path(sys.argv[1])
def sha(p): return sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
parent_plan=read(parent/"protocol.json")
assert all(sha(parent/p)==h for p,h in parent_plan["files"].items())
plain=(parent/"ordinary/train.jsonl").read_text().splitlines(keepends=True)
pure=(parent/"enriched/train.jsonl").read_text().splitlines(keepends=True)
assert len(plain)==len(set(plain))==len(pure)==8192
a=[r for x in plain for r in (x,x)]
b=[r for x,y in zip(plain,pure) for r in (x,y)]
assert set(a)==set(b)==set(plain) and len(a)==len(b)==16384
assert len([1 for x,y in zip(a,b) if x!=y])==4096
def conflict(line):
    r=json.loads(line)
    p=r["messages"][0]["content"]
    x,y=p.splitlines()[:2]
    return x.split()[2]!=y.split()[2]
assert sum(map(conflict,a))==8192 and sum(map(conflict,b))==12288
for r,n in Counter(b).items(): assert n==(3 if conflict(r) else 1)
def target(x): return json.loads(x)["messages"][-1]["content"]
assert [target(x) for x in a]==[target(x) for x in b]
for name,values in (("ordinary",a),("weighted",b)):
    d=root/name; d.mkdir()
    (d/"train.jsonl").write_text("".join(values))
    shutil.copyfile(parent/"ordinary/validation.jsonl",d/"validation.jsonl")
for f in ("groups.json",*(f"held.{s}.json" for s in range(4))): shutil.copyfile(parent/f,root/f)
files=["groups.json",*(f"held.{i}.json" for i in range(4)),*(f"{a}/{s}.jsonl" for a in ("ordinary","weighted") for s in ("train","validation"))]
protocol=dict(schema_version=1,checkpoints=[32,64,128,256,512], seeds=[619,773], rows=16384, targets_per_update=96,
              ordinary_conflict_fraction=.5,weighted_conflict_fraction=.75,distinct_prompts_per_arm=8192,
              holds="Same frozen development panel as the extreme allocation contrast; seed 773 independently changes initialization and shuffle.",
              gate="Only call weighted useful if it clears >=58/64 conflicts at a strictly earlier snapshot in both starts and preserves >=58/64 agreement and conflict at 512; otherwise no promotion. A tie at cadence does not establish equality.",
              parent_protocol_sha256=sha(parent/"protocol.json"),files={f:sha(root/f) for f in files})
(root/"protocol.json").write_text(json.dumps(protocol,sort_keys=True)+"\n")
RECIPE_EOF
cat > audit.py <<'RECIPE_EOF'
from pathlib import Path
from hashlib import sha256
import numpy as np, json, sys
from tokenizers import Tokenizer
def h(p): return sha256(p.read_bytes()).hexdigest()
def ids(s): return tok.encode(s,add_special_tokens=False).ids
tok=Tokenizer.from_file(sys.argv[1])
p=json.loads(Path("protocol.json").read_text())
assert all(h(Path(k))==v for k,v in p["files"].items())
manifests=[next((Path(a)/"prepared").glob("*/manifest.json")).parent for a in ("ordinary","weighted")]
r={"protocol_sha256":h(Path("protocol.json"))}
for kind,n,changed in (("train",16384,4096),("validation",2048,0)):
    x,y=[np.load(q/f"{kind}.npy") for q in manifests]
    xm,ym=[np.load(q/f"{kind}_supervision.npy") for q in manifests]
    assert all(len(i)==n*64+1 for i in (x,y,xm,ym))
    assert np.array_equal(xm,ym) and np.array_equal(x[xm.astype(bool)],y[ym.astype(bool)]) and xm.sum()==3*n
    diff=(x[:-1].reshape(n,64)!=y[:-1].reshape(n,64)).sum(axis=1)
    assert int((diff==2).sum())==changed and int((diff==0).sum())==n-changed
    for arm,packed in zip(("ordinary","weighted"),(x,y)):
        for i,l in enumerate(Path(arm,f"{kind}.jsonl").read_text().splitlines()):
            q,a=[m["content"] for m in json.loads(l)["messages"]]
            expect=ids(q+"\nResult: "+a)
            assert packed[i*64:i*64+len(expect)].tolist()==expect
    r[kind]={"rows":n,"different_rows":changed,"targets":n*3,
       "ordinary_sha256":h(manifests[0]/f"{kind}.npy"),"weighted_sha256":h(manifests[1]/f"{kind}.npy"),"supervision_sha256":h(manifests[0]/f"{kind}_supervision.npy")}
Path("pack-audit.json").write_text(json.dumps(r,sort_keys=True)+"\n")
RECIPE_EOF
cat > launch.sh <<'RECIPE_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
test -f READY
K=$PY
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
device=0
for seed in 619 773; do for arm in ordinary weighted; do
 (
  set -e
  d="$PWD/seed-$seed/$arm"
  export KLAB_WORK_DIR="$d/lab" ZE_AFFINITY_MASK=$device
  run="mol-pointer-dose-$arm-$seed-b70"
  date -u +%FT%TZ > "$d/START"
  k train "$d/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 32 64 128 256 512; do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$d/runs/$run/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1"
    k checkpoint verify "$1" --json > "$d/$step.verify.json"
  done
 ) &
 pids+=("$!")
 device=$((device+1))
done; done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
date -u +%FT%TZ > TRAINED
for seed in 619 773; do for arm in ordinary weighted; do
 for step in 32 64 128 256 512; do
  d="$PWD/seed-$seed/$arm"
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$d/runs/mol-pointer-dose-$arm-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s %s\n' "$seed" "$arm" "$step" "$1" "$i"; done
 done
done; done | xargs -n5 -P8 bash -c '
set -e
k=$0; seed=$1; arm=$2; step=$3; cp=$4; i=$5
d="$PWD/seed-$seed/$arm"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-dose-$arm-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
RECIPE_EOF
cat > collect.py <<'RECIPE_EOF'
from pathlib import Path
from hashlib import sha256
import json,sys
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=load("protocol.json")
g=load("groups.json")
assert all(h(f)==v for f,v in p["files"].items())
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),"cells":{}}
for seed in p["seeds"]:
    weights=[]
    out["cells"][seed]={}
    for a in ("ordinary","weighted"):
        d=Path(f"seed-{seed}")/a
        start=load(d/"0.verify.json")
        assert start["valid"]
        weights.append([x["sha256"] for x in start["files"] if x["name"].endswith(".safetensors")])
        traj={}
        for step in p["checkpoints"]:
            assert load(d/f"{step}.verify.json")["valid"]
            reports={}; ok={}; last=None
            for i in range(4):
                panel=f"held.{i}.json"; path=d/f"{step}.{i}.eval.json"
                report=load(path); ident=report["identity"]
                assert last is None or last==ident
                last=ident
                assert ident["step"]==step and ident["tokens_seen"]==step*96 and ident["config"]["seed"]==seed
                assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
                assert ident["run_id"]==f"mol-pointer-dose-{a}-{seed}-b70"
                assert report["answers"]["sha256"]==h(panel)
                truth={x["id"]:x for x in load(panel)["items"]}
                assert len(truth)==len(report["answers"]["items"])==1024
                for x in report["answers"]["items"]:
                    j=x["id"]; assert j not in ok and truth[j]["accepted"]==x["accepted"] and truth[j]["category"]==x["category"]
                    ok[j]=x["normalized_answer"] in x["accepted"]
                    assert ok[j]==x["correct"]
                reports[str(path)]=h(path)
            assert set(ok)=={i for x in g for i in x["items"]} and len(ok)==4096
            scopes={}
            for s in ("agree","opposite"):
                use=[x["items"] for x in g if x["scope"]==s]
                scopes[s]={"strict":sum(all(ok[i] for i in group) for group in use),"right":sum(ok[i] for group in use for i in group),"groups":64}
            traj[step]=dict(scopes=scopes,checkpoint_sha256=last["checkpoint_sha256"],evaluation_sha256=reports)
            print(seed,a,step,scopes,flush=True)
        out["cells"][seed][a]=dict(trajectory=traj, first_conflict_gate=next((s for s,v in traj.items() if v["scopes"]["opposite"]["strict"]>=58),None),
                                  retains_both=all(v["strict"]>=58 for v in traj[512]["scopes"].values()))
    assert len(weights[0])==1 and weights[0]==weights[1]
    out["cells"][seed]["initial_weights_sha256"]=weights[0][0]
assert out["cells"][619]["initial_weights_sha256"]!=out["cells"][773]["initial_weights_sha256"]
def improves(c):
    a,b=c["ordinary"],c["weighted"]; x,y=a["first_conflict_gate"],b["first_conflict_gate"]
    return a["retains_both"] and b["retains_both"] and x is not None and y is not None and y<x
out["promotion_gate"]=all(map(improves,out["cells"].values()))
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
RECIPE_EOF
cat > decisive-exposure.py <<'RECIPE_EOF'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys,numpy as np
from tokenizers import Tokenizer
from klab.data.packing import epoch_order
root=Path(".")
tok=Tokenizer.from_file(sys.argv[1])
def rd(p): return json.loads(p.read_text())
def h(p): return sha256(p.read_bytes()).hexdigest()
p=rd(root/"protocol.json")
out={"schema_version":1,"native_loader":"klab.data.packing.epoch_order; applied checkpoint cursors and copied training data bound by native exposure protocol", "arms":{}}
for cell in [(seed, arm) for seed in p["seeds"] for arm in ("ordinary","weighted")]:
    seed_expected, arm = cell
    d=root/arm
    raw=d/"train.jsonl"
    assert h(raw)==p["files"][str(raw)]
    rows=[]; flags=[]; worlds=[]
    for line in raw.read_text().splitlines():
        record=json.loads(line)
        prompt,answer=[x["content"] for x in record["messages"]]
        a,b=[x.split() for x in prompt.splitlines()[:2]]
        flags.append(a[2]!=b[2])
        worlds.append(tuple(sorted((a[1],b[1]))))
        rows.append(prompt)
    run,=list((root/f"seed-{seed_expected}"/arm/"runs").glob("mol-pointer-dose-*"))
    data=run/"data/train.npy"; mask=run/"data/train_supervision.npy"
    tokens=np.load(data); supervision=np.load(mask)
    assert len(tokens)==len(supervision)==16384*64+1
    for i,line in enumerate(raw.read_text().splitlines()):
        r=json.loads(line)
        a,b=[x["content"] for x in r["messages"]]
        want=tok.encode(a+"\nResult: "+b,add_special_tokens=False).ids
        assert tokens[64*i:64*i+len(want)].tolist()==want
        assert int(supervision[64*i:64*(i+1)].sum())==3
    counts={}
    for checkpoint in sorted((run/"checkpoints").glob("step_*")):
        m=rd(checkpoint/"manifest.json")
        e=m["exposure"]
        steps=m["step"]; seed=e["protocol"]["shuffle_seed"]; length=e["supply"]["eligible_blocks"]
        cursor=e["cursor"]
        epoch,off=cursor["epoch"],cursor["next_block"]
        assert length==len(rows)==16384 and e["protocol"]["sequence_length"]==64 and seed==seed_expected
        assert e["protocol"]["identities"]["train_tokens_sha256"]==h(data)
        assert e["protocol"]["identities"]["supervision_sha256"]==h(mask)
        order=[int(x) for z in range(epoch+1) for x in epoch_order(length,seed,z)[:off if z==epoch else length]]
        assert len(order)==steps*32 and e["committed_supervised_targets"]==m["tokens_seen"]==3*len(order)
        occ=[i for i in order if flags[i]]
        counts[steps]={"applied_targets":m["tokens_seen"],"applied_rows":len(order),"conflict_rows":len(occ),
            "distinct_conflict_prompts":len({rows[i] for i in occ}),"distinct_conflict_worlds":len({worlds[i] for i in occ}),
            "cursor":[epoch,off],"checkpoint_sha256":m["sha256"]}
    out["arms"][f"{seed_expected}/{arm}"]=counts
Path("decisive-exposure.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
for a,v in out["arms"].items(): print(a,{i:(v[i]["conflict_rows"],v[i]["distinct_conflict_prompts"],v[i]["distinct_conflict_worlds"]) for i in p["checkpoints"]})
RECIPE_EOF

"$PY" build.py "$D"
for arm in ordinary weighted; do
  work="$PWD/$arm"
  klab config derive "$D/ordinary/run.yaml" \
    --set "name=\"mol-pointer-dose-$arm\"" \
    --set "dataset.cache_dir=\"$work/prepared\"" \
    --set "dataset.train_path=\"$work/train.jsonl\"" \
    --set "dataset.validation_path=\"$work/validation.jsonl\"" \
    --set dataset.train_max_documents=16384 --set dataset.train_max_tokens=1048577 \
    --output "$work/base.yaml"
  klab config validate "$work/base.yaml" --kind run
  klab data prepare "$work/base.yaml" --cold-verify
  for seed in 619 773; do
    cell="$PWD/seed-$seed/$arm"
    mkdir -p "$cell"
    klab config derive "$work/base.yaml" --set "seed=$seed" \
      --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml"
  done
done
"$PY" audit.py "$TOKENIZER"
date -u +%FT%TZ > READY
bash launch.sh
"$PY" decisive-exposure.py "$TOKENIZER"
~~~

Both recipes score the same frozen development panel through native
exact-answer evaluation. Keep the training data, checkpoints,
individual responses and logs in scratch. The compact records bind
them by SHA-256. The exposure recount uses the checkpoint's **applied**
cursor and native loader order; the configured fraction is not used as
a substitute for the actual count at early saves.

## Optional exploratory midpoint for seed 773

Run in the support-preserving scratch after the main collection. This
uses the retained step 96, not a new run. It does not change the
predeclared acquisition gate.

~~~sh
for arm in ordinary weighted; do
  run="mol-pointer-dose-$arm-773-b70"
  cell="$PWD/seed-773/$arm"
  set -- "$cell/runs/$run/checkpoints/step_00000096_gen_"*
  test "$#" = 1 && test -d "$1"
  klab checkpoint verify "$1" --json > "$cell/96.verify.json"
  for i in 0 1 2 3; do
    KLAB_WORK_DIR="$cell/lab" klab eval "$run" --runs-dir "$cell/runs" \
      --checkpoint "$1" --backend cpu --answers "$PWD/held.$i.json" > "$cell/96.$i.eval.json"
  done
done
cat > midpoint.py <<'PYCODE'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
g=rd("groups.json")
assert len(g)==128
summary=dict(schema_version=1,posthoc=True,reason="Both seed-773 arms first passed at 128 on the frozen grid; the weighted arm was stronger at step 64. The retained step 96 can narrow, not replace, that predeclared result.",arms={})
for arm in ("ordinary","weighted"):
    d=Path("seed-773")/arm
    assert rd(d/"96.verify.json")["valid"]
    ok={}; hs={}; ident0=None
    for i in range(4):
        ref=f"held.{i}.json"; observed=d/f"96.{i}.eval.json"
        r=rd(observed); ident=r["identity"]
        assert r["answers"]["sha256"]==h(ref) and ident["step"]==96 and ident["tokens_seen"]==9216
        assert ident0 is None or ident0==ident
        ident0=ident
        truth={x["id"]:x for x in rd(ref)["items"]}
        assert len(r["answers"]["items"])==len(truth)==1024
        for x in r["answers"]["items"]:
            i=x["id"]; assert i not in ok and truth[i]["accepted"]==x["accepted"] and truth[i]["category"]==x["category"]
            ok[i]=x["normalized_answer"] in x["accepted"]
            assert ok[i]==x["correct"]
        hs[str(observed)]=h(observed)
    assert len(ok)==4096 and set(ok)=={i for x in g for i in x["items"]}
    summary["arms"][arm]={"native_eval_sha256":hs,"checkpoint_sha256":ident0["checkpoint_sha256"],"counts":{s:{"strict":sum(all(ok[i] for i in x["items"]) for x in g if x["scope"]==s),"right":sum(ok[i] for x in g if x["scope"]==s for i in x["items"])} for s in ("agree","opposite")}}
Path("midpoint.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
print({a:x["counts"] for a,x in summary["arms"].items()})
PYCODE
"$PY" midpoint.py
~~~
