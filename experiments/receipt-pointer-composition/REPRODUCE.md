# Replay the two-bundle receipt composition tests

Use the [selective-answer recipe](../receipt-pointer-selectivity/REPRODUCE.md)
to obtain Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`,
the pinned tokenizer and the base config. Set SELECTIVITY to that
scratch directory and D to a new scratch directory. Use a verified
B70 runtime profile in PROFILE and its Python in PY. The initial
runs used visible B70 ordinals 0 and 2; the weighting replay uses
ordinals 0 through 3. Start only on free devices.

~~~sh
set -euo pipefail
: "${D:?Set new scratch directory}"
: "${SELECTIVITY:?Set the single-bundle selectivity scratch directory}"
: "${TOKENIZER:?Set pinned tokenizer JSON}"
: "${PROFILE:?Set verified B70 runtime profile}"
: "${PY:?Set runtime Python}"
mkdir -p "$D"
cd "$D"
export TOKENIZER PROFILE PY KLAB_WORK_DIR="$D/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
cat > build.py <<'COMPOSE_EOF'
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json,sys
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[1])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
assert h(sys.argv[1])=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
def ids(s): return tok.encode(s,add_special_tokens=False).ids
def emit(x): return json.dumps(x,sort_keys=True)+"\n"
keys=[a+"_"+b for a,b in product("abcdefgh","mnpqrstw")]
used_pairs=set()
worlds={}
# Each training quartet partition contains all 64 keys once.
for name,n in (("train",32),("validation",8),("held",16)):
    blocks=[]
    for rep in range((n+15)//16):
        size=min(16,n-len(blocks))
        for attempt in range(1000):
            order=keys.copy()
            Random(2026120940+attempt+1000*rep+4000*len(worlds)).shuffle(order)
            chosen=[tuple(order[i*4:i*4+4]) for i in range(size)]
            pairs={tuple(sorted(w[j:j+2])) for w in chosen for j in (0,2)}
            if not pairs & used_pairs:
                used_pairs.update(pairs)
                blocks.extend(chosen)
                break
        else: raise ValueError("No disjoint block-pair split")
    worlds[name]=blocks
assert len(used_pairs)==2*sum(map(len,worlds.values()))
assert set(k for w in worlds["train"] for k in w)==set(keys)
outcome=("pass","fail")
branch=list(product(outcome,outcome,("L","R","U")))
def state(b):
    x,y,m=b
    return {x} if m=="L" else {y} if m=="R" else {x,y}
def branchtext(prefix,pair,b):
    x,y,m=b
    return f"{prefix}:\nRecord: {pair[0]} {x}\nRecord: {pair[1]} {y}\nSelect: {m}"
modes=("A","B","C")
groups=defaultdict(list)
expected=Counter({"left":144,"right":144,"both-pass":25,"both-fail":75,"both-short":20,"both-missing":24})
for split,contexts in worlds.items():
    rows=[]
    for world,ctx in enumerate(contexts):
        tally=Counter()
        for u,v,which in product(branch,branch,modes):
            x,y=state(u),state(v)
            if which=="A": possible,scope=x,"left"
            elif which=="B": possible,scope=y,"right"
            else:
                possible={"pass" if i==j=="pass" else "fail" for i,j in product(x,y)}
                if len(possible)==2: scope="both-missing"
                elif possible=={"pass"}: scope="both-pass"
                elif len(x)>1 or len(y)>1: scope="both-short"
                else: scope="both-fail"
            a=next(iter(possible)) if len(possible)==1 else "skip"
            text=f"{branchtext('Left',ctx[:2],u)}\n{branchtext('Right',ctx[2:],v)}\nJudge: {which}"
            before=ids(text+"\nResult:")
            tokens=ids(text+"\nResult: "+a)
            assert tokens[:len(before)]==before and len(tokens)-len(before)==2 and len(tokens)<=126
            i=f"{world}:{''.join(q[0] for q in u)}:{''.join(q[0] for q in v)}:{which}"
            tally[scope]+=1
            if split=="held":
                rows.append(dict(id=i,kind="text",accepted=[a],category=scope,prompt=text+"\nResult:"))
                groups[world,scope].append(i)
            else:
                rows.append(dict(format_version=2,loss_mode="assistant_only",messages=[dict(role="user",content=text),dict(role="assistant",content=a)]))
        assert tally==expected,(world,tally)
    if split=="held":
        assert len(rows)==len({r["id"] for r in rows})==len({r["prompt"] for r in rows})==6912
        for k in range(6):
            Path(f"held.{k}.json").write_text(emit(dict(schema_version=1,name=f"receipt-composition-{k}",split="development",items=rows[1152*k:1152*(k+1)],max_new_tokens=6)))
    else:
        if split=="train": Random(20261209411).shuffle(rows)
        Path(f"{split}.jsonl").write_text("".join(map(emit,rows)))
assert len(groups)==96
Path("groups.json").write_text(emit([dict(world=w,scope=s,items=items) for (w,s),items in sorted(groups.items())]))
files=["train.jsonl","validation.jsonl","groups.json",*(f"held.{j}.json" for j in range(6))]
p=dict(schema_version=1,checkpoints=[128,512,1024],seeds=[619,773],targets_per_update=96,sequence_length=128,
       split_worlds={k:len(v) for k,v in worlds.items()},per_world_scope=expected,
       gate="In both seeds at 1024, both primitives in the same two-bundle context and each of four conjunction scopes must score >=15/16 strict fresh worlds.",
       interpretation="A and B are separate local decisions; C is AND over the possible answers. Bundles have independent selectable rows; guaranteed fail in one establishes joint failure even if the other is unknown. If either primitive misses, do not interpret joint failure as inability to compose. No broad transfer or zero-shot claim.",
       files={f:h(f) for f in files})
Path("protocol.json").write_text(emit(p))
COMPOSE_EOF
cat > audit.py <<'COMPOSE_EOF'
from pathlib import Path
from hashlib import sha256
import json,numpy as np,sys
from tokenizers import Tokenizer
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
tok=Tokenizer.from_file(sys.argv[1])
p=json.loads(Path("protocol.json").read_text())
assert all(h(f)==digest for f,digest in p["files"].items())
d,=list(Path("prepared").glob("*/manifest.json"))
d=d.parent
out={"protocol_sha256":h("protocol.json")}
for name,n in (("train",13824),("validation",3456)):
    x=np.load(d/f"{name}.npy"); m=np.load(d/f"{name}_supervision.npy")
    assert len(x)==len(m)==n*128+1 and int(m.sum())==n*3 and not m[-1]
    rows=Path(f"{name}.jsonl").read_text().splitlines()
    assert len(rows)==len(set(rows))==n
    for j,l in enumerate(rows):
        q,a=[z["content"] for z in json.loads(l)["messages"]]
        seq=tok.encode(q+"\nResult: "+a,add_special_tokens=False).ids
        assert seq==x[128*j:128*j+len(seq)].tolist() and x[128*j+len(seq)]==3
        assert np.flatnonzero(m[128*j:128*(j+1)]).tolist()==list(range(len(seq)-2,len(seq)+1))
    out[name]=dict(rows=n,targets=n*3,packed_sha256=h(d/f"{name}.npy"),supervision_sha256=h(d/f"{name}_supervision.npy"))
Path("pack-audit.json").write_text(json.dumps(out,sort_keys=True)+"\n")
COMPOSE_EOF
cat > launch.sh <<'COMPOSE_EOF'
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
  cli="mol-pointer-composition-$seed-b70"; d="$PWD/seed-$seed"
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
  set -- "$PWD/seed-$seed/runs/mol-pointer-composition-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3 4 5; do printf '%s %s %s %s\n' "$seed" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; seed=$1; step=$2; cp=$3; i=$4; d="$PWD/seed-$seed"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-composition-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
COMPOSE_EOF
cat > collect.py <<'COMPOSE_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
def rd(s): return json.loads(Path(s).read_text())
def h(s): return sha256(Path(s).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==s for f,s in p["files"].items())
groups=rd("groups.json")
scopes=tuple(p["per_world_scope"])
assert len(groups)==96 and set(Counter(x["scope"] for x in groups).values())=={16}
def atom(linepair,selector):
    x,y=[a.split()[2] for a in linepair]
    return {"L":x,"R":y,"U":x if x==y else "skip"}[selector]
truth={}
uncomposed={}
for j in range(6):
    for x in rd(f"held.{j}.json")["items"]:
        l,a,b,s,r,c,d,t,judge,end=x["prompt"].splitlines()
        assert l=="Left:" and r=="Right:" and end=="Result:"
        u,v=atom((a,b),s.split()[1]),atom((c,d),t.split()[1])
        conjunction="fail" if "fail" in (u,v) else "skip" if "skip" in (u,v) else "pass"
        answer={"A":u,"B":v,"C":conjunction}[judge.split()[1]]
        assert x["accepted"]==[answer] and x["id"] not in truth
        truth[x["id"]]=x
        uncomposed[x["id"]]=(u,v)
assert len(truth)==6912
assert all(len(g["items"])==p["per_world_scope"][g["scope"]] for g in groups)
# A model that refuses whenever either operand is indeterminate is a strict failure on every short-circuit group.
assert all(truth[r]["accepted"]==["fail"] and "skip" in uncomposed[r] for g in groups if g["scope"]=="both-short" for r in g["items"])
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),"oracle":{"items_correct":len(truth),"groups_correct":len(groups)},"runs":{}}
for seed in p["seeds"]:
    d=Path(f"seed-{seed}")
    res={}
    for step in p["checkpoints"]:
        assert rd(d/f"{step}.verify.json")["valid"]
        ok={}; skips={}; hashes={}; match=None
        for i in range(6):
            panel=f"held.{i}.json"; q=d/f"{step}.{i}.eval.json"
            r=rd(q); ident=r["identity"]
            assert ident["run_id"]==f"mol-pointer-composition-{seed}-b70"
            assert ident["config"]["seed"]==seed and ident["step"]==step and ident["tokens_seen"]==step*96
            assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
            assert r["answers"]["sha256"]==h(panel) and (match is None or match==ident)
            match=ident
            assert {x["id"] for x in rd(panel)["items"]}=={x["id"] for x in r["answers"]["items"]} and len(r["answers"]["items"])==1152
            for x in r["answers"]["items"]:
                k=x["id"]; assert k not in ok and x["accepted"]==truth[k]["accepted"] and x["category"]==truth[k]["category"]
                ok[k]=x["correct"]; skips[k]=x["normalized_answer"]=="skip"
            hashes[str(q)]=h(q)
        assert set(ok)==set(truth)
        by={}
        for scope in scopes:
            parts=[g["items"] for g in groups if g["scope"]==scope]
            assert len(parts)==16
            by[scope]={"strict":sum(all(ok[i] for i in group) for group in parts),
                       "correct_items":sum(ok[i] for group in parts for i in group),
                       "skips":sum(skips[i] for group in parts for i in group),"items":sum(map(len,parts)),"groups":16}
        res[step]={"scopes":by,"checkpoint_sha256":match["checkpoint_sha256"],"eval_sha256":hashes}
        print(seed,step,{k:[x["strict"],x["skips"]] for k,x in by.items()},flush=True)
    out["runs"][seed]={"trajectory":res,"qualified":all(x["strict"]>=15 for x in res[1024]["scopes"].values())}
out["passed_both"]=all(x["qualified"] for x in out["runs"].values())
Path("result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
COMPOSE_EOF
cat > operand-replay.py <<'COMPOSE_EOF'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
proto=load("protocol.json"); result=load("result.json")
groups=load("groups.json")
truth={}
for i in range(6):
    f=f"held.{i}.json"; assert h(f)==proto["files"][f]
    for r in load(f)["items"]: truth[r["id"]]=r
assert len(truth)==6912
def combine(x,y):
    if x not in {"pass","fail","skip"} or y not in {"pass","fail","skip"}: return "invalid"
    if "fail" in (x,y): return "fail"
    if "skip" in (x,y): return "skip"
    return "pass"
def operands(j): return [j.rsplit(":",1)[0]+":"+x for x in ("A","B")]
replay=dict(schema_version=1,notes="Posthoc join of the frozen A/B generations from the same context, followed by a deterministic AND over possible outcomes. Requires two model calls per context; costs and selector reliability are not measured.",source_result_sha256=h("result.json"),runs={})
for seed in (619,773):
    replay["runs"][seed]={}
    for step in (128,512,1024):
        snap=result["runs"][str(seed)]["trajectory"][str(step)]
        for f,d in snap["eval_sha256"].items(): assert h(f)==d
        rows={}
        for f in snap["eval_sha256"]:
            for r in load(f)["answers"]["items"]:
                assert r["id"] not in rows and r["accepted"]==truth[r["id"]]["accepted"]
                rows[r["id"]]=r["normalized_answer"]
        assert rows.keys()==truth.keys()
        scores={}
        wrong=Counter(); patterns=Counter()
        for scope in ("both-pass","both-fail","both-short","both-missing"):
            d=[r["items"] for r in groups if r["scope"]==scope]
            direct={}; joined={}
            for j in (i for a in d for i in a):
                pred=rows[j]
                want=truth[j]["accepted"][0]
                a,b=operands(j)
                got=combine(rows[a],rows[b])
                direct[j]=pred==want
                joined[j]=got==want
                if scope=="both-short":
                    oracle_a,oracle_b=[truth[k]["accepted"][0] for k in (a,b)]
                    isleft=oracle_a=="fail"
                    assert (oracle_a,oracle_b) in (("fail","skip"),("skip","fail"))
                    side="left-fails" if isleft else "right-fails"
                    patterns[side]+=1
                    if not direct[j]:
                        wrong[f"{side}:{pred if pred in {'pass','fail','skip'} else 'other'}"]+=1
                        if joined[j]: wrong["fixed_by_join"]+=1
            scores[scope]={"direct_items":sum(direct.values()),"joined_items":sum(joined.values()),
                           "direct_strict":sum(all(direct[j] for j in part) for part in d),
                           "joined_strict":sum(all(joined[j] for j in part) for part in d),"worlds":len(d),"items":sum(map(len,d))}
            assert scores[scope]["direct_strict"]==snap["scopes"][scope]["strict"]
        replay["runs"][seed][step]={"scopes":scores,"short_circuit_population":patterns,"short_circuit_errors":wrong}
        print(seed,step,scores["both-short"],wrong,flush=True)
Path("operand-replay.json").write_text(json.dumps(replay,indent=2,sort_keys=True)+"\n")
COMPOSE_EOF

"$PY" build.py "$TOKENIZER"
klab config derive "$SELECTIVITY/base.yaml" --set 'name="mol-pointer-composition"' \
  --set "dataset.cache_dir=\"$D/prepared\"" --set "dataset.train_path=\"$D/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/validation.jsonl\"" \
  --set dataset.train_max_documents=13824 --set dataset.validation_max_documents=3456 \
  --set dataset.train_max_tokens=1769473 --set dataset.validation_max_tokens=442369 \
  --set training.seq_len=128 --output base.yaml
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
"$PY" operand-replay.py
~~~

## Targeted exposure replay

The weights are source-row multiplicities, not loss weights. The
ordinary condition duplicates every source row. The targeted
condition keeps all distinct rows and changes 640 duplicate slots.
In each slot it replaces a determinate false conjunction with a
same-context short-circuit false; only the other branch's selector
changes from its passing row to U. Validation and held groups remain
unchanged. A separate exposure audit uses the applied checkpoint
cursor, not nominal corpus percentages.

~~~sh
cd "$D"
mkdir short-weighting
cd short-weighting
export KLAB_WORK_DIR="$PWD/lab"
cat > build.py <<'COMPOSE_EOF'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json, shutil, sys
from tokenizers import Tokenizer
base=Path(sys.argv[1])
tok=Tokenizer.from_file(sys.argv[2])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(Path(p).read_text())
def emit(x): return json.dumps(x,sort_keys=True)+"\n"
p=rd(base/"protocol.json")
assert all(h(base/f)==v for f,v in p["files"].items())
raw=(base/"train.jsonl").read_text().splitlines(keepends=True)
assert len(raw)==len(set(raw))==13824
def branch(a,b,m):
    x,y=a.split()[2],b.split()[2]
    return {"L":x,"R":y,"U":x if x==y else "skip"}[m]
def parts(txt):
    lh,a,b,x,rh,c,d,y,q=txt.splitlines()
    return (a,b,x.split()[1]),(c,d,y.split()[1]),q
repl={}; count=Counter()
for line in raw:
    r=json.loads(line)
    prompt,answer=[m["content"] for m in r["messages"]]
    left,right,judge=parts(prompt)
    if judge!="Judge: C":continue
    l,rr=branch(*left),branch(*right)
    if (l,rr) not in (("fail","skip"),("skip","fail")):continue
    assert answer=="fail"
    side=0 if l=="skip" else 1
    target_branch=(left,right)[side]
    a,b,m=target_branch
    assert m=="U" and {a.split()[2],b.split()[2]}=={"pass","fail"}
    good="L" if a.split()[2]=="pass" else "R"
    new=prompt.splitlines()
    ix=3 if side==0 else 7
    assert new[ix]=="Select: U"
    new[ix]="Select: "+good
    donor="\n".join(new)
    r["messages"][0]["content"]=donor
    donor_row=emit(r)
    assert donor_row not in repl
    x,y=[tok.encode(s+"\nResult: fail",add_special_tokens=False).ids for s in (prompt,donor)]
    assert len(x)==len(y) and x[-2:]==y[-2:] and sum(a!=b for a,b in zip(x,y))==1
    repl[donor_row]=line
    count["unknown-left" if side==0 else "unknown-right"]+=1
assert len(repl)==len(set(repl.values()))==640 and count=={"unknown-left":320,"unknown-right":320}
assert set(repl)|set(repl.values()) <= set(raw) and not set(repl)&set(repl.values())
ordinary=[s for row in raw for s in (row,row)]
weighted=[s for row in raw for s in (row,repl.get(row,row))]
assert len(ordinary)==len(weighted)==27648 and set(ordinary)==set(weighted)==set(raw)
assert sum(x!=y for x,y in zip(ordinary,weighted))==640
assert Counter(Counter(weighted).values())=={1:640,3:640,2:12544}
for arm,items in (("ordinary",ordinary),("weighted",weighted)):
    out=Path(arm); out.mkdir()
    (out/"train.jsonl").write_text("".join(items))
    shutil.copyfile(base/"validation.jsonl",out/"validation.jsonl")
common=["groups.json",*(f"held.{i}.json" for i in range(6))]
for f in common: shutil.copyfile(base/f,f)
p["parent_protocol_sha256"]=h(base/"protocol.json")
p["protocol_variant"]="Composition short-circuit weighting, without deleting cases. Preserve each verified context, label, and total budget."
p["training_rows_per_arm"]=27648
p["distinct_training_rows"]=13824
p["changed_rows"]=640
p["target_weights"]={"ordinary":2,"weighted":3,"funded_by_donor_weight":1,"donor":"same context, same conjunction fail, move the unresolved selector to its pass row so both operands become determinate"}
p["gate"]="No promotion unless the weighted arm gets >=15/16 worlds in all six scopes at 1024 in both seeds and improves short-circuit stability across 512 and 1024 against its matched ordinary arm without a regression."
p["files"]={f:h(f) for f in common+[f"{arm}/{s}.jsonl" for arm in ("ordinary","weighted") for s in ("train","validation")]}
Path("protocol.json").write_text(emit(p))
COMPOSE_EOF
cat > audit.py <<'COMPOSE_EOF'
from pathlib import Path
from hashlib import sha256
import numpy as np,json,sys
from tokenizers import Tokenizer
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
tok=Tokenizer.from_file(sys.argv[1])
p=json.loads(Path("protocol.json").read_text())
assert all(h(f)==digest for f,digest in p["files"].items())
cache={a:next(Path(a,"prepared").glob("*/manifest.json")).parent for a in ("ordinary","weighted")}
out={"protocol_sha256":h("protocol.json")}
for name,n,k in (("train",27648,640),("validation",3456,0)):
    b,c=[np.load(cache[a]/f"{name}.npy") for a in cache]
    x,y=[np.load(cache[a]/f"{name}_supervision.npy") for a in cache]
    assert all(len(z)==n*128+1 for z in (b,c,x,y))
    assert np.array_equal(x,y) and np.array_equal(b[x.astype(bool)],c[y.astype(bool)]) and int(x.sum())==n*3
    diff=(b[:-1].reshape(n,128)!=c[:-1].reshape(n,128)).sum(axis=1)
    assert int((diff==1).sum())==k and int((diff==0).sum())==n-k
    for a,packed in zip(cache,(b,c)):
        for i,line in enumerate(Path(a,f"{name}.jsonl").read_text().splitlines()):
            q,z=[m["content"] for m in json.loads(line)["messages"]]
            ids=tok.encode(q+"\nResult: "+z,add_special_tokens=False).ids
            assert packed[i*128:i*128+len(ids)].tolist()==ids
    out[name]=dict(rows=n,changed_rows=k,targets=n*3,packed_sha256={a:h(c/f"{name}.npy") for a,c in cache.items()},
                   supervision_sha256=h(cache["ordinary"]/f"{name}_supervision.npy"))
Path("pack-audit.json").write_text(json.dumps(out,sort_keys=True)+"\n")
COMPOSE_EOF
cat > launch.sh <<'COMPOSE_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
test -f READY
K=$PY
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=(); device=0
for seed in 619 773; do for arm in ordinary weighted; do
 (
  set -e
  d="$PWD/seed-$seed/$arm"
  export KLAB_WORK_DIR="$d/lab" ZE_AFFINITY_MASK=$device
  run="mol-composition-dose-$arm-$seed-b70"
  k train "$d/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 128 512 1024; do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$d/runs/$run/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1"
    k checkpoint verify "$1" --json > "$d/$step.verify.json"
  done
 ) &
 pids+=("$!"); device=$((device+1))
done; done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
date -u +%FT%TZ > TRAINED
for seed in 619 773; do for arm in ordinary weighted; do
 for step in 128 512 1024; do
  d="$PWD/seed-$seed/$arm"
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$d/runs/mol-composition-dose-$arm-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3 4 5; do printf '%s %s %s %s %s\n' "$seed" "$arm" "$step" "$1" "$i"; done
 done
done; done | xargs -n5 -P8 bash -c '
set -e
k=$0; seed=$1; arm=$2; step=$3; cp=$4; i=$5
d="$PWD/seed-$seed/$arm"; export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-composition-dose-$arm-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
COMPOSE_EOF
cat > collect.py <<'COMPOSE_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
def rd(s): return json.loads(Path(s).read_text())
def h(s): return sha256(Path(s).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==s for f,s in p["files"].items())
groups=rd("groups.json")
scopes=tuple(p["per_world_scope"])
assert len(groups)==96 and set(Counter(x["scope"] for x in groups).values())=={16}
def atom(linepair,selector):
    x,y=[a.split()[2] for a in linepair]
    return {"L":x,"R":y,"U":x if x==y else "skip"}[selector]
truth={}
uncomposed={}
for j in range(6):
    for x in rd(f"held.{j}.json")["items"]:
        l,a,b,s,r,c,d,t,judge,end=x["prompt"].splitlines()
        assert l=="Left:" and r=="Right:" and end=="Result:"
        u,v=atom((a,b),s.split()[1]),atom((c,d),t.split()[1])
        conjunction="fail" if "fail" in (u,v) else "skip" if "skip" in (u,v) else "pass"
        answer={"A":u,"B":v,"C":conjunction}[judge.split()[1]]
        assert x["accepted"]==[answer] and x["id"] not in truth
        truth[x["id"]]=x
        uncomposed[x["id"]]=(u,v)
assert len(truth)==6912
assert all(len(g["items"])==p["per_world_scope"][g["scope"]] for g in groups)
# A model that refuses whenever either operand is indeterminate is a strict failure on every short-circuit group.
assert all(truth[r]["accepted"]==["fail"] and "skip" in uncomposed[r] for g in groups if g["scope"]=="both-short" for r in g["items"])
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),"oracle":{"items_correct":len(truth),"groups_correct":len(groups)},"runs":{}}
for seed in p["seeds"]:
  for arm in ("ordinary","weighted"):
      d=Path(f"seed-{seed}")/arm
      res={}
      for step in p["checkpoints"]:
          assert rd(d/f"{step}.verify.json")["valid"]
          ok={}; skips={}; hashes={}; match=None
          for i in range(6):
              panel=f"held.{i}.json"; q=d/f"{step}.{i}.eval.json"
              r=rd(q); ident=r["identity"]
              assert ident["run_id"]==f"mol-composition-dose-{arm}-{seed}-b70"
              assert ident["config"]["seed"]==seed and ident["step"]==step and ident["tokens_seen"]==step*96
              assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
              assert r["answers"]["sha256"]==h(panel) and (match is None or match==ident)
              match=ident
              assert {x["id"] for x in rd(panel)["items"]}=={x["id"] for x in r["answers"]["items"]} and len(r["answers"]["items"])==1152
              for x in r["answers"]["items"]:
                  k=x["id"]; assert k not in ok and x["accepted"]==truth[k]["accepted"] and x["category"]==truth[k]["category"]
                  ok[k]=x["correct"]; skips[k]=x["normalized_answer"]=="skip"
              hashes[str(q)]=h(q)
          assert set(ok)==set(truth)
          by={}
          for scope in scopes:
              parts=[g["items"] for g in groups if g["scope"]==scope]
              assert len(parts)==16
              by[scope]={"strict":sum(all(ok[i] for i in group) for group in parts),
                         "correct_items":sum(ok[i] for group in parts for i in group),
                         "skips":sum(skips[i] for group in parts for i in group),"items":sum(map(len,parts)),"groups":16}
          res[step]={"scopes":by,"checkpoint_sha256":match["checkpoint_sha256"],"eval_sha256":hashes}
          print(seed,arm,step,{k:[x["strict"],x["skips"]] for k,x in by.items()},flush=True)
      out["runs"][f"{seed}/{arm}"]={"trajectory":res,"qualified":all(x["strict"]>=15 for x in res[1024]["scopes"].values())}
for seed in p["seeds"]:
    weights=[]
    for a in ("ordinary","weighted"):
        q=rd(f"seed-{seed}/{a}/0.verify.json")
        assert q["valid"]
        weights.append([x["sha256"] for x in q["files"] if x["name"].endswith(".safetensors")])
    assert len(weights[0])==1 and weights[0]==weights[1]
    out.setdefault("initial_weights_sha256",{})[seed]=weights[0][0]
    for a in ("ordinary","weighted"):
        r=out["runs"][f"{seed}/{a}"]
        r["stable_short"]=all(r["trajectory"][i]["scopes"]["both-short"]["strict"]>=15 for i in (512,1024))
        r["stable_other"]=all(x["strict"]>=15 for i in (512,1024) for k,x in r["trajectory"][i]["scopes"].items() if k!="both-short")
out["promotion_gate"]=all(out["runs"][f"{seed}/weighted"]["qualified"] and out["runs"][f"{seed}/weighted"]["stable_short"] and out["runs"][f"{seed}/weighted"]["stable_other"] for seed in p["seeds"]) and any(not out["runs"][f"{seed}/ordinary"]["stable_short"] for seed in p["seeds"])
Path("result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
COMPOSE_EOF
cat > short-exposure.py <<'COMPOSE_EOF'
from pathlib import Path
from hashlib import sha256
import json, numpy as np, sys
from tokenizers import Tokenizer
from klab.data.packing import epoch_order
tok=Tokenizer.from_file(sys.argv[1])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(Path(p).read_text())
def atom(b):
    x,y=[z.split()[2] for z in b[1:3]]
    return {"L":x,"R":y,"U":x if x==y else "skip"}[b[3].split()[1]]
p=rd("protocol.json")
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"source":"Native epoch_order reconstructed from each applied checkpoint cursor; hashes and 3 applied targets per row verified.","runs":{}}
for arm in ("ordinary","weighted"):
    raw=Path(arm,"train.jsonl")
    assert h(raw)==p["files"][str(raw)]
    rows=[]; short=[]; side=[]; token_rows=[]
    for line in raw.read_text().splitlines():
        a,b=[m["content"] for m in json.loads(line)["messages"]]
        z=a.splitlines()
        x,y=atom(z[:4]),atom(z[4:8])
        rows.append(a)
        short.append(z[8]=="Judge: C" and (x,y) in (("fail","skip"),("skip","fail")))
        side.append("left-fails" if x=="fail" else "right-fails")
        token_rows.append(tok.encode(a+"\nResult: "+b,add_special_tokens=False).ids)
    N=len(rows)
    assert len(set(rows))==13824 and N==27648
    assert sum(short)==(1280 if arm=="ordinary" else 1920)
    for seed in (619,773):
        run,=list(Path(f"seed-{seed}",arm,"runs").glob("mol-composition-dose-*"))
        data=run/"data/train.npy"; mask=run/"data/train_supervision.npy"
        arr=np.load(data); masks=np.load(mask)
        assert len(arr)==len(masks)==N*128+1
        for i,t in enumerate(token_rows):
            assert arr[i*128:i*128+len(t)].tolist()==t and int(masks[i*128:(i+1)*128].sum())==3
        df,mf=h(data),h(mask)
        snaps={}
        for checkpoint in sorted((run/"checkpoints").glob("step_*")):
            manifest=rd(checkpoint/"manifest.json")
            e=manifest["exposure"]; c=e["cursor"]; step=manifest["step"]
            assert e["protocol"]["shuffle_seed"]==seed and e["supply"]["eligible_blocks"]==N
            assert e["protocol"]["identities"]["train_tokens_sha256"]==df and e["protocol"]["identities"]["supervision_sha256"]==mf
            order=[int(v) for z in range(c["epoch"]+1) for v in epoch_order(N,seed,z)[:c["next_block"] if z==c["epoch"] else N]]
            assert len(order)==step*32 and e["committed_supervised_targets"]==manifest["tokens_seen"]==len(order)*3
            hit=[x for x in order if short[x]]
            snaps[step]={"applied_targets":manifest["tokens_seen"],"short_rows":len(hit),"distinct_short":len({rows[i] for i in hit}),
                         "left_fails":sum(side[i]=="left-fails" for i in hit),"right_fails":sum(side[i]=="right-fails" for i in hit)}
        out["runs"][f"{seed}/{arm}"]=snaps
        print(seed,arm,{s:snaps[s] for s in (512,1024)},flush=True)
Path("short-exposure.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
COMPOSE_EOF

"$PY" build.py "$D" "$TOKENIZER"
for arm in ordinary weighted; do
  cell="$PWD/$arm"
  klab config derive "$D/base.yaml" --set "name=\"mol-composition-dose-$arm\"" \
    --set "dataset.train_path=\"$cell/train.jsonl\"" \
    --set "dataset.validation_path=\"$cell/validation.jsonl\"" \
    --set "dataset.cache_dir=\"$cell/prepared\"" --set dataset.train_max_documents=27648 \
    --set dataset.train_max_tokens=3538945 --output "$cell/base.yaml"
  klab config validate "$cell/base.yaml" --kind run
  klab data prepare "$cell/base.yaml" --cold-verify
  for seed in 619 773; do
    run="$PWD/seed-$seed/$arm"
    mkdir -p "$run"
    klab config derive "$cell/base.yaml" --set "seed=$seed" \
      --set "logging.root_dir=\"$run/runs\"" --output "$run/run.yaml"
  done
done
"$PY" audit.py "$TOKENIZER"
date -u +%FT%TZ > READY
bash launch.sh
"$PY" short-exposure.py "$TOKENIZER"
~~~

Keep the native arrays, checkpoints and per-item reports in scratch.
Git holds only reproducible recipes and compact results.

## Frozen OR control

Run from the original composition scratch after the main readout.
The checkpoints were selected for qualified AND, not for performance
on the new D marker. This uses CPU evaluation only; there is no new
training. The exact external controls reuse the saved predictions.

~~~sh
cd "$D"
mkdir or-cold
cd or-cold
cat > build.py <<'OR_EOF'
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import json
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
truth={}
proto=load("../protocol.json")
for i in range(6):
    p=f"../held.{i}.json"
    assert h(p)==proto["files"][f"held.{i}.json"]
    for r in load(p)["items"]: truth[r["id"]]=r
def mirror(z):
    return "".join({"p":"f","f":"p"}.get(c,c) if i<2 else c for i,c in enumerate(z))
def invert(s): return {"pass":"fail","fail":"pass","skip":"skip"}.get(s,"invalid")
def or_answer(a,b): return "pass" if "pass" in (a,b) else "skip" if "skip" in (a,b) else "fail"
groups=defaultdict(list); items=[]
for k,row in sorted(truth.items()):
    w,u,v,m=k.split(":")
    if m!="C": continue
    a,b=[truth[f"{w}:{u}:{v}:{x}"]["accepted"][0] for x in ("A","B")]
    want=or_answer(a,b)
    d=f"{w}:{mirror(u)}:{mirror(v)}:C"
    assert want==invert(truth[d]["accepted"][0])
    key="or-"+k
    label=("short" if "skip" in (a,b) else "pass") if want=="pass" else ("missing" if want=="skip" else "fail")
    text=row["prompt"]
    assert text.endswith("Judge: C\nResult:")
    text=text.removesuffix("Judge: C\nResult:")+"Judge: D\nResult:"
    items.append(dict(row,id=key,prompt=text,accepted=[want],category=label))
    groups[w,label].append([key,k,d])
assert len(items)==2304 and len(groups)==64
for j in (0,1):
    Path(f"or.{j}.json").write_text(json.dumps(dict(schema_version=1,split="development",name=f"or-cold-{j}",max_new_tokens=6,items=items[j*1152:(j+1)*1152]),sort_keys=True)+"\n")
Path("or-groups.json").write_text(json.dumps([dict(world=w,scope=s,items=x) for (w,s),x in sorted(groups.items())],sort_keys=True)+"\n")

OR_EOF
cat > collect.py <<'OR_EOF'
from pathlib import Path
from hashlib import sha256
import json
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def neg(s): return {"pass":"fail","fail":"pass","skip":"skip"}.get(s,"invalid")
def use_or(a,b): return "invalid" if {a,b}-{"pass","fail","skip"} else "pass" if "pass" in (a,b) else "skip" if "skip" in (a,b) else "fail"
p=load("../result.json"); g=load("or-groups.json")
out={"schema_version":1,"frozen":True,"source_result_sha256":h("../result.json"),"or_groups_sha256":h("or-groups.json"),
     "status":"Matched cold evaluation with a previously unsupervised operation marker and exact external controls. This is not a zero-shot natural-language test or evidence of easy adaptation.", "cells":{}}
for seed,step in ((619,1024),(773,512)):
    orig={}
    n=p["runs"][str(seed)]["trajectory"][str(step)]
    for f,d in n["eval_sha256"].items():
        assert h("../"+f)==d
        for x in load("../"+f)["answers"]["items"]: orig[x["id"]]=x["normalized_answer"]
    cold={}; refs={}
    for i in (0,1):
        f=f"{seed}.{i}.eval.json"; panel=f"or.{i}.json"
        r=load(f)
        refs[f]=h(f)
        assert r["identity"]["checkpoint_sha256"]==n["checkpoint_sha256"] and r["answers"]["sha256"]==h(panel)
        truth={x["id"]:x for x in load(panel)["items"]}
        assert len(r["answers"]["items"])==len(truth)==1152
        for x in r["answers"]["items"]:
            k=x["id"]; assert k in truth and k not in cold and truth[k]["accepted"]==x["accepted"] and truth[k]["category"]==x["category"]
            cold[k]=x["correct"],x["accepted"][0]
    out["cells"][seed]={"checkpoint_step":step,"native_or_evals":refs,"scopes":{}}
    for scope in ("pass","fail","short","missing"):
        groups=[z["items"] for z in g if z["scope"]==scope]; assert len(groups)==16
        passmap={}
        for rows in groups:
            for k,o,d in rows:
                a,b=[orig[o.rsplit(":",1)[0]+":"+x] for x in ("A","B")]
                yes,truth=cold[k]
                passmap[k]=yes,neg(orig[d])==truth,use_or(a,b)==truth
        out["cells"][seed]["scopes"][scope]={key:{"strict":sum(all(passmap[k][i] for k,_,_ in rows) for rows in groups),
             "items_correct":sum(passmap[k][i] for rows in groups for k,_,_ in rows),"worlds":16} for i,key in enumerate(("direct_new_marker","demorgan_reuse","typed_operand_or"))}
    print(seed,{k:[t["strict"] for t in v.values()] for k,v in out["cells"][seed]["scopes"].items()},flush=True)
Path("result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")

OR_EOF
"$PY" build.py
for seed in 619 773; do
  if [ "$seed" = 619 ]; then step=1024; else step=512; fi
  run="mol-pointer-composition-$seed-b70"
  runs="$D/seed-$seed/runs"
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1; do
    KLAB_WORK_DIR="$PWD/lab-$seed" klab eval "$run" --runs-dir "$runs" \
      --checkpoint "$1" --backend cpu --answers "$PWD/or.$i.json" > "$seed.$i.eval.json"
  done
done
"$PY" collect.py
~~~
