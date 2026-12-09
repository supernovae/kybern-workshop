# Rebuild the receipt-ID comparison

Use Model Lab commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe,
the pinned lookup tokenizer, and a verified native XPU BF16 runtime
profile. Materialize the baseline configuration and tokenizer inputs
using the [original receipt recipe](../receipt-binding/REPRODUCE.md)
through native preparation. No checkpoint from its trained model is
needed to train this comparison.

Set `ORIGINAL` to that scratch directory, `TOKENIZER` to the pinned
JSON, `PROFILE` to the profile YAML (logical device 0),
`PY` to its Python, and `D` to a new absolute scratch directory.
The launch block below uses three free B70s, with ordinal masks 0, 1
and 2. Match those to your available cards.

~~~sh
set -euo pipefail
: "${ORIGINAL:?Set original receipt scratch directory}"
: "${TOKENIZER:?Set pinned tokenizer JSON}"
: "${PROFILE:?Set profile YAML}"
: "${PY:?Set XPU runtime Python}"
: "${D:?Set a new absolute scratch directory}"
mkdir -p "$D"
cd "$D"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 KLAB_WORK_DIR="$D/lab"
klab() { "$PY" -m klab "$@"; }

cat > build.py <<'PYCODE'
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import json, re, sys
import numpy as np
from tokenizers import Tokenizer

root=Path(".")
tokfile=Path(sys.argv[1])
def digest(p): return sha256(p.read_bytes()).hexdigest()
assert digest(tokfile)=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
tok=Tokenizer.from_file(str(tokfile))
@lru_cache(None)
def ids(s): return tuple(tok.encode(s,add_special_tokens=False).ids)
def line(obj): return json.dumps(obj,sort_keys=True)+"\n"
def write(path,obj): path.write_text(line(obj))

keys=list(product(range(8),repeat=2))
pairs=list(combinations(keys,2))
prior=set()
for shared in (False,True):
    ps=[(a,b) for a,b in pairs if (a[0]==b[0])==shared]
    Random(20261209191+shared).shuffle(ps)
    prior.update(ps[:112])
assert len(prior)==224

pools={d:[(a,b) for a,b in pairs if (a,b) not in prior and a[d]==b[d]] for d in (0,1)}
for proposal in range(100):
    cuts={split:[] for split in ("train","validation","held")}
    for same,ps in pools.items():
        ps=ps.copy()
        Random(2026120907+same+2*proposal).shuffle(ps)
        for name,a,b in (("held",0,32),("validation",32,48),("train",48,112)):
            cuts[name].extend(ps[a:b])
    if len({k for p in cuts["train"] for k in p})==64: break
else: raise ValueError("No split meets the familiar-alias control")
assert [len(cuts[x]) for x in ("train","validation","held")]==[128,32,64]
all_pairs={p for ps in cuts.values() for p in ps}
assert len(all_pairs)==224 and not all_pairs & prior
assert all(sum(a[0]==b[0] for a,b in ps)==len(ps)//2 for ps in cuts.values())
print("Fresh split proposal",proposal,"pool sizes",list(map(len,pools.values())),flush=True)

words=sorted(w[1:] for w in tok.get_vocab() if w.startswith(chr(288)) and re.fullmatch(r"[a-z]{1,8}",w[1:]) and w[1:] not in {"pass","fail","tag","record","checkpoint","result"})
words=[w for w in words if len(ids(" "+w))==1]
chosen=Random(20261209641).sample(words,81)
aliases, left, right, pad = dict(zip(keys,chosen[:64])), chosen[64:72],chosen[72:80],chosen[80]
codes={
    "atomic_first":{k:(aliases[k],pad) for k in keys},
    "atomic_second":{k:(pad,aliases[k]) for k in keys},
    "compound":{k:(left[k[0]],right[k[1]]) for k in keys},
}
tokens={arm:{k:ids(" "+" ".join(words)) for k,words in code.items()} for arm,code in codes.items()}
assert all(len(set(t.values()))==64 and all(len(v)==2 for v in t.values()) for t in tokens.values())

def prompt(a,b,recent,query,tag,arm):
    code=codes[arm]
    a0,a1=(f"Record: {' '.join(code[k])} {y} {'A' if k==recent else 'B'}" for k,y in (a,b))
    return f"{a0}\n{a1}\nCheckpoint: {' '.join(code[query])}\nTag: {tag}"

for arm in codes: (root/arm).mkdir(exist_ok=True)
groups={}
protocol={"schema_version":1,"seed":619,"valid_steps":[512,1024,1536],"targets_per_step":96,
    "scope":"Matched single-informative-token at each slot versus a two-informative-token compound; distinct token vocabularies are a limitation; no claim of a universal token-count threshold.",
    "gate":"At 1536, >=58/64 strict on agreement and on conflict (equivalently report both 32-pair strata separately, where one field alone is ambiguous), and >=29/32 strict in each shared-slot conflict stratum for any arm described as qualified.",
    "decisions":"Both atomic placements dominate compound: candidate bottleneck is the compound representation in this assay. Only one placement: position-sensitive, no general simplification claim. Compound qualifies: ID matching is learnable here; do not blame compound syntax alone. None qualify: close the current direct-ID recipe; no abstention experiment from it.",
    "tokenizer_sha256":digest(tokfile),"split_proposal":proposal,"order_seed":20261209642,
    "pairs_sha256":{s:sha256(line(ps).encode()).hexdigest() for s,ps in cuts.items()},
    "alias_map_sha256":sha256(line(chosen).encode()).hexdigest(),"splits":{}}
for split, ps in cuts.items():
    items={a:[] for a in codes}
    matrix={a:[] for a in codes}
    masks=[]
    for scene,(p,q) in enumerate(ps):
        same="shared-first" if p[0]==q[0] else "shared-second"
        assert sum(x==y for x,y in zip(p,q))==1
        pairs_by_out={}
        for rev,yp,yq,n,qi,tag in product((0,1),("pass","fail"),("pass","fail"),(0,1),(0,1),("A","B")):
            a,b=[(p,yp),(q,yq)][::(-1 if rev else 1)]
            query=(p,q)[qi]
            y=(yp,yq)[qi]
            recent=(p,q)[n]
            scope="agree" if yp==yq else "opposite"
            cid=f"{scene}:{rev}:{yp}:{yq}:{n}:{qi}:{tag}"
            idx=None
            bytes0=None
            for variant in codes:
                prm=prompt(a,b,recent,query,tag,variant)
                pre=ids(prm+"\nResult:")
                full=ids(prm+"\nResult: "+y)
                pieces=prm.splitlines()
                start=(len(ids("Record:")),len(ids(pieces[0]+"\nRecord:")),len(ids("\n".join(pieces[:2])+"\nCheckpoint:")))
                for pos,key in zip(start,(a[0],b[0],query)):
                    assert full[pos:pos+2]==tokens[variant][key],(pos,key,variant,full)
                assert full[:len(pre)]==pre and full[len(pre):] in [(959,472),(339,867)] and len(full)<63
                slot={j for i in start for j in (i,i+1)}
                normal=tuple(-1 if j in slot else v for j,v in enumerate(full))
                assert bytes0 is None or bytes0==normal
                bytes0=normal
                if split=="held": payload=dict(id=cid,kind="text",category=f"{same}-{scope}",prompt=prm+"\nResult:",accepted=[y])
                else: payload=dict(format_version=2,loss_mode="assistant_only",messages=[dict(role="user",content=prm),dict(role="assistant",content=y)])
                items[variant].append(payload)
                matrix[variant].append(full)
                idx=len(pre)
            assert idx is not None
            masks.append(idx)
            if split=="held": groups.setdefault((scene,same,scope),[]).append(cid)
            if scope=="opposite":
                key=(rev,yp,yq,n,tag)
                pairs_by_out.setdefault(key,[]).append(y)
                # The matching coordinate by itself ties on every case whose foil shares that coordinate.
                i=0 if same=="shared-first" else 1
                assert tokens["compound"][a[0]][i]==tokens["compound"][b[0]][i]==tokens["compound"][query][i]
        assert len(pairs_by_out)==16 and all(set(a)=={"pass","fail"} for a in pairs_by_out.values())
    order=list(range(len(masks)))
    if split=="train": Random(protocol["order_seed"]).shuffle(order)
    for arm,rows in items.items():
        assert len(rows)==len({m[:start] for m,start in zip(matrix[arm],masks)})==64*len(ps)
        assert Counter(row[-2:] for row in matrix[arm])=={(959,472):len(rows)//2,(339,867):len(rows)//2}
        d=root/arm
        if split=="held":
            for i in range(4):
                write(d/f"held.{i}.json",dict(schema_version=1,name=f"receipt-ids-{arm}-{i}",split="development",items=rows[i*1024:(i+1)*1024],max_new_tokens=6))
        else:
            (d/f"{split}.jsonl").write_text("".join(line(rows[i]) for i in order))
    protocol["splits"][split]={"worlds":len(ps),"rows":len(masks),"shared_first":len(ps)//2,"shared_second":len(ps)//2}
assert len(groups)==128 and all(len(g)==32 for g in groups.values())
write(root/"groups.json",[dict(world=n,stratum=s,scope=k,items=g) for (n,s,k),g in sorted(groups.items())])
protocol["input_sha256"]={str(p):digest(p) for a in codes for p in sorted((root/a).glob("*.json*"))}
protocol["groups_sha256"]=digest(root/"groups.json")
write(root/"protocol.json", protocol)
print("Passed the balanced-label, held-pair, single-slot-shortcut and token-layout checks.",flush=True)
PYCODE
"$PY" build.py "$TOKENIZER"

for arm in atomic_first atomic_second compound; do
  work="$D/$arm"
  klab config derive "$ORIGINAL/run.yaml" \
    --set "name=\"mol-receipt-ids-$arm\"" \
    --set "dataset.cache_dir=\"$work/prepared\"" \
    --set "dataset.train_path=\"$work/train.jsonl\"" \
    --set "dataset.validation_path=\"$work/validation.jsonl\"" \
    --set "logging.root_dir=\"$work/runs\"" --output "$work/run.yaml"
  klab config validate "$work/run.yaml" --kind run
  klab data prepare "$work/run.yaml" --cold-verify
done

cat > audit.py <<'PYCODE'
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
from tokenizers import Tokenizer

tok=Tokenizer.from_file(sys.argv[1])
def ids(s): return tok.encode(s,add_special_tokens=False).ids
def digest(p): return sha256(p.read_bytes()).hexdigest()
root=Path(".")
arms=("atomic_first","atomic_second","compound")
p=json.loads(Path("protocol.json").read_text())
assert all(digest(Path(f))==h for f,h in p["input_sha256"].items())
result={"protocol_sha256":digest(Path("protocol.json")),"splits":{}}
for split,n in (("train",8192),("validation",2048)):
    report={}
    reference=None
    for arm in arms:
        d=root/arm
        manifest,=list((d/"prepared").glob("*/manifest.json"))
        t,m=(np.load(manifest.parent/(split+s)) for s in (".npy","_supervision.npy"))
        assert t.shape==m.shape==(n*64+1,) and int(m.sum())==3*n and not m[-1]
        normal=t.copy()
        for i,l in enumerate((d/f"{split}.jsonl").read_text().splitlines()):
            prompt,ans=[r["content"] for r in json.loads(l)["messages"]]
            full=ids(prompt+"\nResult: "+ans)
            row,mask=t[i*64:(i+1)*64],m[i*64:(i+1)*64]
            assert row[:len(full)].tolist()==full
            assert row[len(full)]==3
            assert np.flatnonzero(mask).tolist()==list(range(len(full)-2,len(full)+1))
            r0,r1,_,_=prompt.splitlines()
            for ix in (len(ids("Record:")),len(ids(r0+"\nRecord:")),len(ids(r0+"\n"+r1+"\nCheckpoint:"))):
                normal[i*64+ix:i*64+ix+2]=-1 if np.issubdtype(normal.dtype,np.signedinteger) else np.iinfo(normal.dtype).max
        if reference is None: reference=(normal,m)
        else: assert np.array_equal(normal,reference[0]) and np.array_equal(m,reference[1])
        report[arm]={"packed_sha256":digest(manifest.parent/f"{split}.npy"),"mask_sha256":digest(manifest.parent/f"{split}_supervision.npy")}
    result["splits"][split]=dict(rows=n,supervised_targets=n*3,arms=report)
Path("pack-audit.json").write_text(json.dumps(result, sort_keys=True)+"\n")
print("Matched native packed rows and answer masks in all three arms.")
PYCODE
"$PY" audit.py "$TOKENIZER"
~~~

Compare the fingerprints to the [recorded pack audit](results/pack-audit.json).
Only the six designated ID token positions can differ within a row.
The three arms use matching document order, full sequence length,
supervision positions and answer tokens.

~~~sh
pids=()
arms=(atomic_first atomic_second compound)
for i in 0 1 2; do
 arm=${arms[i]}
 (
  set -e
  export ZE_AFFINITY_MASK=$i KLAB_WORK_DIR="$PWD/$arm/lab"
  d="$PWD/$arm"
  date -u +%FT%TZ > "$d/START"
  run="mol-receipt-ids-$arm-619-b70"
  klab train "$d/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 512 1024 1536; do
   stem=$(printf 'step_%08d_gen_' "$step")
   set -- "$d/runs/$run/checkpoints/$stem"*
   test "$#" = 1 && test -d "$1"
   klab checkpoint verify "$1" --json > "$d/$step.verify.json"
  done
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
for arm in "${arms[@]}"; do
 for step in 512 1024 1536; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/$arm/runs/mol-receipt-ids-$arm-619-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s\n' "$arm" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; arm=$1; step=$2; cp=$3; i=$4
export KLAB_WORK_DIR="$PWD/$arm/lab"
"$k" -m klab eval "mol-receipt-ids-$arm-619-b70" --runs-dir "$PWD/$arm/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/$arm/held.$i.json" > "$arm/$step.$i.eval.part" 2> "$arm/$step.$i.eval.log"
mv "$arm/$step.$i.eval.part" "$arm/$step.$i.eval.json"
' "$PY"
cat > collect.py <<'PYCODE'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
plan=load("protocol.json")
assert all(h(f)==v for f,v in plan["input_sha256"].items())
assert h("groups.json")==plan["groups_sha256"]
groups=load("groups.json")
assert len(groups)==128 and all(len(g["items"])==32 for g in groups)
expected={i for g in groups for i in g["items"]}
assert len(expected)==4096
arms=("atomic_first","atomic_second","compound")
initial=[]
physical={}
for arm in arms:
    verify=load(f"{arm}/0.verify.json")
    assert verify["valid"] and verify["resume_level"]=="full"
    initial.append([f["sha256"] for f in verify["files"] if f["name"].endswith(".safetensors")])
    for raw in Path(f"{arm}/train.log").read_text().splitlines():
        if not raw.startswith("{"): continue
        obj=json.loads(raw)
        if obj.get("phase")=="training" and obj.get("event")=="started":
            sig=obj["derived"]["runtime_signature"]
            physical[arm]=sig["device_identity"]["physical_device_id"]
            assert sig["backend"]=="xpu" and sig["precision"]=="bf16"
            break
assert len(set(physical.values()))==3 and set(physical)==set(arms),physical
assert len(initial[0])==1 and initial[0]==initial[1]==initial[2],initial
res={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),
     "lab_commit":"6b488cbdbc7796ed57d0d386e35608e60de0acbe","starting_weights_sha256":initial[0][0],"distinct_b70_cards":3,"arms":{}}
for arm in arms:
    arm_out={}
    for step in plan["valid_steps"]:
        ident0=None
        answers={}
        eval_hashes={}
        outs=Counter()
        assert load(f"{arm}/{step}.verify.json")["valid"]
        for i in range(4):
            ref=f"{arm}/held.{i}.json"
            scored=f"{arm}/{step}.{i}.eval.json"
            refobj=load(ref)
            rep=load(scored)
            ident=rep["identity"]
            assert rep["answers"]["sha256"]==h(ref)
            assert ident0 is None or ident0==ident
            ident0=ident
            assert ident["run_id"]==f"mol-receipt-ids-{arm}-619-b70"
            assert ident["step"]==step and ident["tokens_seen"]==96*step
            assert ident["training_runtime"]["backend"]=="xpu" and ident["runtime"]["backend"]=="cpu"
            assert ident["config"]["seed"]==619 and ident["tokenizer_sha256"]==plan["tokenizer_sha256"]
            truth={r["id"]:r for r in refobj["items"]}
            observed=rep["answers"]["items"]
            assert len(observed)==len({r["id"] for r in observed})==len(truth)==1024
            for r in observed:
                j=r["id"]
                assert j not in answers and truth[j]["category"]==r["category"] and truth[j]["accepted"]==r["accepted"]
                ok=r["normalized_answer"] in r["accepted"]
                assert ok==r["correct"]
                answers[j]=ok
                if r["category"].endswith("-opposite"):
                    y=r["normalized_answer"]
                    outs[y if y in {"pass","fail"} else "other"]+=1
            eval_hashes[scored.split("/",1)[1]]=h(scored)
        assert set(answers)==expected
        counts={}
        for scope in ("agree","opposite"):
            for stratum in ("shared-first","shared-second","all"):
                sel=[g["items"] for g in groups if g["scope"]==scope and (stratum=="all" or g["stratum"]==stratum)]
                counts[f"{scope}:{stratum}"]={"strict":sum(all(answers[i] for i in x) for x in sel),
                    "items_correct":sum(answers[i] for x in sel for i in x),"groups":len(sel),"items":32*len(sel)}
        arm_out[str(step)]={"scores":counts,"opposite_outputs":outs,"eval_sha256":eval_hashes,
                "targets":96*step,"checkpoint_sha256":ident0["checkpoint_sha256"]}
    end=arm_out["1536"]["scores"]
    res["arms"][arm]={"steps":arm_out,"qualified":all(end[x]["strict"]>=y for x,y in
       [("agree:all",58),("opposite:all",58),("opposite:shared-first",29),("opposite:shared-second",29)])}
Path("result.json").write_text(json.dumps(res,sort_keys=True,indent=2)+"\n")
for arm,v in res["arms"].items():
    for step,r in v["steps"].items(): print(arm,step,{k:val["strict"] for k,val in r["scores"].items()},r["opposite_outputs"])
    print("GATE",arm,v["qualified"])
PYCODE
"$PY" collect.py
~~~

The readout joins all 4,096 item IDs to 128 predeclared groups and checks
the exact checkpoint, input hashes and target count at each snapshot.
Keep the per-item outputs, packed arrays and checkpoints outside Git.


## Familiar endpoint diagnostic

Run from the same scratch directory after the main collection.

~~~sh
cat > familiar.py <<'PYCODE'
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
import json
def read(p): return json.loads(Path(p).read_text())
def sha(p): return sha256(Path(p).read_bytes()).hexdigest()
arms=("atomic_first","atomic_second","compound")
p=read("protocol.json")
data={}
for arm in arms:
    f=f"{arm}/train.jsonl"
    assert sha(f)==p["input_sha256"][f]
    data[arm]=[json.loads(l) for l in Path(f).read_text().splitlines()]
d=defaultdict(list)
for i,x in enumerate(data["compound"]):
    a,b=(tuple(line.split()[1:3]) for line in x["messages"][0]["content"].splitlines()[:2])
    a,b=sorted((a,b))
    assert sum(x==y for x,y in zip(a,b))==1
    s="shared-first" if a[0]==b[0] else "shared-second"
    d[s,a,b].append(i)
selected=[]
for s in ("shared-first","shared-second"):
    candidates=sorted(k for k in d if k[0]==s)
    assert len(candidates)==64
    selected.extend(candidates[:8])
assert all(len(d[k])==64 for k in selected)
groups=defaultdict(list)
for arm in arms:
    items=[]
    for world,k in enumerate(selected):
        for i in d[k]:
            row=data[arm][i]
            prompt,answer=[m["content"] for m in row["messages"]]
            scope="agree" if len({line.split()[3] for line in prompt.splitlines()[:2]})==1 else "opposite"
            assert answer==data["compound"][i]["messages"][-1]["content"]
            item=f"{world}:{i}"
            items.append(dict(id=item,kind="text",category=f"{k[0]}-{scope}",prompt=prompt+"\nResult:",accepted=[answer]))
            if arm==arms[0]: groups[world,k[0],scope].append(item)
    assert len(items)==1024
    Path(arm,"familiar.json").write_text(json.dumps(dict(schema_version=1,name=f"receipt-ids-{arm}-familiar", split="development",items=items,max_new_tokens=6),sort_keys=True)+"\n")
assert len(groups)==32 and all(len(x)==32 for x in groups.values())
Path("familiar-groups.json").write_text(json.dumps([[k,v] for k,v in sorted(groups.items())],sort_keys=True)+"\n")
PYCODE
cat > familiar-score.py <<'PYCODE'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
def read(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
arms=("atomic_first","atomic_second","compound")
g=read("familiar-groups.json")
d={"schema_version":1,"selection":"First eight sorted training-world pairs in each shared-slot stratum, all 64 source variants per world; endpoint only.", "groups_sha256":h("familiar-groups.json"),"arms":{}}
endpoints=read("result.json")["arms"]
for a in arms:
    obs=f"{a}/familiar.eval.json"
    decl=f"{a}/familiar.json"
    r=read(obs)
    assert r["answers"]["sha256"]==h(decl)
    truth={x["id"]:x for x in read(decl)["items"]}
    pred={x["id"]:x for x in r["answers"]["items"]}
    assert len(pred)==len(truth)==1024 and pred.keys()==truth.keys()
    assert r["identity"]["step"]==1536 and r["identity"]["tokens_seen"]==147456
    assert r["identity"]["checkpoint_sha256"]==endpoints[a]["steps"]["1536"]["checkpoint_sha256"]
    assert r["identity"]["runtime"]["backend"]=="cpu"
    ok={}
    conflicts=Counter()
    for i,x in pred.items():
        assert truth[i]["accepted"]==x["accepted"] and truth[i]["category"]==x["category"]
        ok[i]=x["normalized_answer"] in x["accepted"]
        assert ok[i]==x["correct"]
        if x["category"].endswith("-opposite"): conflicts[x["normalized_answer"]]+=1
    d["arms"][a]={"report_sha256":h(obs),"panel_sha256":h(decl),"conflict_outputs":conflicts,
        "scores":{s:{"strict":sum(all(ok[i] for i in ids) for (w,t,x),ids in g if x==s),
                     "items_correct":sum(ok[i] for (w,t,x),ids in g if x==s for i in ids),"worlds":16} for s in ("agree","opposite")}}
Path("familiar-result.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
print(json.dumps({a:k["scores"] for a,k in d["arms"].items()},sort_keys=True))
PYCODE
"$PY" familiar.py
for arm in atomic_first atomic_second compound; do
  run="mol-receipt-ids-$arm-619-b70"
  set -- "$PWD/$arm/runs/$run/checkpoints/step_00001536_gen_"*
  test "$#" = 1 && test -d "$1"
  KLAB_WORK_DIR="$PWD/$arm/lab" klab eval "$run" --runs-dir "$PWD/$arm/runs" \
    --checkpoint "$1" --backend cpu --answers "$PWD/$arm/familiar.json" > "$arm/familiar.eval.json"
done
"$PY" familiar-score.py
~~~
