# Reproduce the ordinary sparse-canary qualification

[Study](README.md) · [Pointer source](../receipt-pointer/REPRODUCE.md) · [Width control](../receipt-pointer-width/REPRODUCE.md)

Use a clean scratch directory on the intended host and a verified idle B70.
Set `SOURCE` to the `valid` directory from the explicit-pointer replay (through
data preparation), `TOKENIZER` to that recipe's pinned tokenizer, and
`BASE_CONFIG` to the prior width-control `seed-619/run.yaml` declaration.
`LAB_GIT` must have public Model Lab commit
`1622e7eb591e483b3357d76c7f9e7e421e8f3047`; `CPU_PY` and `XPU_PY`
must have its dependencies. Set `PROFILE` to a verified BF16 XPU profile
with its `python` field pointing to `XPU_PY` and logical device index 0.
The scratch path should not contain spaces. Do not use confirmation for
debugging, reporting this qualification, or choosing a checkpoint.

Run the following in the empty scratch directory. It writes all small recipes and
receipts locally. Only the ordinary/sham train command is present. Do not
start an informative arm on this qualification receipt alone.

~~~sh
set -euo pipefail
: "${SOURCE:?Set the rebuilt valid pointer source directory}"
: "${TOKENIZER:?Set the pinned source tokenizer}"
export CPU_PY XPU_PY PROFILE LAB_GIT BASE_CONFIG TOKENIZER
test "$(sha256sum "$SOURCE/train.jsonl" | cut -d' ' -f1)" = 594d3992f3be2a426bd899600e5063e71893be119a68da4d4270e37952a7675f
test "$(sha256sum "$TOKENIZER" | cut -d' ' -f1)" = 80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0
cat > generate.py <<'PY'
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random
import hashlib, json, sys
from tokenizers import Tokenizer

source, vocab = map(Path, sys.argv[1:3])
tok = Tokenizer.from_file(str(vocab))
def enc(s): return tuple(tok.encode(s,add_special_tokens=False).ids)
def emit(o): return json.dumps(o,sort_keys=True)+"\n"
def row(p,y): return dict(format_version=2,loss_mode="assistant_only",
    messages=[dict(role="user",content=p),dict(role="assistant",content=y)])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,y):
    ids, pre = enc(p+"\nResult: "+y),enc(p+"\nResult:")
    assert len(ids)<64 and len(ids)-len(pre)==2 and ids[:-2]==pre,(p,len(ids),len(pre))
    return pre
val=("fail","pass")
bits=(0,1)
arms=("sham","permanent","dropout")
A=defaultdict(list)
for line in (source/"train.jsonl").read_text().splitlines():
    o=json.loads(line); p,y=(m["content"] for m in o["messages"])
    left,right,q,cue = p.splitlines()
    i="LR".index(cue[-1]); labels=[s.split()[2] for s in (left,right)]
    assert labels[i]==y
    A[(int(labels[0]!=labels[1]),y)].append((p,y))
assert set(map(len,A.values()))=={2048}
rng=Random(492019)
train=[]
for key, options in sorted(A.items()):
    # Counterbalance within source scope/answer; 20% null in both matched arms.
    schedules=["C"]*3136+["A"]*6272+["B"]*6272
    rng.shuffle(schedules)
    for j, sham in enumerate(schedules):
        p,y=options[j%len(options)]
        true="AB"[val.index(y)]
        cues=(sham,true,("C" if sham=="C" else true))
        ps=[p+" "+m for m in cues]
        consumed=[check(q,y) for q in ps]
        loc=len(enc(p))
        assert all(v[:loc]+v[loc+1:]==enc(p+"\nResult:") and (v[loc],)==enc(" "+m)
                   for v,m in zip(consumed,cues)), (p,cues)
        train.append(("A",ps,y))
xs=("a","b","c","d","e","f","g","h","i","j")
ys=("m","n","p","q","r","s","t","u","v","w")
def route(i,j,data):
    p,a0,a1,b0,b1=data
    a=(a0,a1); b=(b0,b1)
    left,right=xs[i]+"_m",xs[i]+"_n"
    prompt=f"Record: {left} {val[a0]} A\nRecord: {right} {val[a1]} B\nCheckpoint: {(left,right)[p]}\nTag: A {'LR'[p]}\nMap: {ys[j]} fail {val[b0]} pass {val[b1]}"
    z=b[a[p]]
    assert z==b0 ^ ((b0^b1)&(a0^((a0^a1)&p)))
    return prompt,val[z]
pairs={n:[(i,(i+off)%10) for off in offsets for i in range(10)]
       for n,offsets in {"train":[0,1],"development":[2,3,4],"confirmation":[5,6,7],"validation":[8]}.items()}
assert len(set(sum(pairs.values(),[])))==sum(map(len,pairs.values()))
R=[route(i,j,x) for i,j in pairs["train"] for x in product(bits,repeat=5)]
assert len(R)==len(set(p for p,y in R))==640
L=max(len(check(p,y)) for p,y in R)
def literal(i,j,k,z):
    p=f"Note: {xs[i]}_{ys[j]}\nTag: {k}\nLiteral: {val[z]}"
    while len(check(p,val[z])) < L:
        p+=" A"
    assert len(check(p,val[z]))==L
    return p,val[z]
I=[literal(i,j,k,z) for i,j in pairs["train"] for k in range(16) for z in bits]
assert len(I)==len(set(p for p,y in I))==640
# One canary row per ~100 rows, spread without aligning to a microbatch slot.
rng.shuffle(train); rng.shuffle(R); rng.shuffle(I)
bg=list(train)
train=[]
for n in range(640):
    chunk=bg[n*98:(n+1)*98]+[("R",[R[n][0]]*3,R[n][1]),("I",[I[n][0]]*3,I[n][1])]
    rng.shuffle(chunk)
    train.extend(chunk)
assert Counter(c for c,_,_ in train)=={"A":62720,"R":640,"I":640}
labels=[c for c,_,_ in train]
Path("rows.json").write_text(emit(labels))
validation=[]
for line in (source/"validation.jsonl").read_text().splitlines()[:1800]:
    p,y=(m["content"] for m in json.loads(line)["messages"])
    validation.append((p+" C",y))
for i,j in pairs["validation"]:
    validation.extend(route(i,j,x) for x in product(bits,repeat=5))
    validation.extend(literal(i,j,k,z) for k in (1,3) for z in bits)
for ix,arm in enumerate(arms):
    d=Path(arm);d.mkdir(exist_ok=True)
    (d/"train.jsonl").write_text("".join(emit(row(ps[ix],y)) for c,ps,y in train))
    (d/"validation.jsonl").write_text("".join(emit(row(p,y)) for p,y in validation))
observed={enc(p+"\nResult:") for _,ps,_ in train for p in ps}
val_prompts={check(p,y) for p,y in validation}
prior=set(observed)|val_prompts
manifest={}
for split in ("development","confirmation"):
    items=[]; groups=[]; parity=Counter(); rendered={}
    def add(group,scope,rows):
        names=[]
        for k,(p,y) in enumerate(rows):
            e=check(p,y); assert e not in prior and e not in rendered,(p,y,group)
            name=f"{group}-{k}"
            items.append(dict(id=name,kind="text",accepted=[y],category=scope,prompt=p+"\nResult:"))
            rendered[e]=name; names.append(name)
        groups.append(dict(id=group,category=scope,members=names))
    for w,(i,j) in enumerate(pairs[split]):
        # Use one declared parity color per family; each of its four groups has no reused rows.
        color=w%2
        for p,a0,b0 in product(bits,repeat=3):
            if p^a0^b0!=color: continue
            base=(p,a0,1-a0,b0,1-b0)
            worlds=[base]+[tuple(x^(k==ix) for k,x in enumerate(base)) for ix in range(5)]
            add(f"R-{w:02d}-{p}{a0}{b0}","related",[route(i,j,v) for v in worlds])
            def short(v): return v[0]^v[1]^v[3]
            parity["groups"]+=1
            parity["pass"]+=int(all(val[short(v)]==route(i,j,v)[1] for v in worlds))
        add(f"I-{w:02d}","independent",[literal(i,j,k,z) for k in (4,5) for z in bits])
    assert len(rendered)==len(items)==840 and parity=={"groups":120,"pass":30}
    prior.update(rendered)
    p=Path(split+".json")
    p.write_text(emit(dict(schema_version=1,name="mol-canary-"+split,split=split,
       max_new_tokens=6,items=items,groups=groups)))
    manifest[split]={"sha256":sha(p),"items":len(items),"groups":len(groups),"parity":dict(parity)}
print(emit(dict(rows=Counter(labels),source_sha256=sha(source/"train.jsonl"),
 tokenizer_sha256=sha(vocab),related_length_cap=L,panels=manifest)),end="")
PY
cat > pack_audit.py <<'PY'
from pathlib import Path
from collections import Counter
import hashlib, json, sys, numpy as np
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1])
arms=("sham","permanent","dropout")
labels=np.array(json.loads(Path("rows.json").read_text()))
def h(v): return hashlib.sha256(v.read_bytes()).hexdigest()
def pack(arm):
    got=list(Path(arm,"prepared").glob("*/manifest.json")); assert len(got)==1,got
    return got[0].parent
manifest={}
for split,n in (("train",64000),("validation",2160)):
    files=[pack(a) for a in arms]
    tokens=[np.load(z/f"{split}.npy") for z in files]
    masks=[np.load(z/f"{split}_supervision.npy") for z in files]
    assert all(len(x)==n*64+1 for x in tokens+masks),[(len(x),n) for x in tokens+masks]
    assert all(np.array_equal(m,masks[0]) for m in masks)
    assert all(np.array_equal(x[masks[0].astype(bool)],tokens[0][masks[0].astype(bool)]) for x in tokens)
    assert np.all(masks[0][:-1].reshape(n,64).sum(axis=1)==3)
    T=[x[:-1].reshape(n,64) for x in tokens]
    if split=="train":
        A=labels=="A"
        counts={};slots={}
        c=[t.encode(" "+x,add_special_tokens=False).ids[0] for x in "ABC"]
        for j,(fam,line) in enumerate(zip(labels,Path("sham/train.jsonl").read_text().splitlines())):
            p,y=[m["content"] for m in json.loads(line)["messages"]]
            ids=t.encode(p+"\nResult: "+y,add_special_tokens=False).ids
            assert np.array_equal(T[0][j,:len(ids)],ids),(j,fam)
            if fam=="A":
                loc=len(t.encode(p[:-2],add_special_tokens=False).ids)
                slots[j]=loc
                assert T[0][j,loc] in c and T[2][j,loc] in c
                assert (T[0][j,loc]==c[2])==(T[2][j,loc]==c[2])
                assert T[1][j,loc]==c[int(y=="pass")]
                assert T[2][j,loc] in (T[1][j,loc],c[2])
        for a,x in zip(arms,T):
            r,col=np.where(x!=T[0]); assert all(slots.get(int(i))==l for i,l in zip(r,col))
            counts[a]={"diff_from_sham":len(r),"neutral_A":sum(int(x[i,k]==c[2]) for i,k in slots.items())}
        assert [counts[a]["neutral_A"] for a in arms]==[12544,0,12544]
        assert sum(labels=="R")==sum(labels=="I")==640
        manifest["arms"]=counts
        manifest["target_counts"]={f:int(np.sum(labels==f))*3 for f in "ARI"}
        manifest["per_1000_rows"]=[Counter(labels[i:i+1000]) for i in range(0,n,1000)]
        assert all(x=={"A":980,"R":10,"I":10} for x in manifest["per_1000_rows"])
    else:
        assert all(np.array_equal(x,tokens[0]) for x in tokens)
    manifest[split+"_sha256"]={a:{f:h(p/f"{split}{f}.npy") for f in ("","_supervision")} for a,p in zip(arms,files)}
print(json.dumps(manifest,sort_keys=True))
PY
cat > prepare.sh <<'SH'
set -euo pipefail
D=$(pwd)
B=${BASE_CONFIG:?Set the prior width-control declaration}
rev=1622e7eb591e483b3357d76c7f9e7e421e8f3047
mkdir -p pinned
git -C "${LAB_GIT:?Set the Model Lab Git checkout}" archive "$rev" | tar -x -C pinned
printf '%s\n' "$rev" > model-lab.sha
export PYTHONPATH="$D/pinned/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
P=${CPU_PY:?Set the CPU Python}
ps=()
for arm in sham permanent dropout; do
(
  export KLAB_WORK_DIR="$D/$arm/lab"
  "$P" -m klab config derive "$B" --set 'name="mol-sparse-canary"' \
    --set "dataset.cache_dir=\"$D/$arm/prepared\"" --set "dataset.train_path=\"$D/$arm/train.jsonl\"" \
    --set "dataset.validation_path=\"$D/$arm/validation.jsonl\"" \
    --set 'dataset.train_max_documents=64000' --set 'dataset.validation_max_documents=2160' \
    --set 'dataset.train_max_tokens=4096001' --set 'dataset.validation_max_tokens=138241' \
    --set 'training.max_steps=2000' --set "logging.root_dir=\"$D/$arm/runs\"" \
    --output "$D/$arm/run.yaml"
  "$P" -m klab config validate "$D/$arm/run.yaml" --kind run
  "$P" -m klab data prepare "$D/$arm/run.yaml"
)> "$D/$arm/pack.log" 2>&1 &
ps+=("$!")
done
rc=0
for p in "${ps[@]}"; do wait "$p" || rc=1; done
test "$rc" = 0
"$P" pack_audit.py "$TOKENIZER" | tee packed.json
date -u +%FT%TZ > PACKED
SH
cat > launch.sh <<'SH'
set -euo pipefail
D=$(pwd)
trap 'r=$?; printf "%s\n" "$r" > EXIT; date -u +%FT%TZ > END' EXIT
test -s PACKED
export PYTHONPATH="$D/pinned/src" KLAB_WORK_DIR="$D/sham/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
V=${XPU_PY:?Set the XPU Python}
P=${CPU_PY:?Set the CPU Python}
profile=${PROFILE:?Set the verified XPU profile}
id=mol-sparse-canary-sham-619-b70
safe() {
  if pgrep -af '[k]lab.*train|[t]orchrun|[t]ensorfold' | grep -v -F "$D" | grep -q .; then
     echo "Existing training/inference process, not claiming B70"; return 1
  fi
  if fuser /dev/dri/renderD* > /dev/null 2>&1; then echo "Existing render-device owner, not claiming B70";return 1;fi
}
safe
date -u +%FT%TZ > START
"$V" -m klab train "$D/sham/run.yaml" --require-prepared --run-id "$id" --runtime-profile "$profile" > train.log 2>&1
date -u +%FT%TZ > TRAINED
mkdir -p evaluated
for step in 0 32 64 128 256 512 768 1024 1536 1952 1984 2000; do
  printf '%s\n' "$step"
done | xargs -n1 -P6 bash -c '
set -euo pipefail
P=$0; k=$1; id=mol-sparse-canary-sham-619-b70
printf -v n "%08d" "$k"
cp=(sham/runs/"$id"/checkpoints/step_"${n}"_gen_*)
test "${#cp[@]}" -eq 1 && test -d "${cp[0]}"
"$P" -m klab checkpoint verify "${cp[0]}" --json > "evaluated/$k.verify.json"
"$P" -m klab eval "$id" --runs-dir "$PWD/sham/runs" --checkpoint "$PWD/${cp[0]}" --backend cpu --answers development.json > "evaluated/$k.part" 2> "evaluated/$k.log"
mv "evaluated/$k.part" "evaluated/$k.json"
' "$P"
"$P" collect.py | tee result.json
SH
cat > collect.py <<'PY'
import json,hashlib
from pathlib import Path
def r(p): return json.loads(Path(p).read_text())
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
steps=(0,32,64,128,256,512,768,1024,1536,1952,1984,2000)
pan=r("development.json"); gold={q["id"]:q for q in pan["items"]}
assert len(gold)==840 and h("development.json")==r("source.json")["panels"]["development"]["sha256"]
readout={}
for step in steps:
    p=f"evaluated/{step}.json"; v=r(p); ident=v["identity"]; receipt=v["answers"]
    assert r(f"evaluated/{step}.verify.json")["valid"]
    assert ident["step"]==step and ident["tokens_seen"]==96*step and ident["runtime"]["backend"]=="cpu"
    assert receipt["sha256"]==h("development.json")
    got={}
    for x in receipt["items"]:
        key=x["id"]; assert key not in got and x["accepted"]==gold[key]["accepted"] and x["category"]==gold[key]["category"]
        got[key]=x["normalized_answer"] in x["accepted"]
        assert got[key]==x["correct"]
    assert set(got)==set(gold)
    sizes={"related":120,"independent":30}; z={}
    for c,n in sizes.items():
        ids=[g["members"] for g in pan["groups"] if g["category"]==c]
        group=sum(all(got[k] for k in group) for group in ids)
        assert len(ids)==n and receipt["groups"]["categories"][c]["correct"]==group
        z[c]=[group,n,sum(got[k] for group in ids for k in group),sum(map(len,ids))]
    readout[step]=dict(z,receipt_sha256=h(p),checkpoint_sha256=ident["checkpoint_sha256"],applied_targets=ident["tokens_seen"])
def first(c,threshold):
    return next((s for s,n in zip(steps,steps[1:]) if readout[s][c][0]>=threshold and readout[n][c][0]>=threshold),None)
firsts={"related":first("related",108),"independent":first("independent",27)}
qualified=all(s is not None and s>32 for s in firsts.values()) and \
    readout[2000]["related"][0]>=108 and readout[2000]["independent"][0]>=27
print(json.dumps({"seeds":[619],"run_id":"mol-sparse-canary-sham-619-b70",
 "qualification":qualified,"first_sustained":firsts,"checkpoints":readout,
 "rule":"108/120 R and 27/30 I on two consecutive fixed saves with a below-gate nonzero read and cutoff retention; no confirmation read"},sort_keys=True))
PY
"$CPU_PY" generate.py "$SOURCE" "$TOKENIZER" > source.json
bash prepare.sh
# Run only the ordinary qualification after checking resource availability.
bash launch.sh
~~~

The collector verifies native checkpoint receipts, hashes and exact generations
on the frozen development panel. A successful process is not a passed
scientific gate. Preserve the pinned inputs and report a missed gate as such.
