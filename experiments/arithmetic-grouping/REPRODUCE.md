# Rebuild the arithmetic grouping qualification

Use the [receipt-pointer runtime and tokenizer](../receipt-pointer/REPRODUCE.md)
and the [selectivity base YAML](../receipt-pointer-selectivity/REPRODUCE.md).
Set `BASE` to that unchanged five-layer width-256 configuration,
`B` to the existing pointer runtime scratch root containing `assets/tokenizer.json`,
`PROFILE` to the authorized B70 profile, `PY` to its interpreter, and set
`PYTHONPATH` to Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`.
Set `RECIPE` to this directory and `D` to a new absolute scratch directory.
No previous trained weights are needed. Use the same tokenizer, verified below
from bytes. The scientific results used PyTorch `2.15.0+xpu`.

## Materialize and audit

~~~sh
set -euo pipefail
: "${D:?}" "${B:?}" "${BASE:?}" "${PROFILE:?}" "${PY:?}" "${RECIPE:?}"
mkdir -p "$D"
cd "$D"
export TOKENIZER="$B/assets/tokenizer.json"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cp "$RECIPE/gate.json" gate.json
cat > source.py <<'PY'
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
import ast, json, operator, os
from random import Random
from tokenizers import Tokenizer

splits=("train","validation","development","confirmation")
T=Path(os.environ["TOKENIZER"])
def digest(p):return sha256(p.read_bytes()).hexdigest()
assert digest(T)=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
tok=Tokenizer.from_file(str(T))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def jsonline(x):return json.dumps(x,sort_keys=True,separators=(",",":"))+"\n"
def save(path,x):Path(path).write_text(jsonline(x))
def dec(n,w=3):return " ".join(f"{n:0{w}d}")
def calc(n):
    if isinstance(n,ast.Constant): assert type(n.value) is int; return n.value
    assert isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Mult)
    return (operator.add if isinstance(n.op,ast.Add) else operator.mul)(calc(n.left),calc(n.right))
def canon(n):
    if isinstance(n,ast.Constant):return str(n.value)
    p,q=sorted((canon(n.left),canon(n.right)))
    return f"{type(n.op).__name__}({p},{q})"
def source_pair(a,b,c,p,q):
    x,y=("+","*") if p==0 else ("*","+")
    txt=f"( {a} {x} {b} ) {y} {c}" if q==0 else f"{a} {x} ( {b} {y} {c} )"
    root=ast.parse(txt,mode="eval").body
    inner=root.left if q==0 else root.right
    extra=c if q==0 else a
    assert (isinstance(inner.op,ast.Mult))==bool(p^q)
    assert calc(root)==(((a+b)*c,a+(b*c)) if p==0 else (a*b+c,a*(b+c)))[q]
    atoms={("+" if isinstance(inner.op,ast.Add) else "*",min(inner.left.value,inner.right.value),max(inner.left.value,inner.right.value)),
           ("+" if isinstance(root.op,ast.Add) else "*",min(calc(inner),extra),max(calc(inner),extra))}
    return txt,calc(root),canon(root),atoms
families=defaultdict(list)
for k in combinations_with_replacement(range(2,10),3):families[len(set(permutations(k)))].append(k)
by=defaultdict(list)
for weight,alloc in ((1,(2,2,2,2)),(3,(38,6,6,6)),(6,(44,4,4,4))):
    ks=families[weight]; Random(39021+weight).shuffle(ks)
    j=0
    for split,n in zip(splits,alloc,strict=True):
        take=ks[j:j+n];j+=n
        assert len(take)==n
        flips=[0,1]*(n//2);Random(2041+len(by[split])+weight).shuffle(flips)
        by[split].extend(zip(take,flips,strict=True))
    assert j==len(ks)

def row(prompt,answer):
    return dict(format_version=2,loss_mode="assistant_only",messages=[
        dict(role="user",content=prompt),dict(role="assistant",content=answer)])
def render(expr,tag,answer):
    p=f"Calc: {expr}\nCue: {tag}"
    prefix=enc(p+"\nResult:")
    combined=enc(p+"\nResult: "+answer)
    assert combined[:len(prefix)]==prefix
    assert len(combined)-len(prefix)==3 and len(combined)<63
    assert 1 not in combined
    return p,prefix,combined

rows={}; canon_by={}; info={}; groups={}; needed=set()
for split,fs in by.items():
    ds=[]; trees=set(); cl=Counter()
    for k,r in fs:
        for a,b,c in sorted(set(permutations(k))):
            ys={}
            for p,q in product(range(2),repeat=2):
                expr,v,tree,atoms=source_pair(a,b,c,p,q)
                needed.update(atoms)
                trees.add(tree);ys[p,q]=v
                coded=(p^q,r^q)
                cl[p,q,r]+=1
                tags=("C","AB"[coded[1]],"AB"[coded[0]])
                rr=[render(expr,z,dec(v)) for z in tags]
                combined=[x[2] for x in rr]; prefix=rr[0][1]
                diffs=[{i for i,(k,l) in enumerate(zip(combined[0],ids,strict=True)) if k!=l}
                       for ids in combined[1:]]
                assert diffs[0]==diffs[1] and len(diffs[0])==1
                assert next(iter(diffs[0]))<len(prefix)
                ds.append((f"{a}{b}{c}-{p}-{q}",p,q,tuple(x[0] for x in rr),dec(v),v))
            assert ys[0,0]>ys[0,1] and ys[1,1]>ys[1,0]
    assert set(cl)==set(product(range(2),repeat=3)) and len(set(cl.values()))==1
    rows[split]=ds; canon_by[split]=trees
    info[split]={"family_count":len(fs),"ordered_triples":len(ds)//4,"renders":len(ds),
                 "canonical_trees":len(trees),"each_order_grouping_sham_key":next(iter(cl.values()))}
assert sum(len(v) for v in by.values())==120
assert sum(len(v) for v in canon_by.values())==576
assert sum(len(v) for v in canon_by.values())==len(set.union(*canon_by.values()))
assert len({i[0] for d in rows.values() for i in d})==2048

atom=[]
for k,u,v in sorted(needed):
    for a,b in sorted({(u,v),(v,u)}):
        v1=(a+b if k=="+" else a*b)
        def atext(z):return f"{dec(a,2)} {k} {dec(b,2)}",z,dec(v1)
        ps=[render(*atext(z))[0] for z in "CAB"]
        atom.append((k,ps,dec(v1)))
assert all(len(i[2])==5 for i in atom)
save("atomics.answers.json",dict(schema_version=1,name="arithmetic-atomic-positive",split="development",max_new_tokens=5,items=[
    dict(id=f"atomic-{i:04d}",kind="text",category="plus" if k=="+" else "times",prompt=ps[0]+"\nResult:",accepted=[a])
    for i,(k,ps,a) in enumerate(atom)]))
train=rows["train"]
pad=(-(len(train)+len(atom)))%32
atomidx=list(range(len(atom)));Random(993).shuffle(atomidx)
ext=[atom[i] for i in atomidx[:pad]]
data={}
for n,arm in enumerate(("plain","sham","valid")):
    fit=[row(ps[n],a) for _,_,_,ps,a,_ in train]+[row(ps[0],a) for _,ps,a in atom+ext]
    path=Path(f"{arm}.train.jsonl")
    path.write_text("".join(map(jsonline,fit)))
    data[arm]={"data_hash":digest(path),"records":len(fit)}
    for split in ("validation","development","confirmation"):
        items=[]; group=defaultdict(list)
        for i,p,q,ps,a,v in rows[split]:
            i=f"{split}-{i}"
            items.append(dict(id=i,kind="text",category=f"order-{p}-group-{q}",prompt=ps[n]+"\nResult:",accepted=[a]))
            group[i.rsplit("-",1)[0]].append(i)
        if split=="validation":
            path=Path(f"{arm}.validation.jsonl")
            path.write_text("".join(jsonline(row(ps[n],a)) for _,_,_,ps,a,_ in rows[split]))
            data[arm]["validation_hash"]=digest(path)
        else:
            path=Path(f"{arm}.{split}.answers.json")
            save(path,dict(schema_version=1,name=f"arithmetic-{arm}-{split}",split="final" if split=="confirmation" else "development",max_new_tokens=5,items=items))
            data[arm][split+"_hash"]=digest(path)
            save(f"{split}.groups.json",group)

modes=Counter((p^q,v) for d in rows.values() for _,p,q,_,_,v in d)
assert sum(max(f for (k,v),f in modes.items() if k==z) for z in (0,1))==68
save("source-audit.json",dict(schema_version=1,split_by="sorted_operand_multiset",splits=dict(info),
    unique_composite_renders=2048,canonical_expression_trees=576,all_1024_pairs_change=True,bit_only_item_ceiling=68,
    maxmin_on_visible_choices="perfect; no visible choices allowed",atomics_unique=len(atom),
    atomics_pad_repeats=pad,native_tokenizer_sha256=digest(T),arms=data))
print(Path("source-audit.json").read_text())
PY
"$PY" source.py
cmp source-audit.json "$RECIPE/results/source-audit.json"
N=$(wc -l < plain.train.jsonl); V=$(wc -l < plain.validation.jsonl)
klab() { "$PY" -m klab "$@"; }
for seed in 911 919; do
  for arm in plain sham valid; do
    cell="$D/$arm-$seed"
    mkdir -p "$cell"; export KLAB_WORK_DIR="$cell/state"
    klab config derive "$BASE" --set "name=\"mol-arithmetic-$arm-$seed\"" --set seed="$seed" \
      --set "dataset.train_path=\"$D/$arm.train.jsonl\"" --set "dataset.validation_path=\"$D/$arm.validation.jsonl\"" \
      --set "dataset.cache_dir=\"$D/prepared\"" --set dataset.train_max_documents="$N" --set dataset.validation_max_documents="$V" \
      --set dataset.train_max_tokens="$((64*N+1))" --set dataset.validation_max_tokens="$((64*V+1))" \
      --set training.max_steps=1024 --set training.max_tokens=2097152 \
      --set evaluation.every_steps=1024 --set checkpoint.every_steps=32 --set logging.every_steps=32 \
      --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml" >/dev/null
    klab config validate "$cell/run.yaml" --kind run > "$cell/config-check.log"
    if [ "$seed" = 911 ]; then
      klab data prepare "$cell/run.yaml" > "$cell/prepare.log" 2>&1
      tail -n1 "$cell/prepare.log" > "$cell/cache.txt"
    fi
  done
done
printf 'prepared %s %s\n' "$N" "$V"
cat > native.py <<'PY'
import json, os
from hashlib import sha256
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from klab.evaluation.answers import read_answers
tok=Tokenizer.from_file(os.environ["TOKENIZER"])
def h(p):return sha256(Path(p).read_bytes()).hexdigest()
def jsonread(p):return json.loads(Path(p).read_text())
counts={"train":2240,"validation":176}
arrays={}
details={}
for arm in ("plain","sham","valid"):
    cache=Path(Path(f"{arm}-911/cache.txt").read_text().strip())
    arrays[arm]={}
    for k,n in counts.items():
        i=np.load(cache/f"{k}.npy"); m=np.load(cache/f"{k}_supervision.npy")
        assert i.shape==m.shape==(64*n+1,) and int(m.sum())==n*4
        by_row=np.lib.stride_tricks.sliding_window_view(i,65)[::64]
        ms_row=np.lib.stride_tricks.sliding_window_view(m,65)[::64].astype(bool)
        raw=list(map(json.loads,Path(f"{arm}.{k}.jsonl").read_text().splitlines()))
        for a,b,x in zip(by_row,ms_row,raw,strict=True):
            p,y=[q["content"] for q in x["messages"]]
            ids=tok.encode(p+"\nResult: "+y,add_special_tokens=False).ids
            assert a[:len(ids)].tolist()==ids and a[len(ids)]==3
            assert np.flatnonzero(b[:-1]).tolist()==list(range(len(ids)-3,len(ids)+1))
        arrays[arm][k]=(by_row,ms_row)
        details[f"{arm}-{k}"]={"tokens":h(cache/f"{k}.npy"),"mask":h(cache/f"{k}_supervision.npy")}
    z=Path(f"{arm}.development.answers.json")
    read_answers(z)
for k,n in counts.items():
    p,pm=arrays["plain"][k]
    for arm in ("sham","valid"):
        q,qm=arrays[arm][k]
        assert np.array_equal(pm,qm) and np.array_equal(p[pm],q[pm])
        diffs=np.sum(p[:,:-1]!=q[:,:-1],axis=1)
        assert np.count_nonzero(diffs)==(1520 if k=="train" else 176) and np.max(diffs)==1
        where=np.argwhere(p[:,:-1]!=q[:,:-1])
        assert all(a not in {0,1,2,3} and b not in {0,1,2,3} for a,b in zip(p[where[:,0],where[:,1]],q[where[:,0],where[:,1]],strict=True))
assert h("plain.development.answers.json")==jsonread("source-audit.json")["arms"]["plain"]["development_hash"]
Path("native-audit.json").write_text(json.dumps({"counts":counts,"arrays":details,"source_audit_sha":h("source-audit.json"),"verified_aligned_masks":True,"verified_one_different_context_token_only":True,"confirmed_groups_per_operator_order":44,"targets_per_update":128},sort_keys=True)+"\n")
print("NATIVE_OK",h("native-audit.json"))
PY
"$PY" native.py
sha256sum native-audit.json
~~~

## Ordinary qualification only

The native observer verifies batch fingerprints without modifying any input
or optimizer update. Run each seed on a verified free, authorized B70
(measured ordinals 0 and 2), either in order or in separate shells. Do not
run the two cue variants or score confirmation unless an independent
decision explicitly authorizes them under the declared gate.

~~~sh
cat > trace.py <<'PY'
import json,os
from hashlib import sha256
from pathlib import Path
import numpy as np
from klab.cli.entry import main
from klab.engines.pytorch import PyTorchEngine
from klab.data.packing import epoch_order
cache=Path(Path(os.environ["ARITH_CACHE"]).read_text().strip())
x=np.load(cache/"train.npy")
m=np.load(cache/"train_supervision.npy").astype(bool)
x=np.lib.stride_tricks.sliding_window_view(x,65)[::64]
m=np.lib.stride_tricks.sliding_window_view(m,65)[::64]
seed=int(os.environ["ARITH_SEED"])
orders=[epoch_order(len(x),seed,e).tolist() for e in range(16)]
def digest(xx,yy,mm):
    return sha256(b"".join(np.ascontiguousarray(a,dtype=t).tobytes()
                          for a,t in ((xx,"<i8"),(yy,"<i8"),(mm,"u1")))).hexdigest()
orig=PyTorchEngine.train_update
with open(os.environ["ARITH_TRACE"],"x") as f:
    def trace(self,microbatches,step,valid_targets):
        assert valid_targets==128 and len(microbatches)==1
        e,b=divmod(step-1,70)
        rows=orders[e][b*32:(b+1)*32]
        u=x[rows]
        want=digest(u[:,:-1],np.where(m[rows,1:],u[:,1:],-100),u[:,:-1]!=0)
        (v,)=microbatches
        got=digest(v.inputs,v.targets,v.position_mask)
        assert got==want,(e,b,step,got,want)
        out=orig(self,microbatches,step,valid_targets)
        if out.outcome=="APPLIED":
            assert out.committed_targets==128
            f.write(json.dumps([step,128,got])+"\n"); f.flush()
        return out
    PyTorchEngine.train_update=trace
    try: main()
    finally: PyTorchEngine.train_update=orig
PY
for s in 911 919; do
  (
    cell="$D/plain-$s"
    export KLAB_WORK_DIR="$cell/state" ARITH_SEED="$s"
    export ARITH_TRACE="$cell/observed.jsonl" ARITH_CACHE="$D/plain-911/cache.txt"
    if [ "$s" = 911 ]; then export ZE_AFFINITY_MASK=0; else export ZE_AFFINITY_MASK=2; fi
    "$PY" trace.py train "$cell/run.yaml" --require-prepared --run-id "mol-arithmetic-plain-$s" --runtime-profile "$PROFILE"
  )
done
for s in 911 919; do
  cell="$D/plain-$s"; run="mol-arithmetic-plain-$s"
  export KLAB_WORK_DIR="$cell/state"
  for step in $(jq -r '.steps[]' gate.json); do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$cell/runs/$run/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1"
    klab checkpoint verify "$1" --json > "$cell/$step.verify.json"
    klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu \
      --answers "$D/plain.development.answers.json" > "$cell/$step.eval.json"
    klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu \
      --answers "$D/atomics.answers.json" > "$cell/$step.atomic.json"
  done
done
cat > summary.py <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
def read(p):return json.loads(Path(p).read_text())
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
gate=read("gate.json")
groups=read("development.groups.json")
spec=read("plain.development.answers.json")
golds={a["id"]:a["accepted"] for a in spec["items"]}
atomic={a["id"]:a["accepted"] for a in read("atomics.answers.json")["items"]}
assert len(golds)==176 and len(groups)==88 and len(atomic)==704
out={}
for s in gate["seeds"]:
    d=Path(f"plain-{s}")
    tr=[json.loads(x) for x in (d/"observed.jsonl").read_text().splitlines()]
    assert len(tr)==1024 and all(x[:2]==[i,128] for i,x in enumerate(tr,1))
    scores=[]
    for step in gate["steps"]:
        ep=d/f"{step}.eval.json"; ap=d/f"{step}.atomic.json"
        e,a=map(read,(ep,ap))
        assert read(d/f"{step}.verify.json")["valid"]
        u,v=e["identity"],a["identity"]
        assert u["run_id"]==v["run_id"]==f"mol-arithmetic-plain-{s}"
        assert u["checkpoint_sha256"]==v["checkpoint_sha256"]
        assert u["step"]==v["step"]==step and u["tokens_seen"]==128*step
        assert u["runtime"]["backend"]==v["runtime"]["backend"]=="cpu"
        assert e["answers"]["sha256"]==sha("plain.development.answers.json")
        assert a["answers"]["sha256"]==sha("atomics.answers.json")
        qs={x["id"]:x["correct"] for x in e["answers"]["items"] if x["accepted"]==golds[x["id"]]}
        assert set(qs)==set(golds)
        ps=[0,0]
        for k,ids in groups.items():
            assert len(ids)==2
            ps[int(k[-1])]+=all(qs[x] for x in ids)
        counts={}
        for key in ("plus","times"):
            vals=[x for x in a["answers"]["items"] if x["category"]==key]
            assert all(x["accepted"]==atomic[x["id"]] for x in vals)
            counts[key]=[sum(x["correct"] for x in vals),len(vals)]
        assert sum(x[1] for x in counts.values())==len(atomic)
        passed=min(ps)>=gate["minimum_exact_pairs_each_order"] and all(n/d>=0.9 for n,d in counts.values())
        scores.append({"step":step,"pairs_by_operator_order":ps,"correct_items":sum(qs.values()),"atomics":counts,
                       "pass":passed,"checkpoint_sha256":u["checkpoint_sha256"],"main_eval_sha256":sha(ep),"atomic_eval_sha256":sha(ap)})
    i=next((i for i,row in enumerate(scores[:-1]) if row["pass"] and scores[i+1]["pass"]),None)
    partial=[] if i is None else [r["step"] for r in scores[:i] if r["step"] and any(4<=k<=35 for k in r["pairs_by_operator_order"])]
    out[str(s)]={"scores":scores,"sustained":None if i is None else scores[i]["step"],"partial":partial,
                 "qualified":bool(partial) and scores[-1]["pass"],"batch_trace_sha256":sha(d/"observed.jsonl")}
out={"starts":out,"scope":"ordinary qualification only", "contrast_authorized_by_gate":all(a["qualified"] for a in out.values()),
     "gate_sha256":sha("gate.json"),"native_audit_sha256":sha("native-audit.json"),"source_audit_sha256":sha("source-audit.json")}
Path("baseline-result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print(sha("baseline-result.json"))
for s,d in out["starts"].items():
    print(s, [(r["step"],r["pairs_by_operator_order"],r["correct_items"],r["atomics"]) for r in d["scores"]], d["qualified"])
PY
"$PY" summary.py
~~~

The native pack fingerprint should be
`be292added9af764fe3a64bf93ca8a2c0801c1bdfe646d5b7ba3d88ab0014509`.
This verifies same token/label lengths on all three arms without training
the unused arms. Absolute paths and checkpoints stay local. The observed
evaluation hashes identify the recorded runs; timestamps and runtime metadata
can differ on replay. For the scientific conclusion compare item answers and
strict groups, not file hashes across independent hosts.

## Optional endpoint error slice

After native scoring, use these saved development and taught-atomic
predictions; this does not run the model again.

~~~sh
"$PY" - <<'PY'
import ast,json,operator,re
from pathlib import Path
from collections import Counter
def read(p):return json.loads(Path(p).read_text())
def atomop(n):return "+" if isinstance(n.op,ast.Add) else "*"
def ev(a,o,b):return operator.add(a,b) if o=="+" else operator.mul(a,b)
def dec(n,w):return " ".join(f"{n:0{w}d}")
def atom(a,o,b):return f"Calc: {dec(a,2)} {o} {dec(b,2)}\nCue: C\nResult:"
base={i["id"]:i for i in read("plain.development.answers.json")["items"]}
other={i:j for g in read("development.groups.json").values() for i,j in (g,g[::-1])}
atoms={i["id"]:i["prompt"] for i in read("atomics.answers.json")["items"]}
derived={}
for item in base.values():
    expr=item["prompt"].splitlines()[0].removeprefix("Calc: ")
    top=ast.parse(expr,mode="eval").body
    q=0 if isinstance(top.left,ast.BinOp) else 1
    inner=(top.left,top.right)[q]
    a,b=inner.left.value,inner.right.value
    intermediate=ev(a,atomop(inner),b)
    tail=(top.right,top.left)[q].value
    c,d=(intermediate,tail) if q==0 else (tail,intermediate)
    assert dec(ev(c,atomop(top),d),3)==item["accepted"][0]
    derived[item["id"]]=(atom(a,atomop(inner),b),atom(c,atomop(top),d),dec(intermediate,3))
assert set(a for x in derived.values() for a in x[:2])<=set(atoms.values())
out={}
for s in (911,919):
    d=Path(f"plain-{s}")
    ar={atoms[i["id"]]:i["correct"] for i in read(d/"1024.atomic.json")["answers"]["items"]}
    e={i["id"]:i for i in read(d/"1024.eval.json")["answers"]["items"]}
    response=Counter(); supported=Counter(); paired_same=0
    for k,i in e.items():
        a,b,inter=derived[k]
        cnt=int(ar[a])+int(ar[b])
        supported[f"atomic-{cnt}/items"]+=1
        supported[f"atomic-{cnt}/correct"]+=i["correct"]
        paired_same+=int(i["normalized_answer"]==e[other[k]]["normalized_answer"])
        if i["correct"]: response["exact"]+=1
        elif i["normalized_answer"]==base[other[k]]["accepted"][0]: response["other_grouping"]+=1
        elif i["normalized_answer"]==inter: response["only_intermediate"]+=1
        elif re.fullmatch(r"[0-9](?: [0-9]){2}",i["normalized_answer"]): response["other_triplet"]+=1
        else: response["other_format"]+=1
    out[str(s)]={"both_standalone_operands_probe":supported,"completion_buckets":response,
                 "pairs_with_identical_normalized_answers":paired_same//2}
print(json.dumps(out,sort_keys=True))
PY
~~~
