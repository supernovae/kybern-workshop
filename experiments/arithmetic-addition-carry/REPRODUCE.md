# Reproduce the native three-digit addition comparison

Use the same [pointer runtime and tokenizer](../receipt-pointer/REPRODUCE.md)
and [selectivity base](../receipt-pointer-selectivity/REPRODUCE.md).
Set `BASE` to the bound base YAML, `B` to the runtime scratch containing
`assets/tokenizer.json`, `P` to the authorized PyTorch interpreter,
`PROFILE` to the equivalent authorized B70 runtime profile, `RECIPE` to this
directory and `D` to an empty absolute scratch path. Set `PYTHONPATH` to
Model Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe` (measured PyTorch
`2.15.0+xpu`). This is a native adaptation, not an exact recreation
of the original nanoGPT recipe. It needs no prior training.

## Materialize and verify

~~~sh
set -euo pipefail
: "${B:?}" "${BASE:?}" "${RECIPE:?}" "${D:?}" "${P:?}" "${PROFILE:?}"
mkdir -p "$D"; cd "$D"
export TOKENIZER="$B/assets/tokenizer.json"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cp "$RECIPE/gate.json" gate.json
cat > source.py <<'PY'
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path
from random import Random
import json,os
from tokenizers import Tokenizer

T=Path(os.environ["TOKENIZER"])
def h(p):return sha256(Path(p).read_bytes()).hexdigest()
assert h(T)=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
tok=Tokenizer.from_file(str(T))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def j(x):return json.dumps(x,sort_keys=True,separators=(",",":"))+"\n"
def save(path,obj):Path(path).write_text(j(obj))
def carry(a,b):
    c=mask=0
    for i in range(3):
        c=int((a%10)+(b%10)+c>=10)
        mask|=c<<i
        a,b=a//10,b//10
    return mask
def render(a,b):return f"Add: {' '.join(str(a))} + {' '.join(str(b))}"
arms=("normal","reverse")
key=lambda a,b:tuple(sorted((a,b)))
bins=defaultdict(list)
for a,b in combinations_with_replacement(range(100,1000),2):
    if a!=b: bins[carry(a,b)].append((a,b))
src={}
splits=("train","validation","development","confirmation")
plan={"train":1280,"validation":32,"development":64,"confirmation":64}
for i in range(8):
    pool=bins[i]
    assert len(pool)>=1440
    Random(34830+i).shuffle(pool)
    offset=0
    for split,n in plan.items():
        for p,(a,b) in enumerate(pool[offset:offset+n]):
            if p%2: a,b=b,a
            assert carry(a,b)==i and carry(b,a)==i
            src.setdefault(split,[]).append((i,p,a,b))
        offset+=n
assert sum(len(rows) for rows in src.values())==len({key(a,b) for rows in src.values() for c,p,a,b in rows})
for split in splits:
    Random(54481).shuffle(src[split])
def answer(a,b,arm):
    d=f"{a+b:04d}"
    rev=d[::-1] if arm=="reverse" else d
    assert int(rev[::-1] if arm=="reverse" else rev)==a+b
    return " ".join(rev)
def row(p,y):return dict(format_version=2,loss_mode="assistant_only",messages=[
    dict(role="user",content=p),dict(role="assistant",content=y)])
manifest={}
for arm in arms:
    manifest[arm]={}
    for split in ("train","validation","development","confirmation"):
        data=[]; ids={}
        for i,p,a,b in src[split]:
            g=f"{split}-{i}-{p:04d}"
            ids[g]=[]
            selected=((a,b),(b,a)) if split in ("development","confirmation") else ((a,b),)
            for v,(a,b) in enumerate(selected):
                prompt=render(a,b); y=answer(a,b,arm); pref=enc(prompt+"\nResult:")
                all_=enc(prompt+"\nResult: "+y)
                assert all_[:len(pref)]==pref and len(all_)==len(pref)+4 and len(all_)<31 and 1 not in all_
                if split in ("train","validation"):
                    data.append(row(prompt,y))
                else:
                    name=f"{g}-{v}"
                    ids[g].append(name)
                    data.append(dict(id=name,kind="text",category=f"carry-{i}",prompt=prompt+"\nResult:",accepted=[y]))
        if split in ("train","validation"):
            path=f"{arm}.{split}.jsonl"
            Path(path).write_text("".join(map(j,data)))
        else:
            path=f"{arm}.{split}.answers.json"
            save(path,dict(schema_version=1,name=f"addition-{arm}-{split}",split="final" if split=="confirmation" else "development",max_new_tokens=6,items=data))
            save(f"{split}.groups.json",ids)
        manifest[arm][split]={"hash":h(path),"renders":len(data),"families":len(src[split])}
for split in ("train","validation"):
    files=[Path(f"{arm}.{split}.jsonl").read_text().splitlines() for arm in arms]
    for x,y in zip(*files,strict=True):
        a,b=[json.loads(u)["messages"] for u in (x,y)]
        assert a[0]==b[0] and a[1]["content"][::-1]==b[1]["content"]
save("source.json",dict(tokenizer_sha256=h(T),arms=manifest,pair_disjoint=True,carry_counts_per_mask=plan))
print(Path("source.json").read_text())
PY
"$P" source.py
cmp source.json "$RECIPE/results/source.json"
klab() { "$P" -m klab "$@"; }
for arm in normal reverse; do
  for s in 937 941; do
    cell="$D/$arm-$s"; mkdir -p "$cell"; export KLAB_WORK_DIR="$cell/state"
    klab config derive "$BASE" --set "name=\"mol-addition-$arm-$s\"" --set seed="$s" \
      --set model.hidden_dim=384 --set model.num_layers=6 --set model.num_heads=6 --set model.num_kv_heads=6 --set model.ffn_dim=1536 \
      --set "dataset.train_path=\"$D/$arm.train.jsonl\"" --set "dataset.validation_path=\"$D/$arm.validation.jsonl\"" \
      --set "dataset.cache_dir=\"$D/prepared\"" --set 'dataset.license="Study-authored deterministic arithmetic fixture"' \
      --set dataset.train_max_documents=10240 --set dataset.validation_max_documents=256 \
      --set dataset.train_max_tokens=327681 --set dataset.validation_max_tokens=8193 \
      --set training.micro_batch_size=64 --set training.seq_len=32 --set training.max_steps=4096 --set training.max_tokens=8388608 \
      --set optimizer.warmup_steps=100 --set 'optimizer.betas=[0.9,0.99]' \
      --set evaluation.every_steps=4096 --set checkpoint.every_steps=256 --set logging.every_steps=256 \
      --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml" >/dev/null
    klab config validate "$cell/run.yaml" --kind run > "$cell/validate.log"
    if [ "$s" = 937 ]; then
      klab data prepare "$cell/run.yaml" > "$cell/prepare.log" 2>&1
      tail -n1 "$cell/prepare.log" > "$cell/cache.txt"
    fi
  done
done
cat > native.py <<'PY'
from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer
import os,json,numpy as np
def h(f):return sha256(Path(f).read_bytes()).hexdigest()
tok=Tokenizer.from_file(os.environ["TOKENIZER"])
assert tok.token_to_id("<pad>")==0
records={}
results={}
for arm in ("normal","reverse"):
    cache=Path(Path(f"{arm}-937/cache.txt").read_text().strip())
    results[arm]={}
    for k,n in (("train",10240),("validation",256)):
        p=cache/f"{k}.npy"; g=cache/f"{k}_supervision.npy"
        x=np.load(p);m=np.load(g)
        assert x.shape==m.shape==(n*32+1,) and m.sum()==n*5
        b=np.lib.stride_tricks.sliding_window_view(x,33)[::32]; a=np.lib.stride_tricks.sliding_window_view(m,33)[::32]
        for i,(row,mask,src) in enumerate(zip(b[:,:-1],a[:,:-1],Path(f"{arm}.{k}.jsonl").read_text().splitlines(),strict=True)):
            pr,y=[z["content"] for z in json.loads(src)["messages"]]
            tokens=tok.encode(pr+"\nResult: "+y,add_special_tokens=False).ids
            assert row[:len(tokens)].tolist()==tokens and row[len(tokens)]==3
            assert np.flatnonzero(mask).tolist()==list(range(len(tokens)-4,len(tokens)+1))
        records[arm,k]=(b,a)
        results[arm][k]={"tokens_sha256":h(p),"mask_sha256":h(g)}
for k in ("train","validation"):
    (b,m),(o,j)=(records[arm,k] for arm in ("normal","reverse"))
    assert np.array_equal(m,j)
    assert np.array_equal(np.where(m,0,b)[:,:-1],np.where(m,0,o)[:,:-1])
    a0=b[:,:-1][m[:,:-1].astype(bool)].reshape(-1,5)
    a1=o[:,:-1][j[:,:-1].astype(bool)].reshape(-1,5)
    assert np.array_equal(a0[:,:4],a1[:,3::-1])
    assert np.array_equal(a0[:,4],a1[:,4])
Path("native.json").write_text(json.dumps({"records":results,"source_sha256":h("source.json"),"targets_update":320,"arm_change":"only four answer digits reverse order"},sort_keys=True)+"\n")
print("NATIVE_OK",h("native.json"))
PY
"$P" native.py
~~~

The measured native packing receipt hashes to
`9b35382494ff35eb6e6c8781bbcd86e526861f2fa75f4ed55ca52271294c6b5e`.
The matched data have identical pre-answer tokens and supervision positions.
The native target digits are reversed at the same four answer positions.

## Train and score development

Use the real, authorized free devices on your machine; the recorded run
used four distinct B70s. Keep the two-arm and two-start design if running
sequentially, and keep a separate run store for each cell.
The observer verifies accepted native batches; it never changes an update.
The concurrent wrapper below trains first and then scores on CPU.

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
x=np.lib.stride_tricks.sliding_window_view(x,33)[::32]
m=np.lib.stride_tricks.sliding_window_view(m,33)[::32]
seed=int(os.environ["ARITH_SEED"])
orders=[epoch_order(len(x),seed,e).tolist() for e in range(26)]
def digest(xx,yy,mm):
    return sha256(b"".join(np.ascontiguousarray(a,dtype=t).tobytes()
                          for a,t in ((xx,"<i8"),(yy,"<i8"),(mm,"u1")))).hexdigest()
orig=PyTorchEngine.train_update
with open(os.environ["ARITH_TRACE"],"x") as f:
    def trace(self,microbatches,step,valid_targets):
        assert valid_targets==320 and len(microbatches)==1
        e,b=divmod(step-1,160)
        rows=orders[e][b*64:(b+1)*64]
        u=x[rows]
        want=digest(u[:,:-1],np.where(m[rows,1:],u[:,1:],-100),u[:,:-1]!=0)
        (v,)=microbatches
        got=digest(v.inputs,v.targets,v.position_mask)
        assert got==want,(e,b,step,got,want)
        out=orig(self,microbatches,step,valid_targets)
        if out.outcome=="APPLIED":
            assert out.committed_targets==320
            f.write(json.dumps([step,320,got])+"\n"); f.flush()
        return out
    PyTorchEngine.train_update=trace
    try: main()
    finally: PyTorchEngine.train_update=orig
PY
cat > work.sh <<'SH'
set -euo pipefail
cd "$D"
trap 'x=$?; printf "%s\n" "$x" > "$D/work.exit"' EXIT
status=0
idx=0
for arm in normal reverse; do
  for s in 937 941; do
    (
      cell="$D/$arm-$s"; run="mol-addition-$arm-$s"
      export KLAB_WORK_DIR="$cell/state" ARITH_SEED="$s" ARITH_TRACE="$cell/observed.jsonl" ARITH_CACHE="$D/$arm-937/cache.txt"
      export ZE_AFFINITY_MASK="$idx"
      "$P" trace.py train "$cell/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE"
    ) > "$arm-$s/train.log" 2>&1 &
    pids="${pids-} $!"
    idx=$((idx+1))
  done
done
for pid in $pids; do wait "$pid" || status=$?; done
printf '%s\n' "$status" > "$D/training.exit"
test "$status" = 0
unset pids
for arm in normal reverse; do
  for s in 937 941; do
    (
      cell="$D/$arm-$s"; run="mol-addition-$arm-$s"
      export KLAB_WORK_DIR="$cell/state"
      for step in 0 256 512 1024 1536 2048 3072 4096; do
        stem=$(printf 'step_%08d_gen_' "$step")
        set -- "$cell/runs/$run/checkpoints/$stem"*
        test "$#" = 1 && test -d "$1" || exit 77
        "$P" -m klab checkpoint verify "$1" --json > "$cell/$step.verify.json"
        "$P" -m klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu \
           --answers "$D/$arm.development.answers.json" > "$cell/$step.eval.json"
        echo "SCORED $arm $s $step"
      done
    ) > "$arm-$s/score.log" 2>&1 &
    pids="${pids-} $!"
  done
done
for pid in $pids; do wait "$pid" || status=$?; done
printf '%s\n' "$status" > "$D/scoring.exit"
exit "$status"
SH
export D P B PROFILE
bash work.sh
cat > readout.py <<'PY'
from hashlib import sha256
from pathlib import Path
import collections,json
def r(p):return json.loads(Path(p).read_text())
def h(p):return sha256(Path(p).read_bytes()).hexdigest()
def ck(d,s,step):
    ds=list((d/"runs"/f"mol-addition-{d.name}"/"checkpoints").glob(f"step_{step:08d}_gen_*"))
    assert len(ds)==1 and ds[0].is_dir()
    return ds[0]
def w(d,s):return h(ck(d,s,0)/"weights-00001.safetensors")
g=r("gate.json")
group=r("development.groups.json")
assert len(group)==512
assert collections.Counter(int(name.split("-")[-2]) for name in group)=={i:64 for i in range(8)}
res={}
for s in g["seeds"]:
    dirs=[Path(f"{a}-{s}") for a in g["arms"]]
    assert w(*[dirs[0],s])==w(*[dirs[1],s])
    for arm,d in zip(g["arms"],dirs,strict=True):
        spec=Path(f"{arm}.development.answers.json")
        items={x["id"]:x["accepted"] for x in r(spec)["items"]}
        log=d/"observed.jsonl"
        trace=[json.loads(line) for line in log.read_text().splitlines()]
        assert len(trace)==g["applied_updates"]
        assert all(x[:2]==[i,g["targets_per_update"]] for i,x in enumerate(trace,1))
        history=[]
        for n in g["steps"]:
            path=d/f"{n}.eval.json"
            v=r(path)
            assert r(d/f"{n}.verify.json")["valid"]
            u=v["identity"]; a=v["answers"]
            assert a["sha256"]==h(spec) and len(a["items"])==1024
            assert u["step"]==n and u["tokens_seen"]==n*g["targets_per_update"]
            assert u["run_id"]==f"mol-addition-{arm}-{s}" and u["runtime"]["backend"]=="cpu"
            predicates={i["id"]:i["correct"] for i in a["items"] if i["accepted"]==items[i["id"]]}
            assert set(predicates)==set(items)
            strata=[0]*8
            for name,ids in group.items():
                assert len(ids)==2
                c=int(name.split("-")[-2]);strata[c]+=all(predicates[x] for x in ids)
            passed=min(strata)>=g["min_exact_pairs_each_carry_pattern"]
            history.append(dict(step=n,strict=sum(strata),strict_pairs_by_carry_mask=strata,
                 exact=sum(predicates.values()),pass_gate_at_save=passed,
                 ckpt_sha256=u["checkpoint_sha256"],native_eval_sha256=h(path)))
        i=next((i for i,t in enumerate(history[:-1]) if t["pass_gate_at_save"] and history[i+1]["pass_gate_at_save"]),None)
        meets=i is not None and history[-1]["pass_gate_at_save"]
        res[d.name]=dict(seed=s,arm=arm,trace_sha256=h(log),start_weights_sha256=w(d,s),
             qualified=meets,sustained_first_step=None if not meets else history[i]["step"],history=history)
out=dict(gate_sha256=h("gate.json"),native_audit_sha256=h("native.json"),
         source_sha256=h("source.json"),results=res,holdout_scored=False)
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
print("RESULT",h("result.json"))
for k,v in res.items():
    print(k,"qualified",v["qualified"],v["sustained_first_step"],[(z["step"],z["strict"],z["exact"],min(z["strict_pairs_by_carry_mask"])) for z in v["history"]])
PY
test "$(cat work.exit)" = 0
python3 readout.py
~~~

The checkpoint and native-evaluation hashes identify the observed artifacts.
A replay should compare the exact per-item outcomes rather than the JSON
file bytes which include runtime metadata. Keep confirmation unscored and
large artifacts out of Git.

## Saved-prediction diagnostic

To count the size of endpoint and late-checkpoint errors without another forward:

~~~sh
python3 - <<'PY'
import json,re
from pathlib import Path
from collections import Counter,defaultdict
def read(p): return json.loads(Path(p).read_text())
result={}
for arm in ("normal","reverse"):
  g={i["id"]:[int(t.replace(" ","")) for t in re.findall(r"\d \d \d",i["prompt"])] for i in read(f"{arm}.development.answers.json")["items"]}
  for s in (937,941):
    d=Path(f"{arm}-{s}")
    for st in (3072,4096):
      a=read(d/f"{st}.eval.json")["answers"]["items"]
      z=Counter(); offsets=Counter()
      for i in a:
        if i["correct"]: continue
        ans=i["normalized_answer"]
        if not re.fullmatch(r"\d(?: \d){3}",ans): z["non_four_digit"]+=1; continue
        a1,b1=g[i["id"]]
        plain=int(ans.replace(" ","")[::(-1 if arm=="reverse" else 1)])
        ds=a1+b1-plain; offsets[str(ds)]+=1
        modnocarry=sum(((a1//(10**k)%10+b1//(10**k)%10)%10)*10**k for k in range(3))
        z["wrong_four_digit"]+=1
        if plain==modnocarry:z["no_carry"]+=1
        if abs(ds) in (10,100,1000):z["single_carry_sized_delta"]+=1
      result[f"{arm}-{s}-{st}"]={"diagnostic":z,"top_offsets":offsets.most_common(8)}
print(json.dumps(result,sort_keys=True))
PY
~~~
