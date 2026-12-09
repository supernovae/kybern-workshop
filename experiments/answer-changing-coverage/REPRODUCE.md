# Replay the answer-changing coverage baseline

Use the verified [receipt-pointer runtime and tokenizer](../receipt-pointer/REPRODUCE.md)
and derive its [selectivity base configuration](../receipt-pointer-selectivity/REPRODUCE.md);
no earlier training or weights are needed here. Use the same Lab commit
as the [record](README.md). Set `RECIPE` to this directory, `BASE` to the
selectivity base YAML with its tokenizer bound, `PROFILE` to the authorized
B70 profile, and `PY` to that interpreter with Lab on `PYTHONPATH`.
The tokenizer `$B/assets/tokenizer.json` must match the SHA-256 in
[source-contract.json](source-contract.json). Choose a fresh absolute
scratch directory `D`. Place the following scripts there. Do not run
the unqualified treatment or score the confirmation panel by default.

~~~sh
set -euo pipefail
: "${RECIPE:?}" "${BASE:?}" "${PROFILE:?}" "${PY:?}" "${B:?}" "${D:?}"
mkdir -p "$D"
cd "$D"
export B PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZER="$B/assets/tokenizer.json"
export KLAB_WORK_DIR="$D/preflight"
cp "$RECIPE/gates.json" gates.json
klab() { "$PY" -m klab "$@"; }
cat > source.py <<'MOL_COVERAGE_PY'
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json, os
from random import Random
from tokenizers import Tokenizer
from klab.data.packing import epoch_order

B=Path(os.environ["B"])
T=B/"assets/tokenizer.json"
def digest(p): return sha256(p.read_bytes()).hexdigest()
assert digest(T)=="80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0"
tokenizer=Tokenizer.from_file(str(T))
def enc(s): return tokenizer.encode(s,add_special_tokens=False).ids
def j(x): return json.dumps(x,sort_keys=True,separators=(",",":"))+"\n"
def write(name,x): Path(name).write_text(j(x))
def shuffled(a,seed):
    a=list(a); Random(seed).shuffle(a); return a
keys=[f"{a}_{b}_{c}" for a,b,c in product("abcdefgh","abcdefgh","mnpqrstw")]
width=Counter(map(lambda k:len(enc(" "+k)),keys)).most_common(1)[0][0]
keys=[k for k in keys if len(enc(" "+k))==width]
assert len(keys)>200
splits=shuffled(keys,512309)
key_families=dict(train=splits[:-72],validation=splits[-72:-48],development=splits[-48:-24],confirmation=splits[-24:])
assert all(len(v)==len(set(v)) for v in key_families.values())
worlds={}
for i,(name,ks) in enumerate(key_families.items()):
    n=dict(train=4096,validation=128,development=64,confirmation=64)[name]
    worlds[name]=[tuple(pair[::(-1 if i%2 else 1)]) for i,pair in
                  enumerate(shuffled(combinations(sorted(ks),2),17190+i)[:n])]
    assert len(worlds[name])==n
    assert len({tuple(sorted(k)) for k in worlds[name]})==n
def render(pair,q,z,p):
    vals=("pass","fail")[::(-1 if p else 1)]
    a,b=pair
    h=f"Record: {a} {vals[0]} A\nRecord: {b} {vals[1]} B\nCheckpoint: ?\nTag: {'AB'[z]} {'LR'[q]}"
    want=vals[q]
    prefix=enc(h+"\nResult:"); ids=enc(h+"\nResult: "+want)
    assert ids[:len(prefix)]==prefix and len(ids)-len(prefix)==2 and len(ids)<=62
    assert want==("pass","fail")[q^p]
    return h,want,len(ids)
def row(prompt,want):
    return dict(format_version=2,loss_mode="assistant_only",messages=[
        dict(role="user",content=prompt),dict(role="assistant",content=want)])
matrix=list(product(range(2),repeat=3))
baseline=[];decisive=[]; meta=[]; columns=Counter()
for block in range(32):
    curr=worlds["train"][block*128:(block+1)*128]
    design=sum((shuffled(matrix*4,9900+block*4+u) for u in range(4)),[])
    pairs=[(pair,(q,z,p)) for pair,(q,z,p) in zip(curr,design,strict=True)]
    for phase in (0,1):
        for (a,b),(q,z,p) in pairs:
            qz=((q,z^phase),(q^phase,z))
            copies=[render((a,b),*t,p) for t in qz]
            assert len({x[2] for x in copies})==1
            base,dec=copies
            assert (base[1]!=dec[1])==bool(phase)
            baseline.append(j(row(*base[:2])));decisive.append(j(row(*dec[:2])))
            meta.append(dict(world=[a,b],q=q,z=z,p=p,block=block,phase=phase))
            for arm,(v,u) in enumerate(qz):columns[block,phase,arm,v,u,v^p]+=1
assert len(columns)==32*2*2*8 and set(columns.values())=={16}
for jx in range(0,len(meta),32):
    assert len({(x["block"],x["phase"]) for x in meta[jx:jx+32]})==1
    assert Counter((x["q"],x["z"],x["p"]) for x in meta[jx:jx+32])=={k:4 for k in matrix}
assert all((a==b)==(x["phase"]==0) for a,b,x in zip(baseline,decisive,meta,strict=True))
assert len(set(baseline))==len(set(decisive))==8192
write("optimizer-source-contract.json",dict(sites=len(meta),first_phase_rows=4096,decisive_pairs=4096,wording_decisive_pairs=0,
    per_block_phase_factorial_count=16,per_update_factorial_count=4,worlds_by_split={k:len(v) for k,v in worlds.items()},
    tokenizer_sha256=digest(T),notes="Native epoch order inverted before packing. Compare actual observed optimizer batch digests before treatment."))
for s in (853,857):
    for name,observed in (("wording",baseline),("decisive",decisive)):
        perm=epoch_order(len(observed),s,0).tolist()
        raw=[None]*len(observed)
        for i,k in enumerate(perm):raw[k]=observed[i]
        assert [raw[k] for k in perm]==observed
        Path(f"{name}-{s}.jsonl").write_text("".join(raw))
for split in ("validation","development","confirmation"):
    raw=[];items=[];groups={}
    for i,pair in enumerate(worlds[split]):
        p=int(sha256(f"{split}:{pair!r}:orientation".encode()).hexdigest(),16)%2
        ids=[]
        for q,z in product((0,1),repeat=2):
            prompt,want,_=render(pair,q,z,p); id=f"{split}-{i:03d}-{q}-{z}"
            raw.append(j(row(prompt,want)))
            items.append(dict(id=id,kind="text",category=f"pointer-{q}",prompt=prompt+"\nResult:",accepted=[want]))
            ids.append(id)
        assert len({items[-1]["accepted"][0],items[-3]["accepted"][0]})==2
        groups[f"{split}-{i:03d}"]=ids
    if split=="validation": Path("validation.jsonl").write_text("".join(raw));continue
    write(f"{split}.answers.json",dict(schema_version=1,name=f"answer-changing-coverage-{split}",
        split="final" if split=="confirmation" else "development",max_new_tokens=6,items=items))
    write(f"{split}.groups.json",groups)
print("source audit passed",len(meta),[len(k) for k in key_families.values()],digest(Path("optimizer-source-contract.json")))
MOL_COVERAGE_PY
cat > native-pack.py <<'MOL_COVERAGE_PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,os
import numpy as np
from klab.data.packing import epoch_order
from klab.evaluation.answers import read_answers
from tokenizers import Tokenizer
T=Tokenizer.from_file(os.environ["TOKENIZER"])
def h(buf): return sha256(buf).hexdigest()
def rows(buf):
    return np.lib.stride_tricks.sliding_window_view(buf,65)[::64]
def batch_digest(tokens, mask):
    return h(b"".join(np.ascontiguousarray(x,dtype=y).tobytes()
               for x,y in ((tokens[:,:-1],"<i8"),(np.where(mask[:,1:],tokens[:,1:],-100),"<i8"),(tokens[:,:-1]!=T.token_to_id("<pad>"),"u1"))))
checks={}; cross={}
for s in (853,857):
    stores={}
    for arm in ("wording","decisive"):
        cell=f"{arm}-{s}"
        store=Path(Path(cell,"cache.txt").read_text().strip())
        arr={x:np.load(store/f"{x}.npy") for x in ("train","train_supervision","validation","validation_supervision")}
        for part,n in (("train",8192),("validation",512)):
            tok=arr[part]; mask=arr[part+"_supervision"]
            assert tok.shape==mask.shape==(n*64+1,) and mask.sum()==n*3
            src=Path(f"{cell}.jsonl" if part=="train" else "validation.jsonl").read_text().splitlines()
            assert len(src)==n
            for i,line in enumerate(src):
                x=json.loads(line)
                prompt,answer=[m["content"] for m in x["messages"]]
                ids=T.encode(prompt+"\nResult: "+answer,add_special_tokens=False).ids
                off=i*64
                assert tok[off:off+len(ids)].tolist()==ids and tok[off+len(ids)]==3
                assert np.flatnonzero(mask[off:off+64]).tolist()==list(range(len(ids)-2,len(ids)+1))
        stores[arm]=arr
    order=epoch_order(8192,s,0)
    x,y=(stores[z] for z in ("wording","decisive"))
    assert np.array_equal(x["validation"],y["validation"])
    assert np.array_equal(x["validation_supervision"],y["validation_supervision"])
    a,b=rows(x["train"])[order],rows(y["train"])[order]
    m,mb=rows(x["train_supervision"])[order],rows(y["train_supervision"])[order]
    assert np.array_equal(m,mb)
    assert np.all(m[:,1:].sum(axis=1)==3)
    assert np.any(a!=b,axis=1).sum()==4096
    expected=[]
    for u in range(256):
        z=slice(u*32,(u+1)*32)
        aa,bb,mm=a[z],b[z],m[z]
        assert np.array_equal(aa,bb)==(u%8<4),u
        assert Counter(tuple(tx[ok]) for tx,ok in zip(aa,mm))==Counter(tuple(tx[ok]) for tx,ok in zip(bb,mm)),u
        expected.append([u+1,96,batch_digest(aa,mm),batch_digest(bb,mm)])
    checks[str(s)]=expected
    cross[s]=(a,b,m)
aa,bb,mm=cross[853]
cc,dd,mn=cross[857]
assert np.array_equal(mm,mn)
transitions={}
for name,x,y in (("wording",aa,cc),("decisive",bb,dd)):
    assert np.array_equal(x[:,:-1],y[:,:-1]), name
    diff=np.argwhere(x!=y)
    assert all(i==64 and not mm[r,i] for r,i in diff)
    transitions[name]=len(diff)
print("Cross-start differences only on masked final-position targets:",transitions)
p=Path("native-pack-audit.json")
p.write_text(json.dumps(dict(gates_sha256=h(Path("gates.json").read_bytes()),
    tokenizer_sha256=h(Path(os.environ["TOKENIZER"]).read_bytes()),train_rows=8192,
    primary_shared_rows=4096,targets_per_update=96,matched_targets=24576,
    dev_and_final_panel_hashes={p:read_answers(Path(p))[1] for p in ("development.answers.json","confirmation.answers.json")},
    masked_boundary_target_differences=transitions,optimizer_visible_expected=checks),sort_keys=True)+"\n")
print("native packing and expected batch trace pass",h(p.read_bytes()))
MOL_COVERAGE_PY
"$PY" source.py
cmp optimizer-source-contract.json "$RECIPE/source-contract.json"
for seed in 853 857; do
  for arm in wording decisive; do
    cell="$D/$arm-$seed"
    mkdir -p "$cell"
    klab config derive "$BASE" \
       --set "name=\"mol-coverage-$arm-$seed\"" --set seed="$seed" --set model.hidden_dim=192 \
       --set model.num_layers=2 --set model.ffn_dim=608 \
       --set "dataset.train_path=\"$D/$arm-$seed.jsonl\"" --set "dataset.validation_path=\"$D/validation.jsonl\"" \
       --set "dataset.cache_dir=\"$D/prepared\"" --set dataset.train_max_documents=8192 \
       --set dataset.validation_max_documents=512 --set dataset.train_max_tokens=524289 --set dataset.validation_max_tokens=32769 \
       --set training.max_steps=256 --set training.max_tokens=524288 \
       --set evaluation.every_steps=256 --set checkpoint.every_steps=8 --set logging.every_steps=8 \
       --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml"
    klab config validate "$cell/run.yaml" --kind run
    klab data prepare "$cell/run.yaml" > "$cell/prepare.log" 2>&1
    tail -n1 "$cell/prepare.log" > "$cell/cache.txt"
  done
done
"$PY" native-pack.py
sha256sum native-pack-audit.json
~~~

The expected pack audit is `01706d562bac0f94ba82b66be5ef879c9710e74a4cff0664bbffd53cab69a2c1`.
The equality check binds the actual schedule before training, including
the trainer's masked target and position-mask conventions. Neither
prepared array nor checkpoint belongs in Git.

## Ordinary baseline and native scoring

Use only free, authorized hardware. The measured runs used physical
B70 ordinals 0 and 2; select equivalent free cards on your machine.
The observer only fingerprints arguments and returns the native
training update unchanged. It makes any mismatch fail before updating.

~~~sh
cat > trace.py <<'MOL_COVERAGE_PY'
"""Observe native accepted batches; do not rewrite tensors or updates."""
from hashlib import sha256
import json, os
from pathlib import Path
import numpy as np
from klab.cli.entry import main
from klab.engines.pytorch import PyTorchEngine
base=json.loads(Path("native-pack-audit.json").read_text())
arm,seed=os.environ["COVERAGE_ARM"],os.environ["COVERAGE_SEED"]
expected=base["optimizer_visible_expected"][seed]
column={"wording":2,"decisive":3}[arm]
original=PyTorchEngine.train_update
path=Path(os.environ["COVERAGE_TRACE"])
with path.open("x",encoding="utf8") as trace:
    def observed(self, microbatches, step, valid_targets):
        assert len(microbatches)==1 and valid_targets==96
        mb=microbatches[0]; assert mb.inputs.shape==mb.targets.shape==(32,64)
        assert mb.position_mask is not None and mb.loss_weights is None
        tags=[(mb.inputs,"<i8"),(mb.targets,"<i8"),(mb.position_mask,"u1")]
        digest=sha256(b"".join(np.ascontiguousarray(a,dtype=dt).tobytes() for a,dt in tags)).hexdigest()
        assert expected[step-1][:2]==[step,valid_targets]
        assert digest==expected[step-1][column], (step,digest,expected[step-1][column])
        out=original(self,microbatches,step,valid_targets)
        if out.outcome=="APPLIED":
            assert out.committed_targets==valid_targets
            trace.write(json.dumps([step,valid_targets,digest])+"\n"); trace.flush()
        return out
    PyTorchEngine.train_update=observed
    try: main()
    finally: PyTorchEngine.train_update=original
MOL_COVERAGE_PY
cat > summarize-baseline.py <<'MOL_COVERAGE_PY'
from hashlib import sha256
from pathlib import Path
import json

def r(p):return json.loads(Path(p).read_text())
def h(p):return sha256(Path(p).read_bytes()).hexdigest()
a=r("native-pack-audit.json")
g=r("gates.json")
assert h("gates.json")==a["gates_sha256"]
groups=r("development.groups.json")
items={x["id"]:x for x in r("development.answers.json")["items"]}
assert len(groups)==64 and len(items)==256 and h("development.answers.json")==a["dev_and_final_panel_hashes"]["development.answers.json"]
allres={}
for s in ("853","857"):
    folder=Path(f"wording-{s}")
    got=[json.loads(x) for x in (folder/"verified-observed.jsonl").read_text().splitlines()]
    want=[row[:3] for row in a["optimizer_visible_expected"][s]]
    assert len(got)==256 and got==want
    traj=[]
    for n in g["steps"]:
        verify=r(folder/f"{n}.verify.json")
        p=folder/f"{n}.eval.json"; e=r(p); identity=e["identity"]
        assert verify["valid"] and identity["step"]==n and identity["tokens_seen"]==n*96
        assert e["answers"]["sha256"]==h("development.answers.json")
        assert identity["run_id"]==f"mol-answer-wording-{s}-verified"
        assert identity["runtime"]["backend"]=="cpu"
        q={x["id"]:x["correct"] for x in e["answers"]["items"] if x["accepted"]==items[x["id"]]["accepted"]}
        assert q.keys()==items.keys()
        traj.append(dict(step=n,strict=sum(all(q[z] for z in m) for m in groups.values()),
            items=sum(q.values()),checkpoint_sha256=identity["checkpoint_sha256"],native_eval_sha256=h(p)))
    i=next((i for i,t in enumerate(traj[:-1]) if min(t["strict"],traj[i+1]["strict"])>=58),None)
    partial=[] if i is None else [t["step"] for t in traj[:i] if t["step"]>0 and 8<=t["strict"]<=57]
    qualified=bool(partial) and traj[-1]["strict"]>=58
    allres[s]=dict(trajectory=traj,first_sustained_step=None if i is None else traj[i]["step"],
        partial_saves=partial,qualified=qualified,batch_trace_sha256=h(folder/"verified-observed.jsonl"))
out=dict(seeds=allres,gate=all(x["qualified"] for x in allres.values()),native_pack_sha256=h("native-pack-audit.json"),
    predeclared_gate_sha256=h("gates.json"),purpose="both ordinary starts must exhibit partial acquisition before a sustained pass and retain the skill at cutoff")
Path("baseline-result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
print(json.dumps({k:dict(trajectory=[[t["step"],t["strict"],t["items"]] for t in v["trajectory"]],qualified=v["qualified"],partial_saves=v["partial_saves"]) for k,v in allres.items()}))
print("treatment_gate",out["gate"],"result",h("baseline-result.json"))
MOL_COVERAGE_PY
for seed in 853 857; do
  cell="$D/wording-$seed"
  (
    export KLAB_WORK_DIR="$cell/state" COVERAGE_ARM=wording COVERAGE_SEED="$seed"
    export COVERAGE_TRACE="$cell/verified-observed.jsonl"
    if [ "$seed" = 853 ]; then export ZE_AFFINITY_MASK=0; else export ZE_AFFINITY_MASK=2; fi
    "$PY" trace.py train "$cell/run.yaml" --require-prepared \
      --run-id "mol-answer-wording-$seed-verified" --runtime-profile "$PROFILE"
  )
done
for seed in 853 857; do
  cell="$D/wording-$seed"
  export KLAB_WORK_DIR="$cell/state"
  for n in $(jq -r '.steps[]' gates.json); do
    stem=$(printf 'step_%08d_gen_' "$n")
    set -- "$cell/runs/mol-answer-wording-$seed-verified/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1"
    klab checkpoint verify "$1" --json > "$cell/$n.verify.json"
    klab eval "mol-answer-wording-$seed-verified" --runs-dir "$cell/runs" \
      --checkpoint "$1" --backend cpu --answers "$D/development.answers.json" > "$cell/$n.eval.json"
  done
done
"$PY" summarize-baseline.py
~~~

The optional diagnostic used the same checkpoint verification and CPU
execution for saved steps 200, 208, 216, 224, 232, 240 and 248. Join
exact results to `development.groups.json` by item ID and pass a group
only when all four cells pass. Do not mix these extra observations into
the prespecified gate or infer any treatment effect.
