# Replay the receipt OR adaptation

Run the original [composition recipe and frozen OR section](../receipt-pointer-composition/REPRODUCE.md).
Set AND to the original scratch root and TOKENIZER to that recipe's pinned
tokenizer. Set D to an empty scratch directory. Use the same Model Lab pin,
and the Python and runtime profile in PY and PROFILE. Paths should be absolute.
GPU0 and GPU1 are distinct free B70 ordinals; the recorded pair used 0 and 2.

To verify the dataset without training, stop after pack-audit.json and
compare it and protocol.json with the checked-in receipts. A differently
serialized or numerically different checkpoint should be reported as such.

~~~sh
set -euo pipefail
: "${D:?}" "${AND:?}" "${TOKENIZER:?}" "${PY:?}" "${PROFILE:?}" "${GPU0:?}" "${GPU1:?}"
test "$GPU0" != "$GPU1"
mkdir -p "$D"
cd "$D"
export PY PROFILE GPU0 GPU1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export KLAB_WORK_DIR="$D/lab"
klab() { "$PY" -m klab "$@"; }
cat > build.py <<'OR_ADAPT_EOF'
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json,sys
from tokenizers import Tokenizer
base=Path(sys.argv[1])
tok=Tokenizer.from_file(sys.argv[2])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(Path(p).read_text())
def emit(x): return json.dumps(x,sort_keys=True)+"\n"
def atom(a,b,z):
    x,y=[l.split()[2] for l in (a,b)]
    return {"L":x,"R":y,"U":x if x==y else "skip"}[z.split()[-1]]
def to_or(t):
    rows=t.splitlines()
    assert rows[-1]=="Judge: C" and len(rows)==9
    u=atom(*rows[1:4]); v=atom(*rows[5:8])
    a="pass" if "pass" in (u,v) else "skip" if "skip" in (u,v) else "fail"
    return t.removesuffix("Judge: C")+"Judge: D",a
old=rd(base/"protocol.json")
assert all(h(base/f)==d for f,d in old["files"].items())
cold=rd(base/"or-cold/result.json")
for rows in cold["cells"].values():
    assert all(x["demorgan_reuse"]["strict"]==16 and x["typed_operand_or"]["strict"]==16 for x in rows["scopes"].values())
for split in ("train","validation"):
    worlds=defaultdict(list)
    for l in (base/f"{split}.jsonl").read_text().splitlines():
        d=json.loads(l)
        q,y=[z["content"] for z in d["messages"]]
        ss=q.splitlines()
        assert len(ss)==9
        ks=tuple(ss[i].split()[1] for i in (1,2,5,6))
        worlds[ks].append((q,y))
    assert len(worlds)==(32 if split=="train" else 8) and all(len(v)==432 for v in worlds.values())
    selected=sorted(worlds)[:8]
    remixed=[]
    for k in selected:
        for q,y in worlds[k]:
            remixed.append((q,y))
            if q.endswith("Judge: C"):
                remixed.append(to_or(q))
    assert len(remixed)==4608 and len(set(remixed))==4608
    if split=="train": Random(202612090442).shuffle(remixed)
    with Path(f"{split}.jsonl").open("w") as f:
        for q,y in remixed:
            x=tok.encode(q+"\nResult:",add_special_tokens=False).ids
            z=tok.encode(q+"\nResult: "+y,add_special_tokens=False).ids
            assert z[:len(x)]==x and len(z)==len(x)+2 and len(z)<=126
            f.write(emit(dict(format_version=2,loss_mode="assistant_only",messages=[dict(role="user",content=q),dict(role="assistant",content=y)])))
items=[]
for i in range(6): items.extend(rd(base/f"held.{i}.json")["items"])
for i in range(2): items.extend(rd(base/f"or-cold/or.{i}.json")["items"])
assert len(items)==len({x["id"] for x in items})==9216
for i in range(8):
    Path(f"held.{i}.json").write_text(emit(dict(schema_version=1,split="development",name=f"receipt-or-adapt-{i}",max_new_tokens=6,items=items[i*1152:(i+1)*1152])))
groups=rd(base/"groups.json")+[dict(world=r["world"],scope="or-"+r["scope"],items=[x[0] for x in r["items"]]) for r in rd(base/"or-cold/or-groups.json")]
assert len(groups)==160
Path("groups.json").write_text(emit(groups))
files=["train.jsonl","validation.jsonl","groups.json",*(f"held.{i}.json" for i in range(8))]
p=dict(schema_version=1,seeds=[619,773],source_parent_steps={"619":1024,"773":512},checkpoints=[32,64,128,256],
       budget_targets=24576,train_worlds=8,old_and_new_rows=[3456,1152],targets_per_update=96,
       scope="One weight-promotion baseline from qualified AND checkpoints, with a new supervised OR marker and legacy rehearsal, not an ablation of rehearsal or general neural reasoning. Eight support worlds and complete row shapes.",
       gate="In both parent seeds by 256 child steps, >=15/16 strict held worlds in each new OR scope and each old A/B/AND scope. Report first observed crossing and do not retune only to force the gate.",
       cold_result_sha256=h(base/"or-cold/result.json"),parent_study_sha256=h(base/"result.json"),files={f:h(f) for f in files})
Path("protocol.json").write_text(emit(p))

OR_ADAPT_EOF
cat > audit.py <<'OR_ADAPT_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,numpy as np,sys
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[1])
def h(x): return sha256(Path(x).read_bytes()).hexdigest()
p=json.loads(Path("protocol.json").read_text())
assert all(h(k)==v for k,v in p["files"].items())
d,=list(Path("prepared").glob("*/manifest.json"))
d=d.parent
r={"protocol_sha256":h("protocol.json")}
for name in ("train","validation"):
    x=np.load(d/f"{name}.npy"); m=np.load(d/f"{name}_supervision.npy")
    assert len(x)==len(m)==4608*128+1 and m.sum()==4608*3 and not m[-1]
    modes=Counter()
    for i,l in enumerate(Path(f"{name}.jsonl").read_text().splitlines()):
        s,y=[z["content"] for z in json.loads(l)["messages"]]
        mode=s.splitlines()[-1].split()[-1]; modes[mode]+=1
        ids=tok.encode(s+"\nResult: "+y,add_special_tokens=False).ids
        assert x[i*128:i*128+len(ids)].tolist()==ids and x[i*128+len(ids)]==3
        assert np.flatnonzero(m[i*128:(i+1)*128]).tolist()==list(range(len(ids)-2,len(ids)+1))
    assert modes=={a:1152 for a in "ABCD"}
    r[name]=dict(modes=modes,targets=int(m.sum()),packed_sha256=h(d/f"{name}.npy"),mask_sha256=h(d/f"{name}_supervision.npy"))
Path("pack-audit.json").write_text(json.dumps(r,sort_keys=True)+"\n")

OR_ADAPT_EOF
cat > collect.py <<'OR_ADAPT_EOF'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
def rd(s): return json.loads(Path(s).read_text())
def h(s): return sha256(Path(s).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==v for f,v in p["files"].items())
groups=rd("groups.json")
assert len(groups)==160 and set(Counter(r["scope"] for r in groups).values())=={16}
out={"schema_version":1,"protocol_sha256":h("protocol.json"),"pack_audit_sha256":h("pack-audit.json"),"cells":{}}
for seed in p["seeds"]:
    d=Path(f"seed-{seed}")
    parent=rd(d/"parent.verify.json")
    start=rd(d/"0.verify.json")
    assert parent["valid"] and start["valid"]
    a,b=([x["sha256"] for x in q["files"] if x["name"].endswith(".safetensors")] for q in (parent,start))
    assert len(a)==1 and a==b,(a,b)
    traj={}
    for step in p["checkpoints"]:
        assert rd(d/f"{step}.verify.json")["valid"]
        ok={}; reports={}; first=None
        for i in range(8):
            panel=f"held.{i}.json"; q=d/f"{step}.{i}.eval.json"; r=rd(q); ident=r["identity"]
            assert ident["run_id"]==f"mol-pointer-or-adapt-{seed}-b70"
            assert ident["config"]["seed"]==seed and ident["step"]==step and ident["tokens_seen"]==96*step
            assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
            assert r["answers"]["sha256"]==h(panel) and (first is None or ident==first)
            first=ident
            truth={x["id"]:x for x in rd(panel)["items"]}
            assert len(truth)==len(r["answers"]["items"])==1152
            for x in r["answers"]["items"]:
                j=x["id"]; assert j not in ok and truth[j]["accepted"]==x["accepted"] and truth[j]["category"]==x["category"]
                ok[j]=x["correct"]
            reports[str(q)]=h(q)
        assert len(ok)==9216 and set(ok)=={j for g in groups for j in g["items"]}
        by={}
        for scope in sorted({r["scope"] for r in groups}):
            vals=[x["items"] for x in groups if x["scope"]==scope]
            by[scope]={"strict":sum(all(ok[j] for j in row) for row in vals),"right":sum(ok[j] for row in vals for j in row),"worlds":16,"items":sum(map(len,vals))}
        traj[step]=dict(scopes=by,checkpoint_sha256=first["checkpoint_sha256"],eval_sha256=reports)
        print(seed,step,{k:v["strict"] for k,v in by.items()},flush=True)
    out["cells"][seed]={"initial_weights_match":a[0],"trajectory":traj,
     "first_all_scope_pass":next((step for step,r in traj.items() if all(x["strict"]>=15 for x in r["scopes"].values())),None),
     "qualified":all(x["strict"]>=15 for x in traj[256]["scopes"].values())}
out["passed_both"]=all(x["qualified"] for x in out["cells"].values())
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")

OR_ADAPT_EOF
cat > launch.sh <<'OR_ADAPT_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
test -f READY
K="$PY"
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
for seed in 619 773; do
 (
  set -e
  cli="mol-pointer-or-adapt-$seed-b70"; d="$PWD/seed-$seed"
  export KLAB_WORK_DIR="$d/lab"
  if [ "$seed" = 619 ]; then export ZE_AFFINITY_MASK="$GPU0"; else export ZE_AFFINITY_MASK="$GPU1"; fi
  k train "$d/run.yaml" --require-prepared --run-id "$cli" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 32 64 128 256; do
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
 for step in 32 64 128 256; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/seed-$seed/runs/mol-pointer-or-adapt-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3 4 5 6 7; do printf '%s %s %s %s\n' "$seed" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; seed=$1; step=$2; cp=$3; i=$4; d="$PWD/seed-$seed"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-or-adapt-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log

OR_ADAPT_EOF

"$PY" build.py "$AND" "$TOKENIZER"
klab config derive "$AND/base.yaml" --set 'name="mol-pointer-or-adapt"' \
  --set "dataset.cache_dir=\"$D/prepared\"" --set "dataset.train_path=\"$D/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/validation.jsonl\"" \
  --set dataset.train_max_documents=4608 --set dataset.validation_max_documents=4608 \
  --set dataset.train_max_tokens=589825 --set dataset.validation_max_tokens=589825 \
  --set training.max_steps=256 --set optimizer.peak=0.0003 --set optimizer.floor=0.0003 \
  --set optimizer.warmup_steps=8 --set evaluation.every_steps=256 \
  --set checkpoint.every_steps=32 --output base.yaml
klab config validate base.yaml --kind run
klab data prepare base.yaml --cold-verify
"$PY" audit.py "$TOKENIZER"

# Only needed to reproduce training.
for seed in 619 773; do
  if [ "$seed" = 619 ]; then step=1024; else step=512; fi
  run="mol-pointer-composition-$seed-b70"
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$AND/seed-$seed/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  parent="$1"
  cell="$D/seed-$seed"
  mkdir "$cell"
  klab checkpoint verify "$parent" --json > "$cell/parent.verify.json"
  klab config derive base.yaml --set "seed=$seed" \
    --set "training.parent_checkpoint=\"$parent\"" \
    --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml"
  klab config validate "$cell/run.yaml" --kind run
done
date -u +%FT%TZ > READY
bash launch.sh
~~~

## Replay the alternate route

The parent and child checkpoints and original eval results remain
unchanged. This uses native CPU evaluation only. Compare its result.json
with results/right-route.json.

~~~sh
set -euo pipefail
export BASE="$D" AND PY
mkdir "$BASE/right-route"
cd "$BASE/right-route"
cat > panels.py <<'RIGHT_ROUTE_EOF'
from pathlib import Path
from hashlib import sha256
import json
def read(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=read("../protocol.json")
items={}
for i in range(6):
    q=f"../held.{i}.json"
    assert h(q)==p["files"][f"held.{i}.json"]
    for r in read(q)["items"]:
        assert r["id"] not in items
        items[r["id"]]=r
rows=[]
for j,b in items.items():
    if b["category"]!="right": continue
    a=items[j[:-1]+"A"]; s=b["prompt"].splitlines()
    assert s[0]=="Left:" and s[4]=="Right:" and s[8:]==["Judge: B","Result:"]
    assert a["prompt"]=="\n".join(s[:8]+["Judge: A","Result:"])
    for route,q in [("sham",a["prompt"]),("swap","\n".join(s[:1]+s[5:8]+s[4:5]+s[1:4]+["Judge: A","Result:"]))]:
        rows.append(dict(b,id=route+":"+j,prompt=q))
assert len(rows)==4608 and len({row["prompt"] for row in rows})==4608
for i in range(4):
    Path(f"panel.{i}.json").write_text(json.dumps(dict(schema_version=1,split="development",name=f"right-route-{i}",max_new_tokens=6,items=rows[i*1152:(i+1)*1152]),sort_keys=True)+"\n")
RIGHT_ROUTE_EOF
cat > score.py <<'RIGHT_ROUTE_EOF'
from pathlib import Path
from hashlib import sha256
import json,os
def read(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
base=read("../result.json"); par=Path(os.environ["AND"]); hist=read(par/"result.json")
group={str(g["world"]):g["items"] for g in read("../groups.json") if g["scope"]=="right"}
assert len(group)==16 and all(len(x)==144 for x in group.values())
out={"scope":"Exploratory no-update right-route intervention on the previously analyzed development worlds.","sources":{"adaptation":h("../result.json"),"parent":h(par/"result.json"),"panels":{f"panel.{i}.json":h(f"panel.{i}.json") for i in range(4)}},"cells":{}}
for seed,parent_step in (("619","1024"),("773","512")):
    out["cells"][seed]={}
    for mode in ("frozen","adapted"):
        if mode=="adapted":
            snap=base["cells"][seed]["trajectory"]["256"]
            paths=((Path("..")/f,d) for f,d in snap["eval_sha256"].items())
        else:
            snap=hist["runs"][seed]["trajectory"][parent_step]
            paths=((par/f,d) for f,d in snap["eval_sha256"].items())
        direct={}
        for f,d in paths:
            assert h(f)==d
            for x in read(f)["answers"]["items"]:
                if x["category"]=="right":
                    assert x["id"] not in direct
                    direct[x["id"]]=x["correct"]
        assert set(direct)=={j for ids in group.values() for j in ids}
        route={"direct":direct,"sham":{},"swap":{}}; hashes={}
        for i in range(4):
            p=f"panel.{i}.json"; n=f"{seed}.{mode}.{i}.json"; r=read(n)
            assert r["identity"]["checkpoint_sha256"]==snap["checkpoint_sha256"] and r["identity"]["runtime"]["backend"]=="cpu"
            assert r["answers"]["sha256"]==h(p)
            truth={x["id"]:x["accepted"] for x in read(p)["items"]}
            assert len(truth)==len(r["answers"]["items"])==1152
            for x in r["answers"]["items"]:
                j=x["id"]; a,b=j.split(":",1)
                assert b not in route[a] and truth[j]==x["accepted"]; route[a][b]=x["correct"]
            hashes[n]=h(n)
        def metrics(vals):
            assert set(vals)==set(direct)
            return dict(strict=sum(all(vals[j] for j in xs) for xs in group.values()),items=sum(vals.values()),
                        recovered=sum(vals[j] and not direct[j] for j in vals),broken=sum(direct[j] and not vals[j] for j in vals))
        out["cells"][seed][mode]={"eval_sha256":hashes,"scores":{name:metrics(vals) for name,vals in route.items()}}
        print(seed,mode,out["cells"][seed][mode]["scores"],flush=True)
Path("result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
RIGHT_ROUTE_EOF
cat > replay.sh <<'RIGHT_ROUTE_EOF'
set -euo pipefail
trap 'code=$?; echo "$code" > EXIT; date -u +%FT%TZ > END' EXIT
: "${PY:?}" "${BASE:?}" "${AND:?}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" panels.py
date -u +%FT%TZ > START
for seed in 619 773; do
 for cell in frozen adapted; do
  if [ "$cell" = frozen ]; then
   root="$AND"; run="mol-pointer-composition-$seed-b70"
   if [ "$seed" = 619 ]; then step=1024; else step=512; fi
  else
   root="$BASE"; run="mol-pointer-or-adapt-$seed-b70"; step=256
  fi
  d="$root/seed-$seed"; stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$d/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do
   printf '%s %s %s %s %s %s %s\n' "$seed" "$cell" "$i" "$d" "$run" "$1" "$step"
  done
 done
done | xargs -n7 -P8 bash -c '
set -e
py=$0; seed=$1; cell=$2; i=$3; d=$4; run=$5; cp=$6; step=$7
export KLAB_WORK_DIR="$PWD/lab-$seed-$cell"
"$py" -m klab eval "$run" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/panel.$i.json" > "$seed.$cell.$i.part" 2> "$seed.$cell.$i.log"
mv "$seed.$cell.$i.part" "$seed.$cell.$i.json"
' "$PY"
"$PY" score.py
RIGHT_ROUTE_EOF
bash replay.sh
~~~
