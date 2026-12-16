# Native replay of the logical holdout

[Result](README.md) · [Ordinary controls](../sparse-canary-qualification/REPRODUCE-DENSITY.md) · [Protocol](protocol.txt)

Set `DENSE_619` to the rebuilt 8% input scratch and `CONTROL` to
the completed two-seed cooldown root from the linked recipe.
Keep those run artifacts and its four Model Lab variables as documented:
`CPU_PY`, `XPU_PY`, `PROFILE`, and the pinned Model Lab source.
Use a new empty scratch directory and an idle B70.

~~~sh
set -euo pipefail
: "${DENSE_619:?Set the 8% ordinary input scratch}"
: "${CONTROL:?Set the two-seed cooldown root}"
export CPU_PY XPU_PY PROFILE
cat > generate.py <<'GENERATOR'
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json, random, sys
from pathlib import Path
import numpy as np

src = Path(sys.argv[1])
mode = sys.argv[2]
def digest(p): return sha256(p.read_bytes()).hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,sort_keys=True)+"\n")
def route(p):
    a0,a1,q,tag,m=p.splitlines()[:5]
    a0i,a1i=a0.split(),a1.split()
    m=m.split()
    assert a0i[0]==a1i[0]=="Record:" and m[0]=="Map:" and m[2]=="fail" and m[4]=="pass"
    idx="LR".index(tag[-1]); assert q.split()[1]==[a0i[1],a1i[1]][idx]
    vals=("fail","pass")
    return (a0i[1],m[1]),(idx, *(vals.index(x) for x in (a0i[2],a1i[2],m[3],m[5])))
def answer(t):
    p,a0,a1,b0,b1=t
    return ("fail","pass")[(b0,b1)[(a0,a1)[p]]]
def key(s):
    p,y=[m["content"] for m in json.loads(s)["messages"]]
    n,t=route(p)
    assert answer(t)==y
    return n,t,y
center=(0,1,0,1); seen_center=tuple(1-v for v in center)
def held(t): return sum(x!=y for x,y in zip(t[1:],center,strict=True))<=1
def selective_split(T):
    rows=Path(T).read_text().splitlines()
    idx=[]; allowed=defaultdict(list)
    for i,line in enumerate(rows):
        p=json.loads(line)["messages"][0]["content"]
        if "\nMap:" not in p: continue
        n,t,y=key(line); k=(n,t[0],y)
        idx.append((i,k,t))
        if not held(t) and line not in allowed[k]: allowed[k].append(line)
    rng=random.Random(82033)
    actual=[]
    for i,k,t in idx:
        if held(t):
            assert allowed[k]
            old=rows[i]
            rows[i]=rng.choice(allowed[k])
            actual.append(i)
            n,new,y=key(rows[i])
            assert (n,new[0],y)==k and not held(new) and old!=rows[i]
    return rows,idx,actual
sham=src/"sham/train.jsonl"
rows,ix,changed=selective_split(sham)
assert len(rows)==64000 and len(ix)==5120 and len(changed)==1600
T={key(rows[i])[1] for i,_,_ in ix}
assert T=={t for t in product((0,1),repeat=5) if not held(t)} and len(T)==22
assert len(set(t[1:3] for t in T))==len(set(t[3:] for t in T))==4
if mode=="source":
    d=Path("sham");d.mkdir(exist_ok=True);(d/"train.jsonl").write_text("\n".join(rows)+"\n")
    old=json.loads((src/"development.json").read_bytes())
    byid={x["id"]:x for x in old["items"]}; new=[]
    for g in old["groups"]:
        if g["category"]=="independent": scope="independent"
        else:
            a,t=route(byid[g["members"][0]]["prompt"].removesuffix("\nResult:"))
            if t[1:]==center: scope="held-logic"
            elif t[1:]==seen_center: scope="seen-logic"
            else: continue
            assert all(held(route(byid[k]["prompt"].removesuffix("\nResult:"))[1])==(scope=="held-logic") for k in g["members"])
        new.append(dict(g,category=scope))
    assert Counter(g["category"] for g in new)=={"held-logic":30,"seen-logic":30,"independent":30}
    keys={k:g["category"] for g in new for k in g["members"]}; assert len(keys)==480
    save("development.json",dict(old,name="mol-logic-holdout-dev",groups=new,items=[dict(x,category=keys[x["id"]]) for x in old["items"] if x["id"] in keys]))
    original_names={key(rows[i])[0] for i,_,_ in ix}
    for g in new:
        if g["category"]=="independent": continue
        for k in g["members"]:
            a,t=route(byid[k]["prompt"].removesuffix("\nResult:"))
            assert a not in original_names and byid[k]["accepted"]==[answer(t)]
else:
    assert mode=="audit"
    def path(d):
        (m,)=d.glob("*/manifest.json")
        return m.parent
    a=path(src/"sham/prepared"); b=path(Path("sham/prepared"))
    fs=["train.npy","train_supervision.npy","validation.npy","validation_supervision.npy"]
    data=[]
    for d in (a,b):
        x,m=(np.load(d/f) for f in fs[:2]); assert len(x)==len(m)==64000*64+1
        data.append((x,m))
    (x,m),(y,n)=data
    assert x[-1]==y[-1] and m[-1]==n[-1]==0
    assert np.array_equal(m,n)
    idx=np.flatnonzero(np.any((x[:-1]!=y[:-1]).reshape(-1,64),axis=1))
    assert list(idx)==sorted(changed)
    assert np.array_equal(x[m.astype(bool)],y[n.astype(bool)])
    assert all(digest(a/f)==digest(b/f) for f in fs[2:])
    save("packed.json",{"training_logical_rows":len(T),"retained_rows":len(rows)-len(changed),"replaced_R_rows":len(changed),"R_rows":len(ix),"exact_labels_masks_validation":True,"development_sha256":digest(Path("development.json")),"baseline":{f:digest(a/f) for f in fs},"holdout":{f:digest(b/f) for f in fs}})
GENERATOR
cat > driver.sh <<'DRIVER'
set -euo pipefail
D=$(pwd)
trap 'r=$?; printf "%s\n" "$r" > EXIT; date -u +%FT%TZ > END' EXIT
B=$(realpath "$1")
C=$(realpath "$2")
P=${CPU_PY:?Set CPU_PY}
export CPU_PY PYTHONPATH="$B/pinned/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$P" generate.py "$B" source
cp "$B/model-lab.sha" .
ln -s "$B/pinned" pinned
export KLAB_WORK_DIR="$D/sham/lab"
"$P" -m klab config derive "$C/619/sham/run.yaml" \
 --set "dataset.cache_dir=\"$D/sham/prepared\"" --set "dataset.train_path=\"$D/sham/train.jsonl\"" \
 --set "logging.root_dir=\"$D/sham/runs\"" --output sham/run.yaml
"$P" -m klab config validate sham/run.yaml --kind run
"$P" -m klab data prepare sham/run.yaml
"$P" generate.py "$B" audit
mkdir -p full
cp development.json full/
for seed in 619 631; do
 (
   mkdir -p "$D/holdout-$seed/sham"
   cd "$D/holdout-$seed"
   ln -s "$B/pinned" pinned
   cp "$D/development.json" .
   cp "$D/packed.json" PACKED
   export KLAB_WORK_DIR="$PWD/sham/lab"
   "$P" -m klab config derive "$D/sham/run.yaml" --set "seed=$seed" \
      --set "logging.root_dir=\"$PWD/sham/runs\"" --output sham/run.yaml
   "$P" -m klab config validate sham/run.yaml --kind run
   oldid="mol-canary-density-wsd-$seed-b70"; newid="mol-unseen-compose-$seed-b70"
   sed -e "s/$oldid/$newid/g" \
     -e 's/^for step in .*; do$/for step in 0 128 256 512 768 1024 1536 1952 1984 2000; do/' \
     -e '/collect.py | tee result.json/d' "$C/$seed/launch.sh" > launch.sh
   bash launch.sh
   p=("$C/$seed/sham/runs/$oldid/checkpoints"/step_00000000_gen_*/weights-00001.safetensors)
   n=("$PWD/sham/runs/$newid/checkpoints"/step_00000000_gen_*/weights-00001.safetensors)
   test "${#p[@]}" -eq 1 && test "${#n[@]}" -eq 1
   cmp "${p[0]}" "${n[0]}"
   sha256sum "${n[0]}" | cut -d' ' -f1 > init.sha256
 ) > "$D/holdout-$seed.log" 2>&1
done
DRIVER
cat > full-scorer.sh <<'FULL_SCORE'
set -euo pipefail
ROOT=$(pwd)
C=$(realpath "$1")
P=${CPU_PY:?Set CPU_PY}
export ROOT C P
export PYTHONPATH="$ROOT/pinned/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p full
for seed in 619 631; do for step in 0 128 256 512 768 1024 1536 1952 1984 2000; do printf '%s %s\n' "$seed" "$step"; done; done |
 xargs -n2 -P6 bash -c '
set -euo pipefail
s=$1; k=$2; printf -v n "%08d" "$k"
B="$C/$s"; id="mol-canary-density-wsd-$s-b70"; export KLAB_WORK_DIR="$B/sham/lab"
cp=( "$B/sham/runs/$id/checkpoints/step_${n}_gen_"* )
test "${#cp[@]}" -eq 1 && test -d "${cp[0]}"
file="$ROOT/full/$s.$k"
"$P" -m klab checkpoint verify "${cp[0]}" --json > "$file.verify.json"
"$P" -m klab eval "$id" --runs-dir "$B/sham/runs" --checkpoint "${cp[0]}" --backend cpu \
 --answers "$ROOT/development.json" > "$file.json" 2> "$file.log"
' cpu
date -u +%FT%TZ > FULL_DONE
FULL_SCORE
cat > rank-scorer.sh <<'RANK_SCORE'
set -euo pipefail
ROOT=$(pwd)
C=$(realpath "$1")
P=${CPU_PY:?Set CPU_PY}
export ROOT C P
export PYTHONPATH="$ROOT/pinned/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p rank
"$P" - <<'PY'
from pathlib import Path
from tokenizers import Tokenizer
import json,os
db=json.loads(Path("development.json").read_text())
ctrl=Path(os.environ["C"])
t=Tokenizer.from_file(str(ctrl/"619/sham/runs/mol-canary-density-wsd-619-b70/tokenizer.json"))
def enc(s): return t.encode(s,add_special_tokens=False).ids
items=[]
for a in db["items"]:
    if a["category"]=="independent": continue
    p=a["prompt"]; y=a["accepted"][0]; opts=["fail","pass"] if len(items)%2==0 else ["pass","fail"]
    cs=[enc(p+" "+z) for z in opts]; prefix=enc(p)
    assert all(len(w)==len(prefix)+2 and w[:-2]==prefix for w in cs) and cs[0][-1]!=cs[1][-1]
    items.append(dict(id=a["id"],category=a["category"],prefix=p,candidates=opts,answer=y))
assert len(items)==360
Path("rank/panel.json").write_text(json.dumps(dict(schema_version=1,name="mol-logic-verdict-logp",items=items),sort_keys=True)+"\n")
PY
cat > rank-cell.sh <<'SH'
set -euo pipefail
arm=$1; s=$2; k=$3; printf -v n "%08d" "$k"
if [ "$arm" = full ]; then B="$C/$s"; id="mol-canary-density-wsd-$s-b70"
else B="$ROOT/holdout-$s"; id="mol-unseen-compose-$s-b70"; test -s "$B/init.sha256"; fi
export KLAB_WORK_DIR="$B/sham/lab"
cp=( "$B/sham/runs/$id/checkpoints/step_${n}_gen_"* )
test "${#cp[@]}" -eq 1 && test -d "${cp[0]}"
file="$ROOT/rank/$arm.$s.$k"
"$P" -m klab eval "$id" --runs-dir "$B/sham/runs" --checkpoint "${cp[0]}" --backend cpu \
 --ranking "$ROOT/rank/panel.json" > "$file.json" 2> "$file.log"
SH
for arm in full holdout; do
 if [ "$arm" = holdout ]; then
   for i in $(seq 1 100); do test ! -f EXIT || break; sleep 2; done
   test "$(cat EXIT)" = 0
 fi
 for s in 619 631; do for k in 0 128 256 512 768 1024 1536 1952 1984 2000; do printf '%s %s %s\n' "$arm" "$s" "$k"; done; done | xargs -n3 -P8 bash rank-cell.sh
done
date -u +%FT%TZ > RANK_DONE
RANK_SCORE
cat > collect.py <<'COLLECT'
from pathlib import Path
import json, math, sys
from hashlib import sha256
from collections import defaultdict
C=Path(sys.argv[1])
S=(0,128,256,512,768,1024,1536,1952,1984,2000)
def read(p): return json.loads(p.read_bytes())
def h(p): return sha256(p.read_bytes()).hexdigest()
D=Path(".")
assert (D/"EXIT").read_text().strip()=="0" and (D/"FULL_DONE").is_file() and (D/"RANK_DONE").is_file()
p=D/"development.json"; rp=D/"rank/panel.json"
panel=read(p); gold={x["id"]:x for x in panel["items"]}
packed=read(D/"packed.json")
assert h(p)==packed["development_sha256"]
groups=defaultdict(list)
for g in panel["groups"]:
    groups[g["category"]].append(g["members"])
assert set(groups)=={"seen-logic","held-logic","independent"} and all(len(g)==30 for g in groups.values())
out={}
for seed in (619,631):
  full=C/str(seed); hold=D/f"holdout-{seed}"
  rid0=f"mol-canary-density-wsd-{seed}-b70"
  p0,= (full/"sham/runs"/rid0/"checkpoints").glob("step_00000000_gen_*/weights-00001.safetensors")
  assert (hold/"init.sha256").read_text().strip()==h(p0)
  for arm, run, rid in (("full",full,rid0),("holdout",hold,f"mol-unseen-compose-{seed}-b70")):
    runtime=run/"sham/runs"/rid
    m=read(runtime/"manifest.json")
    mm=read(full/"sham/runs"/rid0/"manifest.json")
    have={q["relative_path"][5:]:q["sha256"] for q in m["artifacts"]
          if q["relative_path"].startswith("data/") and q["relative_path"].endswith(".npy")}
    assert have==packed[("baseline" if arm=="full" else "holdout")]
    def matched(k):
      import copy
      v=copy.deepcopy(k)
      for x in ("train_path","cache_dir"): v["dataset"].pop(x)
      v["logging"].pop("root_dir")
      return v
    assert matched(m["effective_config"])==matched(mm["effective_config"])
    rows={}
    for k in S:
      e=(D/f"full/{seed}.{k}.json") if arm=="full" else (hold/f"evaluated/{k}.json")
      v=read(e); g=v["answers"]
      vr=e.with_suffix(".verify.json")
      assert read(vr)["valid"] and g["sha256"]==h(p)
      assert v["identity"]["step"]==k and v["identity"]["tokens_seen"]==k*96
      correct={}
      for x in g["items"]:
         u=x["id"]; assert u not in correct and x["accepted"]==gold[u]["accepted"]
         correct[u]=x["normalized_answer"] in x["accepted"]
         assert correct[u]==x["correct"]
      assert correct.keys()==gold.keys()
      line={sc:{"groups":sum(all(correct[x] for x in members) for members in gs),
                "exact_items":sum(correct[x] for members in gs for x in members)} for sc,gs in groups.items()}
      for sc in groups:
        assert line[sc]["groups"]==g["groups"]["categories"][sc]["correct"]
      rank=D/f"rank/{arm}.{seed}.{k}.json"
      z=read(rank); rr=z["ranking"]; assert rr["sha256"]==h(rp)
      assert z["identity"]["checkpoint_sha256"]==v["identity"]["checkpoint_sha256"]
      by=defaultdict(list)
      for it in rr["items"]:
         y=it["answer"]; t=gold[it["id"]]; tok={k:2*v for k,v in it["scores"].items()}; assert y==t["accepted"][0] and it["category"]==t["category"]
         assert set(tok)=={"fail","pass"} and max(tok.values())<=1e-6
         log_mass=max(tok.values())+math.log(sum(math.exp(v-max(tok.values())) for v in tok.values()))
         assert log_mass<=1e-6
         by[it["category"]].append((-tok[y],log_mass-tok[y],math.exp(tok[y])))
      for sc,w in by.items():
         assert len(w)==180 and sc in ("held-logic","seen-logic")
         line[sc].update(dict(zip(("verdict_continuation_nll","conditional_binary_nll","mean_correct_probability"),(sum(v)/len(w) for v in zip(*w,strict=True)),strict=True)))
      vf=sorted((runtime/"evaluations").glob(f"validation_step_{k:08d}_gen_*.json"))
      if vf:
         assert len(vf)==1
         vt=read(vf[0]); assert vt["step"]==k and vt["checkpoint_sha256"]==v["identity"]["checkpoint_sha256"] and vt["valid_targets"]==384
         assert vt["identities"]["data/validation.npy"]==packed["baseline"]["validation.npy"]
         line["common_validation"]={"loss":vt["loss"],"perplexity":vt["perplexity"],"targets":vt["valid_targets"],"sha256":h(vf[0])}
      line.update({"cpu_eval_sha256":h(e),"rank_eval_sha256":h(rank),"checkpoint_sha256":v["identity"]["checkpoint_sha256"]})
      rows[str(k)]=line
    out[f"{seed}-{arm}"]={"step_zero_weights_sha256":h(p0),"steps":rows}
out["panel_sha256"]=h(p);out["ranking_panel_sha256"]=h(rp)
print(json.dumps(out,sort_keys=True))
COLLECT
bash driver.sh "$DENSE_619" "$CONTROL"
test "$(sha256sum packed.json | cut -d' ' -f1)" = b454e2837fa29d7f47a0d9619b1b56a7c8e2428d01083d76e1566978b4cb620e
bash full-scorer.sh "$CONTROL"
bash rank-scorer.sh "$CONTROL"
"$CPU_PY" collect.py "$CONTROL" > result.json
~~~

The rank verifier first asserts both alternatives always have the same
two-token continuation length and exact prefix. Model Lab's ranking score
is mean token log probability, so multiplying by two gives the sum
for each verdict. This is not a renormalized multiple-choice score.
Only then compute the optional two-choice-normalized loss for diagnosis.
Use the exact fixed checkpoint grid; do not select a better intermediate
save for the endpoint conclusion. Never use confirmation to pick a recipe.
