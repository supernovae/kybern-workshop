# Replay the width control

Start from the [support-preserving pointer allocation recipe](../receipt-pointer-allocation/REPRODUCE.md).
Set P to its local support-preserving scratch directory. Keep that
recipe's sources, native arrays, results and the seed-619 and seed-773
ordinary checkpoints. Set PROFILE and PY as in that replay. The narrow
test used visible B70 ordinals 0 and 2, the same cards as the two wide
ordinary reference runs.

~~~sh
set -euo pipefail
: "${P:?Set the support-preserving recipe scratch directory}"
: "${PY:?Set the verified runtime Python}"
: "${PROFILE:?Set the verified B70 profile}"
export PY PROFILE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$P/width-control"
cd "$P/width-control"
klab() { "$PY" -m klab "$@"; }
for seed in 619 773; do
  cell="$PWD/seed-$seed"
  mkdir -p "$cell"
  export KLAB_WORK_DIR="$cell/lab"
  klab config derive "$P/seed-$seed/ordinary/run.yaml" \
    --set 'name="mol-pointer-width128"' --set model.hidden_dim=128 \
    --set model.ffn_dim=384 --set "logging.root_dir=\"$cell/runs\"" \
    --output "$cell/run.yaml"
  klab config validate "$cell/run.yaml" --kind run
  klab inspect "$cell/run.yaml" --json > "$cell/inspect.json"
done
cat > launch.sh <<'WIDTH_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
K=$PY
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
for seed in 619 773; do
 (
  set -e
  cli="mol-pointer-width128-$seed-b70"; d="$PWD/seed-$seed"
  export KLAB_WORK_DIR="$d/lab"
  if [ "$seed" = 619 ]; then export ZE_AFFINITY_MASK=0; else export ZE_AFFINITY_MASK=2; fi
  k train "$d/run.yaml" --require-prepared --run-id "$cli" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
  date -u +%FT%TZ > "$d/TRAINED"
  for step in 0 32 64 128 256 512; do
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
 for step in 32 64 128 256 512; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/seed-$seed/runs/mol-pointer-width128-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s\n' "$seed" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; seed=$1; step=$2; cp=$3; i=$4; d="$PWD/seed-$seed"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-width128-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/../held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
WIDTH_EOF
cat > collect.py <<'WIDTH_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=rd("../protocol.json")
old=rd("../result.json")
groups=rd("../groups.json")
assert len(groups)==128
res={"schema_version":1,"comparison":"fixed 5 layers, eight heads, 3:1 FFN ratio, width 128 versus 256; equal applied targets, not equal wall time","baseline_sha256":h("../result.json"),"seeds":{}}
for seed in (619,773):
    d=Path(f"seed-{seed}")
    s={}
    for step in p["checkpoints"]:
        assert rd(d/f"{step}.verify.json")["valid"]
        ok={}; hs={}; ident0=None
        for i in range(4):
            panel=f"../held.{i}.json"; path=d/f"{step}.{i}.eval.json"
            v=rd(path); ident=v["identity"]
            assert ident["step"]==step and ident["tokens_seen"]==step*96 and ident["config"]["seed"]==seed
            assert ident["run_id"]==f"mol-pointer-width128-{seed}-b70" and ident["runtime"]["backend"]=="cpu"
            assert ident0 is None or ident==ident0; ident0=ident
            assert v["answers"]["sha256"]==h(panel)
            truth={x["id"]:x for x in rd(panel)["items"]}
            assert len(truth)==len(v["answers"]["items"])==1024
            for x in v["answers"]["items"]:
                k=x["id"]; assert k not in ok and x["accepted"]==truth[k]["accepted"] and x["category"]==truth[k]["category"]
                ok[k]=x["normalized_answer"] in x["accepted"]
                assert ok[k]==x["correct"]
            hs[str(path)]=h(path)
        assert len(ok)==4096 and set(ok)=={i for g in groups for i in g["items"]}
        scopes={}
        for status in ("agree","opposite"):
            use=[g["items"] for g in groups if g["scope"]==status]
            scopes[status]={"strict":sum(all(ok[i] for i in row) for row in use),"right":sum(ok[i] for row in use for i in row),"groups":64}
        s[step]=dict(scopes=scopes,checkpoint_sha256=ident0["checkpoint_sha256"],eval_sha256=hs)
        print(seed,step,{k:x["strict"] for k,x in scopes.items()},flush=True)
    res["seeds"][seed]=dict(trajectory=s,first_conflict_gate=next((v for v,z in s.items() if z["scopes"]["opposite"]["strict"]>=58),None),
        wider_first_conflict_gate=old["cells"][str(seed)]["ordinary"]["first_conflict_gate"],qualified=all(v["strict"]>=58 for v in s[512]["scopes"].values()))
Path("result.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n")
WIDTH_EOF
cat > flip.py <<'WIDTH_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=rd("../protocol.json")
groups=rd("../groups.json")
assert h("../groups.json")==p["files"]["groups.json"]
for i in range(4):
    src=f"../held.{i}.json"
    assert h(src)==p["files"][f"held.{i}.json"]
    panel=rd(src)
    panel["name"]=f"pointer-width-flipped-{i}"
    for x in panel["items"]:
        a,b,q,z,r=x["prompt"].splitlines()
        cue=z.split()[-1]
        vals=[a.split()[2],b.split()[2]]
        assert x["accepted"]==[vals[int(cue=="R")]]
        x["prompt"]="\n".join((a,b,q,z[:-1]+("L" if cue=="R" else "R"),r))
        x["accepted"]=[vals[int(cue=="L")]]
    Path(f"flip.{i}.json").write_text(json.dumps(panel,sort_keys=True)+"\n")
WIDTH_EOF
cat > flip-collect.py <<'WIDTH_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
g=rd("../groups.json")
primary=rd("result.json")
wide=rd("../result.json")
out={"schema_version":1,"posthoc":True,"cells":{}}
for seed in (619,773):
  for kind in ("narrow","wide"):
    pre=Path(f"seed-{seed}")
    rk=f"{seed}/{kind}"; d=pre/("flip-narrow" if kind=="narrow" else "flip-wide")
    counter={}
    manifest={}
    for i in range(4):
      p=f"flip.{i}.json"; f=d/f"{i}.eval.json"
      r=rd(f); val=r["identity"]
      got=rd(pre/f"512.{i}.eval.json" if kind=="narrow" else Path(f"../seed-{seed}/ordinary/512.{i}.eval.json"))
      assert val["checkpoint_sha256"]==got["identity"]["checkpoint_sha256"]
      assert val["step"]==512 and val["tokens_seen"]==49152
      assert val["config"]["seed"]==seed and r["answers"]["sha256"]==h(p)
      actual={x["id"]:x for x in got["answers"]["items"]}
      truth={x["id"]:x for x in rd(p)["items"]}
      assert len(actual)==len(truth)==len(r["answers"]["items"])==1024
      for v in r["answers"]["items"]:
        j=v["id"]; assert j not in counter and truth[j]["accepted"]==v["accepted"] and truth[j]["category"]==v["category"]
        counter[j]=v["correct"] and actual[j]["correct"]
      manifest[str(f)]=h(f)
    out["cells"][rk]={"joint_strict":{k:sum(all(counter[j] for j in z["items"]) for z in g if z["scope"]==k) for k in ("agree","opposite")},"eval_sha256":manifest}
    print(rk,out["cells"][rk]["joint_strict"])
Path("flip-result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
WIDTH_EOF
bash launch.sh

# Byte-level data verification across widths.
for seed in 619 773; do
  wide="$P/seed-$seed/ordinary/runs/mol-pointer-dose-ordinary-$seed-b70"
  narrow="$PWD/seed-$seed/runs/mol-pointer-width128-$seed-b70"
  for name in train.npy train_supervision.npy validation.npy validation_supervision.npy; do
    cmp "$wide/data/$name" "$narrow/data/$name"
  done
done

# Frozen checkpoint diagnostic: switch only the pointer.
"$PY" flip.py
for seed in 619 773; do
  for type in narrow wide; do
    d="$PWD/seed-$seed/flip-$type"
    mkdir "$d"
    if [ "$type" = narrow ]; then
      cli="mol-pointer-width128-$seed-b70"; runs="$PWD/seed-$seed/runs"
    else
      cli="mol-pointer-dose-ordinary-$seed-b70"; runs="$P/seed-$seed/ordinary/runs"
    fi
    set -- "$runs/$cli/checkpoints/step_00000512_gen_"*
    test "$#" = 1 && test -d "$1"
    for i in 0 1 2 3; do
      KLAB_WORK_DIR="$d/lab" klab eval "$cli" --runs-dir "$runs" --checkpoint "$1" \
        --backend cpu --answers "$PWD/flip.$i.json" > "$d/$i.eval.json"
    done
  done
done
"$PY" flip-collect.py
~~~
