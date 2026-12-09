# Replay the parameter-matched shape contrast

Run the [width replay](../receipt-pointer-width/REPRODUCE.md) first.
Set P to the support-preserving allocation scratch directory, containing
the width-control runs, their results and generated flip panels. Use
the same PROFILE and PY. The candidate was run on the same physical
B70 per seed, visible ordinals 0 and 2 in the recorded runs. Use only
free cards.

~~~sh
set -euo pipefail
: "${P:?Set support-preserving scratch directory}"
: "${PROFILE:?Set the B70 runtime profile}"
: "${PY:?Set runtime Python}"
export PROFILE PY OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$P/shape-control"
cd "$P/shape-control"
klab() { "$PY" -m klab "$@"; }
for seed in 619 773; do
  cell="$PWD/seed-$seed"
  mkdir -p "$cell"
  export KLAB_WORK_DIR="$cell/lab"
  klab config derive "$P/width-control/seed-$seed/run.yaml" \
    --set 'name="mol-pointer-shape192x2"' --set model.num_layers=2 \
    --set model.hidden_dim=192 --set model.ffn_dim=608 \
    --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml"
  klab config validate "$cell/run.yaml" --kind run
  klab inspect "$cell/run.yaml" --json > "$cell/inspect.json"
done
cat > launch.sh <<'SHAPE_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
K=$PY
k() { "$K" -m klab "$@"; }
date -u +%FT%TZ > START
pids=()
for seed in 619 773; do
 (
  set -e
  cli="mol-pointer-shape192x2-$seed-b70"; d="$PWD/seed-$seed"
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
  set -- "$PWD/seed-$seed/runs/mol-pointer-shape192x2-$seed-b70/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s\n' "$seed" "$step" "$1" "$i"; done
 done
done | xargs -n4 -P8 bash -c '
set -e
k=$0; seed=$1; step=$2; cp=$3; i=$4; d="$PWD/seed-$seed"
export KLAB_WORK_DIR="$d/lab"
"$k" -m klab eval "mol-pointer-shape192x2-$seed-b70" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/../held.$i.json" > "$d/$step.$i.eval.part" 2> "$d/$step.$i.eval.log"
mv "$d/$step.$i.eval.part" "$d/$step.$i.eval.json"
' "$K"
"$K" collect.py > readout.log
SHAPE_EOF
cat > collect.py <<'SHAPE_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=rd("../protocol.json")
old=rd("../width-control/result.json")
groups=rd("../groups.json")
assert len(groups)==128
res={"schema_version":1,"comparison":"five layers at width 128 versus two layers at width 192; nearly matched parameters and equal applied targets, not equal wall time","baseline_sha256":h("../width-control/result.json"),"seeds":{}}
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
            assert ident["run_id"]==f"mol-pointer-shape192x2-{seed}-b70" and ident["runtime"]["backend"]=="cpu"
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
        reference_first_conflict_gate=old["seeds"][str(seed)]["first_conflict_gate"],qualified=all(v["strict"]>=58 for v in s[512]["scopes"].values()))
Path("result.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n")
SHAPE_EOF
cat > verify.py <<'SHAPE_EOF'
from pathlib import Path
from hashlib import sha256
import json
def h(p): return sha256(p.read_bytes()).hexdigest()
def rd(p): return json.loads(p.read_text())
result={"cells":{}}
for seed in (619,773):
 a,=list(Path(f"../width-control/seed-{seed}/runs").glob("mol-pointer-width128-*"))
 b,=list(Path(f"seed-{seed}/runs").glob("mol-pointer-shape192x2-*"))
 arrays={}
 for f in ("train.npy","train_supervision.npy","validation.npy","validation_supervision.npy"):
  arrays[f]=h(a/"data"/f); assert arrays[f]==h(b/"data"/f)
 sizes=[rd(Path(f"{p}seed-{seed}/inspect.json"))["parameter_inventory"]["total"] for p in ("../width-control/","")]
 assert abs(sizes[0]-sizes[1])/sizes[0] < .01
 timings={}
 steps={"reference":{619:128,773:256}[seed],"candidate":128}
 for k,r in (("reference",a),("candidate",b)):
  m,=list((r/"checkpoints").glob(f"step_{steps[k]:08d}_gen_*/manifest.json"))
  t=rd(m)["exposure"]["timing"]
  timings[k]={"step":steps[k],"optimizer_seconds":t["optimizer_update_seconds"],"loop_elapsed_seconds":t["training_loop_elapsed_seconds"]}
 result["cells"][seed]={"parameter_counts":dict(zip(("reference","candidate"),sizes)),"array_fingerprints":arrays,"timing":timings}
Path("verification.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,sort_keys=True))
SHAPE_EOF
cat > flip-collect.py <<'SHAPE_EOF'
from pathlib import Path
from hashlib import sha256
import json
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
g=rd("../groups.json")
base=rd("../width-control/flip-result.json")
out={"schema_version":1,"posthoc":True,"reference_flip_result_sha256":h("../width-control/flip-result.json"),"cells":{}}
for seed in (619,773):
    ref=base["cells"][f"{seed}/narrow"]["joint_strict"]
    assert ref=={"agree":64,"opposite":64}
    d=Path(f"seed-{seed}")
    joint={}; hashes={}
    for i in range(4):
        p=f"flip.{i}.json"; f=d/f"flip-{i}.eval.json"
        r=rd(f); old=rd(d/f"512.{i}.eval.json")
        assert r["identity"]["checkpoint_sha256"]==old["identity"]["checkpoint_sha256"]
        assert r["identity"]["step"]==512 and r["identity"]["config"]["seed"]==seed
        assert r["answers"]["sha256"]==h(p)
        truth={x["id"]:x for x in rd(p)["items"]}
        before={x["id"]:x for x in old["answers"]["items"]}
        assert len(truth)==len(before)==len(r["answers"]["items"])==1024
        for x in r["answers"]["items"]:
            j=x["id"]; assert j not in joint and truth[j]["accepted"]==x["accepted"] and truth[j]["category"]==x["category"]
            joint[j]=x["correct"] and before[j]["correct"]
        hashes[str(f)]=h(f)
    assert len(joint)==4096
    scopes={s:sum(all(joint[j] for j in row["items"]) for row in g if row["scope"]==s) for s in ("agree","opposite")}
    print(seed,scopes)
    out["cells"][seed]={"reference_joint_strict":ref,"candidate_joint_strict":scopes,"eval_sha256":hashes}
Path("flip-result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
SHAPE_EOF
bash launch.sh
"$PY" verify.py

# Reuse the frozen width-control panel, changing only the displayed pointer.
for i in 0 1 2 3; do cp "$P/width-control/flip.$i.json" "flip.$i.json"; done
for seed in 619 773; do
  run="mol-pointer-shape192x2-$seed-b70"
  cell="$PWD/seed-$seed"
  set -- "$cell/runs/$run/checkpoints/step_00000512_gen_"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do
    KLAB_WORK_DIR="$cell/lab" klab eval "$run" --runs-dir "$cell/runs" \
      --checkpoint "$1" --backend cpu --answers "$PWD/flip.$i.json" > "$cell/flip-$i.eval.json"
  done
done
"$PY" flip-collect.py
~~~
