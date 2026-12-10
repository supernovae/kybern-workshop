# Reproduce the matched training-only cue comparison

[Result](CUE.md) · [Frozen protocol](cue-protocol.txt) · [Ordinary density and cooldown replay](REPRODUCE-DENSITY.md)

Use a clean scratch directory on a host running the pinned Model Lab and
an idle B70. Set `BASELINE` to the original sparse-canary scratch from
[the ordinary recipe](REPRODUCE.md), retaining all three **prepared** streams
(not three trained models). Set `DENSE_619` to the exact 8% ordinary work
directory and `CONTROL` to the completed two-seed cooldown root from
[the density replay](REPRODUCE-DENSITY.md). Also keep the historical neutral-A
development panels from that recipe. Set `CPU_PY`, `XPU_PY` and
`PROFILE` as defined there. Run this from the new scratch directory.

~~~sh
set -euo pipefail
: "${BASELINE:?Set the original qualified-source scratch}"
: "${DENSE_619:?Set the 8% pack scratch}"
: "${CONTROL:?Set the two-seed cooldown root}"
export CPU_PY XPU_PY PROFILE
cat > prepare-cues.py <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
from tokenizers import Tokenizer
base,dense=map(Path,sys.argv[1:3])
orig=(base/"sham/train.jsonl").read_text().splitlines()
full=(dense/"sham/train.jsonl").read_text().splitlines()
kinds=json.loads((base/"rows.json").read_text())
assert len(orig)==len(full)==len(kinds)==64000
A={i for i,f in enumerate(kinds) if f=="A" and orig[i]==full[i]}
assert len(A)==58240
for arm in ("dropout","permanent"):
    here=Path(arm); here.mkdir(exist_ok=True)
    old=(base/arm/"train.jsonl").read_text().splitlines()
    assert len(old)==64000
    pick=[old[i] if i in A else line for i,line in enumerate(full)]
    payload="\n".join(pick)+"\n"
    if len(sys.argv)==3:
        (here/"train.jsonl").write_text(payload)
    else:
        assert (here/"train.jsonl").read_text()==payload
if len(sys.argv)>3:
    t=Tokenizer.from_file(sys.argv[3])
    def enc(s): return t.encode(s,add_special_tokens=False).ids
    def pack(path):
        (f,)=path.glob("*/manifest.json")
        return f.parent
    dirs={"sham":pack(dense/"sham/prepared"),**{x:pack(Path(x)/"prepared") for x in ("permanent","dropout")}}
    def h(path): return sha256(path.read_bytes()).hexdigest()
    paths=("train.npy","train_supervision.npy","validation.npy","validation_supervision.npy")
    mask=np.load(dirs["sham"]/"train_supervision.npy")
    sham=np.load(dirs["sham"]/"train.npy")
    assert len(sham)==64000*64+1
    counts=Counter()
    slot={}
    for j in A:
        prompt,y=[m["content"] for m in json.loads(full[j])["messages"]]
        ix=len(enc(prompt[:-2]))
        mark=prompt[-1]
        assert enc(" "+mark)==[int(sham[j*64+ix])] and mask[j*64+ix]==0
        counts[mark]+=1
        slot[j*64+ix]=(mark,"AB"[y=="pass"])
    for arm in ("dropout","permanent"):
        p=dirs[arm]
        assert np.array_equal(mask,np.load(p/"train_supervision.npy"))
        tok=np.load(p/"train.npy")
        assert np.array_equal(sham[mask.astype(bool)],tok[mask.astype(bool)])
        for x in paths[2:]: assert h(p/x)==h(dirs["sham"]/x)
        for i,(mark,correct) in slot.items():
            expected="C" if arm=="dropout" and mark=="C" else correct
            assert enc(" "+expected)==[int(tok[i])]
        assert set(np.flatnonzero(tok!=sham)).issubset(slot)
    assert counts["C"]==11674
    print(json.dumps({"A":len(A),"unchanged_R_and_I":64000-len(A),"sham_cues":dict(counts),
        "all_changes_only_at_declared_unsupervised_A_slot":True,
        "sha256":{arm:{f:h(p/f) for f in paths} for arm,p in dirs.items()}},sort_keys=True))
PY
cat > stage.sh <<'SH'
set -euo pipefail
D=$(pwd)
trap 'r=$?; printf "%s\n" "$r" > EXIT; date -u +%FT%TZ > END' EXIT
base=$1; dense=$2; wsd=$3
P=${CPU_PY:?Set CPU_PY}
export PYTHONPATH="$dense/pinned/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
test "$(cat "$wsd/EXIT")" = 0
"$P" prepare-cues.py "$base" "$dense"
for arm in permanent dropout; do (
   export KLAB_WORK_DIR="$D/$arm/lab"
   "$P" -m klab config derive "$wsd/631/sham/run.yaml" \
     --set "dataset.cache_dir=\"$D/$arm/prepared\"" --set "dataset.train_path=\"$D/$arm/train.jsonl\"" \
     --set "logging.root_dir=\"$D/$arm/runs\"" --output "$D/$arm/run.yaml"
   "$P" -m klab config validate "$D/$arm/run.yaml" --kind run
   "$P" -m klab data prepare "$D/$arm/run.yaml"
 ) > "$D/$arm.log" 2>&1
done
"$P" prepare-cues.py "$base" "$dense" "$wsd/631/sham/runs/mol-canary-density-wsd-631-b70/tokenizer.json" | tee packed.json
SH

bash stage.sh "$(realpath "$BASELINE")" "$(realpath "$DENSE_619")" "$(realpath "$CONTROL")"
test "$(sha256sum packed.json | cut -d' ' -f1)" = ccfad98411d74195265830b7827921fb0e8b7d1484abbb1f149e91835c4b5138

cat > run-treatments.sh <<'SH'
set -euo pipefail
ROOT=$(pwd)
trap 'r=$?; printf "%s\n" "$r" > TREATMENT_EXIT; date -u +%FT%TZ > TREATMENT_END' EXIT
control=$1
P=${CPU_PY:?Set CPU_PY}
test "$(cat EXIT)" = 0 && test -s packed.json && test -s protocol.txt
test "$(cat "$control/EXIT")" = 0
for seed in 619 631; do
 for arm in dropout permanent; do
  (
    dir="$ROOT/cell-$seed-$arm"
    mkdir -p "$dir/sham"
    cd "$dir"
    b="$control/$seed"
    cp "$b"/{source.json,development.json,model-lab.sha} .
    cp "$ROOT/packed.json" PACKED
    ln -s "$b/pinned" pinned
    export PYTHONPATH="$PWD/pinned/src" KLAB_WORK_DIR="$PWD/sham/lab"
    "$P" -m klab config derive "$b/sham/run.yaml" \
      --set "dataset.cache_dir=\"$ROOT/$arm/prepared\"" --set "dataset.train_path=\"$ROOT/$arm/train.jsonl\"" \
      --set "logging.root_dir=\"$PWD/sham/runs\"" --output "$PWD/sham/run.yaml"
    "$P" -m klab config validate sham/run.yaml --kind run
    old_id="mol-canary-density-wsd-$seed-b70"
    id="mol-canary-cue-$arm-$seed-b70"
    sed "s/$old_id/$id/g" "$b/launch.sh" > launch.sh
    sed "s/$old_id/$id/g" "$b/collect.py" > collect.py
    bash launch.sh
    P0=("$b/sham/runs/$old_id/checkpoints"/step_00000000_gen_*/weights-00001.safetensors)
    P1=("$PWD/sham/runs/$id/checkpoints"/step_00000000_gen_*/weights-00001.safetensors)
    test "${#P0[@]}" -eq 1 && test "${#P1[@]}" -eq 1
    cmp "${P0[0]}" "${P1[0]}"
    sha256sum "${P1[0]}" | cut -d' ' -f1 > init-verified.sha256
  ) > "$ROOT/cell-$seed-$arm.log" 2>&1
 done
done
SH
# Use the committed frozen comparison rules from cue-protocol.txt.
cp /path/to/kybern-workshop/experiments/sparse-canary-qualification/cue-protocol.txt .
bash run-treatments.sh "$(realpath "$CONTROL")"
~~~

The launcher uses the existing shared checkpoint grid, the same B70
runtime profile and native CPU scoring. Match step-zero weight bytes
to the immediately corresponding sham control in each cell. All native
artifacts and checkpoints stay on the experiment host.

## Endpoint evidence binding

Run this after all four treatment cells have finished. It replays unchanged
neutral panels and constructs two same-length, one-token edits. The
answer is always the actual selected receipt, even when the intervention
cue supplies the opposite verdict. Offered-cue following under a wrong
cue is counted separately from arbitrary off-list completion.

~~~sh
cat > a-probe.sh <<'SH'
set -euo pipefail
ROOT=$(pwd)
P=${CPU_PY:?Set CPU_PY}
C=$(realpath "$1")
export PYTHONPATH="$C/631/pinned/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p a-probe
export C
"$P" - <<'PY'
import copy,json,os
from pathlib import Path
from tokenizers import Tokenizer
c=Path(os.environ["C"])
t=Tokenizer.from_file(str(c/"631/sham/runs/mol-canary-density-wsd-631-b70/tokenizer.json"))
def enc(p): return t.encode(p,add_special_tokens=False).ids
for k in range(4):
    src=c/f"a-neutral-dev/panel.{k}.json"
    original=json.loads(src.read_text())
    assert len(original["items"])==1024 and len(original["groups"])==32
    for kind in ("missing","correct","wrong"):
        obj=copy.deepcopy(original)
        if kind!="missing":
            obj["name"]+=("-"+kind)
        for x in obj["items"]:
            left,right,query,tag,result=x["prompt"].splitlines()
            assert result=="Result:" and tag.endswith(("L C","R C"))
            y=x["accepted"][0]; assert y in ("fail","pass")
            assert y==(left,right)["LR".index(tag[-3])].split()[2]
            v={"missing":"C","correct":"AB"[y=="pass"],"wrong":"AB"[y=="fail"]}[kind]
            before=enc(x["prompt"])
            x["prompt"]="\n".join((left,right,query,tag[:-1]+v,result))
            after=enc(x["prompt"])
            slot=len(enc("\n".join((left,right,query,tag[:-2]))))
            assert len(before)==len(after) and before[:slot]==after[:slot] and before[slot+1:]==after[slot+1:]
            assert [after[slot]]==enc(" "+v)
        payload=json.dumps(obj,sort_keys=True)+"\n"
        if kind=="missing": assert payload==src.read_text()
        Path(f"a-probe/panel.{kind}.{k}.json").write_text(payload)
PY
if [ "${2:-}" != "--no-wait" ]; then
   for i in $(seq 1 60); do test ! -f TREATMENT_END || break; sleep 2; done
fi
test "$(cat TREATMENT_EXIT)" = 0
export ROOT P
for arm in sham dropout permanent; do
 for seed in 619 631; do
   for kind in missing correct wrong; do
     for k in 0 1 2 3; do printf '%s %s %s %s\n' "$arm" "$seed" "$kind" "$k"; done
   done
 done
done | xargs -n4 -P8 bash -c '
set -euo pipefail
arm=$1; seed=$2; kind=$3; k=$4
if [ "$arm" = sham ]; then b="$C/$seed"; id="mol-canary-density-wsd-$seed-b70"; else b="$ROOT/cell-$seed-$arm"; id="mol-canary-cue-$arm-$seed-b70"; test -s "$b/init-verified.sha256"; fi
export KLAB_WORK_DIR="$b/sham/lab"
cp=("$b"/sham/runs/"$id"/checkpoints/step_00002000_gen_*)
test "${#cp[@]}" -eq 1 && test -d "${cp[0]}"
prefix="a-probe/$arm.$seed.$kind.$k"
"$P" -m klab eval "$id" --runs-dir "$b/sham/runs" --checkpoint "${cp[0]}" --backend cpu \
 --answers "a-probe/panel.$kind.$k.json" > "$prefix.json" 2> "$prefix.log"
' cpu
"$P" - <<'PY' | tee a-probe/result.json
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
D=Path("a-probe")
out={}
for seed in (619,631):
  for arm in ("sham","dropout","permanent"):
    out[seed,arm]={}
    for kind in ("missing","correct","wrong"):
      totals=Counter(); receipts={}
      for k in range(4):
        panel=D/f"panel.{kind}.{k}.json"
        p=D/f"{arm}.{seed}.{kind}.{k}.json"
        r=json.loads(p.read_text()); a=r["answers"]
        gold=json.loads(panel.read_text())
        assert r["identity"]["step"]==2000 and r["identity"]["tokens_seen"]==192000
        assert a["sha256"]==sha256(panel.read_bytes()).hexdigest()
        got={x["id"]:x for x in a["items"]}
        assert len(got)==1024
        y={x["id"]:x["accepted"] for x in gold["items"]}
        assert all(x["accepted"]==y[i] and x["correct"]==(x["normalized_answer"] in y[i]) for i,x in got.items())
        for g in gold["groups"]:
          c=g["category"]; v=[got[i] for i in g["members"]]
          totals[c+"_groups"]+=int(all(x["correct"] for x in v))
          totals[c+"_items"]+=sum(x["correct"] for x in v)
          totals[c+"_opposite_truth"]+=sum(x["normalized_answer"] in ("fail","pass") and not x["correct"] for x in v)
          totals[c+"_other"]+=sum(x["normalized_answer"] not in ("fail","pass") for x in v)
        receipts[k]={"panel_sha256":a["sha256"],"receipt_sha256":sha256(p.read_bytes()).hexdigest(),"checkpoint_sha256":r["identity"]["checkpoint_sha256"]}
      out[seed,arm][kind]={"counts":dict(totals),"receipt":receipts}
print(json.dumps({f"{s}-{a}":v for (s,a),v in out.items()},sort_keys=True))
PY
SH
bash a-probe.sh "$(realpath "$CONTROL")" --no-wait
~~~

Technical readouts retain declared group membership, checkpoint SHA-256
and native answer receipt hashes. This is fixed **development** scoring;
do not start confirmation merely because an arm finishes or a diagnostic
shows an effect.
