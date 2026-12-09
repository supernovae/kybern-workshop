# Replay the query-first placement check

This diagnostic reuses the compound arm of the [receipt-ID comparison](README.md)
as its control. Keep that study's source, prepared inputs, and
`result.json` in ORIGINAL. Set the same `TOKENIZER`, `PROFILE`, and
`PY` used by the previous [replay](REPRODUCE.md). Run from a new
`query-first` directory inside ORIGINAL so the readout can bind the
previous result. Use the B70 that ran the compound arm (visible card
2 in the recorded comparison). You do not need to redo the compound run.

~~~sh
set -euo pipefail
: "${ORIGINAL:?Set original receipt-ID scratch directory}"
: "${TOKENIZER:?Set pinned tokenizer JSON}"
: "${PROFILE:?Set verified XPU runtime profile}"
: "${PY:?Set runtime Python}"
mkdir "$ORIGINAL/query-first"
cd "$ORIGINAL/query-first"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 KLAB_WORK_DIR="$PWD/lab"
: "${ZE_AFFINITY_MASK:=2}"
export ZE_AFFINITY_MASK
klab() { "$PY" -m klab "$@"; }

cat > build.py <<'PYCODE'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys
from tokenizers import Tokenizer
orig=Path(sys.argv[1])
t=Tokenizer.from_file(sys.argv[2])
def ids(text): return t.encode(text,add_special_tokens=False).ids
def h(p): return sha256(p.read_bytes()).hexdigest()
def put(p,a): p.write_text(json.dumps(a,sort_keys=True)+"\n")
p=json.loads((orig/"protocol.json").read_text())
def first(s):
    a,b,q,z=s.splitlines()
    assert a.startswith("Record:") and b.startswith("Record:") and q.startswith("Checkpoint:") and z.startswith("Tag:")
    v="\n".join((q,a,b,z))
    assert Counter(ids(s+"\nResult:"))==Counter(ids(v+"\nResult:"))
    old_end=s.index("\nTag:")
    new_end=v.index("\nTag:")
    assert len(ids(s[:old_end]))==len(ids(v[:new_end]))
    return v
files=[]
for n in ("train","validation"):
    source=orig/"compound"/f"{n}.jsonl"
    assert h(source)==p["input_sha256"][f"compound/{n}.jsonl"]
    rows=[]
    for line in source.read_text().splitlines():
        r=json.loads(line)
        orig_prompt,answer=[m["content"] for m in r["messages"]]
        r["messages"][0]["content"]=first(orig_prompt)
        new=ids(r["messages"][0]["content"]+"\nResult: "+answer)
        old=ids(orig_prompt+"\nResult: "+answer)
        assert len(new)==len(old) and new[-2:]==old[-2:] and Counter(new)==Counter(old)
        rows.append(json.dumps(r,sort_keys=True)+"\n")
    out=Path(f"{n}.jsonl")
    out.write_text("".join(rows)); files.append(out)
for i in range(4):
    name=f"held.{i}.json"
    source=orig/"compound"/name
    assert h(source)==p["input_sha256"][f"compound/{name}"]
    r=json.loads(source.read_text())
    r["name"]=f"receipt-query-first-{i}"
    for item in r["items"]:
        assert item["prompt"].endswith("\nResult:")
        item["prompt"]=first(item["prompt"].removesuffix("\nResult:"))+"\nResult:"
    out=Path(name);put(out,r);files.append(out)
s=orig/"groups.json"; assert h(s)==p["groups_sha256"]
Path("groups.json").write_bytes(s.read_bytes());files.append(Path("groups.json"))
put(Path("protocol.json"),dict(schema_version=1, comparison="Checkpoint field first versus original field after both receipts", seed=619, checkpoints=[512,1024,1536], targets_per_step=96, input_sha256={str(x):h(x) for x in files},baseline_protocol_sha256=h(orig/"protocol.json"),gate=p["gate"],decision="If query-first qualifies, validate on fresh aliases/pairs before using unmarked binding in an abstention study. If it misses, close direct ID localization for this assay; no size sweep or absence claim."))
PYCODE
"$PY" build.py "$ORIGINAL" "$TOKENIZER"
klab config derive "$ORIGINAL/compound/run.yaml" --set 'name="mol-receipt-query-first"' \
  --set "dataset.cache_dir=\"$PWD/prepared\"" \
  --set "dataset.train_path=\"$PWD/train.jsonl\"" --set "dataset.validation_path=\"$PWD/validation.jsonl\"" \
  --set "logging.root_dir=\"$PWD/runs\"" --output "$PWD/run.yaml"
klab config validate "$PWD/run.yaml" --kind run
klab data prepare "$PWD/run.yaml" --cold-verify
cat > audit.py <<'PYCODE'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,sys,numpy as np
from tokenizers import Tokenizer
o=Path(sys.argv[1]); t=Tokenizer.from_file(sys.argv[2])
def sha(p): return sha256(p.read_bytes()).hexdigest()
previous,=list((o/"compound/prepared").glob("*/manifest.json"))
current,=list(Path("prepared").glob("*/manifest.json"))
p=json.loads(Path("protocol.json").read_text())
assert all(sha(Path(f))==hash for f,hash in p["input_sha256"].items())
r={"protocol_sha256":sha(Path("protocol.json"))}
for n,num in [("train",8192),("validation",2048)]:
    (x,xm),(y,ym)=[(np.load(m.parent/f"{n}.npy"),np.load(m.parent/f"{n}_supervision.npy")) for m in (previous,current)]
    assert len(x)==len(y)==64*num+1 and np.array_equal(xm,ym) and np.array_equal(x[xm.astype(bool)],y[ym.astype(bool)])
    assert int(ym.sum())==3*num
    for i,l in enumerate(Path(f"{n}.jsonl").read_text().splitlines()):
        q,a=[m["content"] for m in json.loads(l)["messages"]]
        f=t.encode(q+"\nResult: "+a,add_special_tokens=False).ids
        new=y[i*64:(i+1)*64].tolist()
        old=x[i*64:(i+1)*64].tolist()
        assert new[:len(f)]==f and Counter(new)==Counter(old)
        assert new[len(f)]==3 and new[len(f)-2:]==old[len(f)-2:]
    r[n]={"rows":num,"targets":int(ym.sum()),"packed_sha256":sha(current.parent/f"{n}.npy"),"mask_sha256":sha(current.parent/f"{n}_supervision.npy")}
Path("pack-audit.json").write_text(json.dumps(r,sort_keys=True)+"\n")
PYCODE
"$PY" audit.py "$ORIGINAL" "$TOKENIZER"
~~~

The audit checks that query placement changes order within the input
but leaves each row's token multiset, total length, supervised token
positions and supervised answers identical. The held panel shares
the exact item identities and answer groups with the previous study.

~~~sh
run=mol-receipt-query-first-619-b70
klab train "$PWD/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > train.log 2>&1
for step in 0 512 1024 1536; do
 stem=$(printf 'step_%08d_gen_' "$step")
 set -- "$PWD/runs/$run/checkpoints/$stem"*
 test "$#" = 1 && test -d "$1"
 klab checkpoint verify "$1" --json > "$step.verify.json"
done
for step in 512 1024 1536; do
 stem=$(printf 'step_%08d_gen_' "$step")
 set -- "$PWD/runs/$run/checkpoints/$stem"*
 test "$#" = 1 && test -d "$1"
 for i in 0 1 2 3; do printf '%s %s %s\n' "$step" "$1" "$i"; done
done | xargs -n3 -P6 bash -c '
set -e
k=$0; step=$1; cp=$2; i=$3
"$k" -m klab eval mol-receipt-query-first-619-b70 --runs-dir "$PWD/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/held.$i.json" > "$step.$i.eval.part" 2> "$step.$i.eval.log"
mv "$step.$i.eval.part" "$step.$i.eval.json"
' "$PY"
cat > collect.py <<'PYCODE'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
def read(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
plan=read("protocol.json")
assert all(h(p)==s for p,s in plan["input_sha256"].items())
base=read("../result.json")
start=read("0.verify.json")
weights=[x["sha256"] for x in start["files"] if x["name"].endswith(".safetensors")]
assert start["valid"] and weights==[base["starting_weights_sha256"]]
groups=read("groups.json")
result={"schema_version":1,"baseline_result_sha256":h("../result.json"),"protocol_sha256":h("protocol.json"),"native_pack_audit_sha256":h("pack-audit.json"),"starting_weights_sha256":weights[0],"scores":{}}
for step in plan["checkpoints"]:
    assert read(f"{step}.verify.json")["valid"]
    byid, outputs, hashes = {}, Counter(), {}
    ref_ident=None
    for i in range(4):
        ref=f"held.{i}.json"; scored=f"{step}.{i}.eval.json"
        r=read(scored); ident=r["identity"]
        assert ident["step"]==step and ident["tokens_seen"]==96*step and ident["config"]["seed"]==619
        assert ident["run_id"]=="mol-receipt-query-first-619-b70" and ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
        assert ref_ident is None or ref_ident==ident
        ref_ident=ident
        assert r["answers"]["sha256"]==h(ref)
        truth={x["id"]:x for x in read(ref)["items"]}
        assert len(truth)==len(r["answers"]["items"])==1024
        for x in r["answers"]["items"]:
            j=x["id"]; assert j not in byid and truth[j]["accepted"]==x["accepted"] and truth[j]["category"]==x["category"]
            byid[j]=x["normalized_answer"] in x["accepted"]
            assert byid[j]==x["correct"]
            if x["category"].endswith("-opposite"):
                y=x["normalized_answer"]
                outputs[y if y in ("pass","fail") else "other"]+=1
        hashes[scored]=h(scored)
    assert set(byid)=={j for g in groups for j in g["items"]} and len(byid)==4096
    scores={}
    for scope in ("agree","opposite"):
        for s in ("shared-first","shared-second","all"):
            rows=[x["items"] for x in groups if x["scope"]==scope and (s=="all" or x["stratum"]==s)]
            scores[f"{scope}:{s}"]={"strict":sum(all(byid[i] for i in row) for row in rows),"correct_items":sum(byid[i] for row in rows for i in row),"groups":len(rows)}
    result["scores"][step]={"scopes":scores,"conflict_outputs":outputs,"evaluation_sha256":hashes,"checkpoint_sha256":ref_ident["checkpoint_sha256"]}
    print(step,{k:v["strict"] for k,v in scores.items()},outputs)
v=result["scores"][1536]["scopes"]
result["gate_passed"]=all(v[k]["strict"]>=n for k,n in (("agree:all",58),("opposite:all",58),("opposite:shared-first",29),("opposite:shared-second",29)))
Path("result.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
print("GATE",result["gate_passed"])
PYCODE
"$PY" collect.py
~~~
