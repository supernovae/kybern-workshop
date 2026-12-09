# Rebuild the explicit receipt-pointer comparison

Use Model Lab commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe
and an existing XPU BF16 runtime profile on one B70. From
[the original receipt recipe](../receipt-binding/REPRODUCE.md), build the
tokenizer sources and run its commands through native preparation. Save
that scratch directory as ORIGINAL; you do not need to rerun the
unmarked model. TOKENIZER is the same pinned JSON used by that recipe.

Run the following from a shell with `ORIGINAL`, `TOKENIZER`, `PROFILE`,
`PY` (the XPU runtime Python), and a new absolute `D` set.
`ZE_AFFINITY_MASK` defaults to the first card; select an idle card.

~~~sh
set -euo pipefail
: "${ORIGINAL:?Set the original receipt scratch directory}"
: "${TOKENIZER:?Set the pinned tokenizer JSON}"
: "${PROFILE:?Set the verified XPU profile}"
: "${PY:?Set the runtime Python}"
: "${D:?Set a new absolute scratch directory}"
: "${ZE_AFFINITY_MASK:=0}"
mkdir -p "$D"
cd "$D"
export KLAB_WORK_DIR="$D/lab" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ZE_AFFINITY_MASK
mkdir valid sham
klab() { "$PY" -m klab "$@"; }
cat > build.py <<'PYCODE'
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json, sys
from tokenizers import Tokenizer

old, out, vocab = map(Path, sys.argv[1:4])
tok = Tokenizer.from_file(str(vocab))
def digest(p): return sha256(p.read_bytes()).hexdigest()
def js(p, data): p.write_text(json.dumps(data, sort_keys=True) + "\n")
def enc(text): return tok.encode(text, add_special_tokens=False).ids
base = json.loads((old/"plan.json").read_text())
assert digest(vocab) == base["tokenizer_sha256"]
for name, value in base["input_sha256"].items():
    assert digest(old/name) == value, name
arms = ("valid", "sham")
by_split = {}
def rendered(text, answer, stats):
    a, b, q, z = text.splitlines()
    rows = [r.split()[1:] for r in (a, b)]
    assert len(rows) == 2 and all(len(r) == 3 for r in rows)
    query, tag = q.split()[1], z.split()[1]
    selected, = [i for i, r in enumerate(rows) if r[0] == query]
    newest, = [i for i, r in enumerate(rows) if r[2] == "A"]
    assert rows[selected][1] == answer and tag in "AB"
    markers = {"valid": selected, "sham": newest ^ (tag == "B"), "flip": 1-selected}
    status = "agree" if rows[0][1] == rows[1][1] else "opposite"
    stats[status]["rows"] += 1
    stats[status]["changed"] += selected != markers["sham"]
    for arm in arms:
        stats[status]["labels", arm, answer] += 1
        stats[status]["marker", arm, markers[arm]] += 1
        if status == "opposite":
            stats[status]["marker_only", arm, markers[arm], answer] += 1
    if status == "opposite":
        stats[status]["sham_query_blind",a,b,z,markers["sham"],answer] += 1
    plain = enc(text + "\nResult: " + answer)
    text_by_arm = {arm: f"{text} {'LR'[marker]}" for arm, marker in markers.items()}
    for shown, marker in markers.items():
        s = text_by_arm[shown]
        before, after = enc(s+"\nResult:"), enc(s+"\nResult: "+answer)
        assert len(before) == len(after)-2 and len(after) <= 63
        assert after[:len(before)] == before
        loc = len(enc(text))
        assert after[:loc] + after[loc+1:] == plain
        assert after[loc] == (460,686)[marker]
    return text_by_arm, rows[1-selected][1]

def summarize(stats):
    result = {}
    for label, c in stats.items():
        assert 2*c["changed"] == c["rows"]
        for arm in arms:
            assert c["labels",arm,"pass"] == c["labels",arm,"fail"] == c["rows"]//2
            assert c["marker",arm,0] == c["marker",arm,1] == c["rows"]//2
        if label == "opposite":
            for arm in arms:
                for marker in (0,1):
                    assert c["marker_only",arm,marker,"pass"] == c["marker_only",arm,marker,"fail"] == c["rows"]//4
            for x, count in c.items():
                if isinstance(x,tuple) and x[0]=="sham_query_blind":
                    assert c[x[:-1]+("pass",)] == c[x[:-1]+("fail",)] == count
        result[label] = {"rows": c["rows"], "different_marker": c["changed"],
                         "query_blind_sham_ceiling": c["rows"] if label=="agree" else c["rows"]//2}
    return result

for name in ("train","validation"):
    by_arm = {a: [] for a in arms}
    stats = defaultdict(Counter)
    for line in (old/(name+".jsonl")).read_text().splitlines():
        frame = json.loads(line)
        text, answer = (m["content"] for m in frame["messages"])
        prompts, _ = rendered(text, answer, stats)
        for a in arms:
            frame["messages"][0]["content"] = prompts[a]
            by_arm[a].append(json.dumps(frame, sort_keys=True)+"\n")
    for a, lines in by_arm.items():
        (out/a/(name+".jsonl")).write_text("".join(lines))
    by_split[name] = summarize(stats)
held = json.loads((old/"held.json").read_text())
for a in arms:
    (out/a/"groups.json").write_bytes((old/"groups.json").read_bytes())
panels = {a: [] for a in ("valid","sham","flip")}
stats = defaultdict(Counter)
for row in held["items"]:
    assert row["prompt"].endswith("\nResult:") and len(row["accepted"]) == 1
    prompts, wrong_row_answer = rendered(row["prompt"].removesuffix("\nResult:"), row["accepted"][0], stats)
    for a in panels:
        answers = [wrong_row_answer] if a=="flip" else row["accepted"]
        panels[a].append(dict(row,prompt=prompts[a]+"\nResult:",accepted=answers))
by_split["held"] = summarize(stats)
manifest = {}
for a, rows in panels.items():
    assert len(rows) == len({tuple(enc(r["prompt"])) for r in rows}) == 4096
    work = out/("valid" if a=="flip" else a)
    key = "flip" if a=="flip" else "held"
    manifest[a] = []
    for i in range(4):
        dest = work/f"{key}.{i}.json"
        js(dest, dict(held, name=f"receipt-pointer-{a}-{i}", items=rows[1024*i:1024*(i+1)]))
        manifest[a].append(digest(dest))
js(out/"protocol.json", dict(schema_version=1, question="Can the model read an externally supplied left/right receipt pointer?",
    baseline_plan_sha256=digest(old/"plan.json"), tokenizer_sha256=digest(vocab),
    split=by_split, input_sha256={str(p.relative_to(out)):digest(p) for a in arms for p in sorted((out/a).glob("*.jsonl"))},
    held_shard_sha256=manifest, groups_sha256=digest(old/"groups.json"),
    seed=619, steps=[512,1024,1536], targets_per_step=96,
    gate="at endpoint valid arm >=58/64 strictly correct known-ID groups in each scope, and >=58/64 strict groups on both original and switched-marker conflicting prompts scored against the marked row",
    evaluation_scope="held-out checkpoint pairs reused from published baseline; no threshold or model selection on this panel",
    interventions="switched marker retains queried ID; diagnostic only; score the visible receipt selected by the marker, not the queried ID",
    decision="if pass, selection/output is learnable with an external pointer; does not show ID selection or abstention. If fail, hold both branches. Sham-trained arm assesses ordinary ID learning under one extra nuisance token."))
print((out/"protocol.json").read_text(),end="")
PYCODE
"$PY" build.py "$ORIGINAL" "$D" "$TOKENIZER"

for arm in valid sham; do
  work="$D/$arm"
  klab config derive "$ORIGINAL/run.yaml" --set "name=\"mol-receipt-pointer-$arm\"" \
    --set "dataset.cache_dir=\"$work/prepared\"" --set "dataset.train_path=\"$work/train.jsonl\"" \
    --set "dataset.validation_path=\"$work/validation.jsonl\"" --set "logging.root_dir=\"$work/runs\"" \
    --output "$work/run.yaml"
  klab config validate "$work/run.yaml" --kind run
  klab data prepare "$work/run.yaml" --cold-verify
done

cat > audit.py <<'PYCODE'
from hashlib import sha256
from pathlib import Path
import numpy as np, json, sys
old, out = map(Path, sys.argv[1:])
def digest(p): return sha256(p.read_bytes()).hexdigest()
def prepared(root): manifests = list((root/"prepared").glob("*/manifest.json")); assert len(manifests)==1; return manifests[0].parent
orig, valid, sham = [prepared(p) for p in (old,out/"valid",out/"sham")]
protocol = json.loads((out/"protocol.json").read_text())
for path,h in protocol["input_sha256"].items():
    assert digest(out/path)==h,path
r = {"protocol_sha256": digest(out/"protocol.json"), "splits": {}}
for split,n in [("train",8192),("validation",2048)]:
    paths = [d/f"{split}.npy" for d in (orig,valid,sham)]
    masks = [d/f"{split}_supervision.npy" for d in (orig,valid,sham)]
    o,v,s = [np.load(p) for p in paths]
    m = [np.load(p) for p in masks]
    assert all(x.shape==(n*64+1,) for x in [o,v,s,*m])
    assert np.array_equal(m[1],m[2]) and np.array_equal(v[m[1].astype(bool)],s[m[2].astype(bool)])
    assert np.array_equal(o[m[0].astype(bool)],v[m[1].astype(bool)])
    assert int(m[1].sum())==n*3 and v[-1]==s[-1]==o[-1]
    O,V,S = [x[:-1].reshape(n,64) for x in (o,v,s)]
    for x,y,z,ym in zip(O,V,S,m[1][:-1].reshape(n,64)):
        i=int(np.flatnonzero(x!=y)[0]); assert i < int(np.flatnonzero(ym)[0])
        assert y[i] in (460,686) and z[i] in (460,686), (i,y)
        assert np.array_equal(x[:-1],np.delete(y,i)) and np.array_equal(x[:-1],np.delete(z,i))
        assert x[-1]==y[-1]==z[-1]
    changed=np.count_nonzero(V!=S,axis=1)
    assert int(changed.max())==1 and int(changed.sum())==n//2
    r["splits"][split]=dict(rows=n,different_marker_rows=int(changed.sum()),supervised_targets=n*3,
        packed_sha256={arm:digest(p) for arm,p in zip(("baseline","valid","sham"),paths)},
        mask_sha256={arm:digest(p) for arm,p in zip(("baseline","valid","sham"),masks)})
(out/"pack-audit.json").write_text(json.dumps(r,sort_keys=True)+"\n")
print((out/"pack-audit.json").read_text(),end="")
PYCODE
"$PY" audit.py "$ORIGINAL" "$D"
~~~

Check the report against [the recorded native packing audit](results/pack-audit.json)
before using a GPU. The evaluation uses four unchanged 1,024-item shards
per panel to stay within the native exact-answer limit.

~~~sh
for arm in valid sham; do
 run="mol-receipt-pointer-$arm-619-b70"
 klab train "$PWD/$arm/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$arm/train.log" 2>&1
 for step in 0 512 1024 1536; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/$arm/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  klab checkpoint verify "$1" --json > "$arm/$step.verify.json"
 done
done
"$PY" - <<'PY'
from pathlib import Path
import json
sha=[]
for d in ("valid","sham"):
  verify=json.loads((Path(d)/"0.verify.json").read_text())
  assert verify["valid"] and verify["resume_level"]=="full"
  sha.append([x for x in verify["files"] if x["name"].endswith(".safetensors")])
assert sha[0]==sha[1] and len(sha[0])==1,sha
Path("initial.sha256").write_text(sha[0][0]["sha256"]+"\n")
PY
for a in valid sham; do
 run="mol-receipt-pointer-$a-619-b70"
 for step in 512 1024 1536; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$PWD/$a/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1"
  for i in 0 1 2 3; do printf '%s %s %s %s %s\n' "$a" "$step" "$1" held "$i"; done
  if [ "$a" = valid ] && [ "$step" = 1536 ]; then
   for i in 0 1 2 3; do printf '%s %s %s %s %s\n' "$a" "$step" "$1" flip "$i"; done
  fi
 done
done | xargs -n5 -P6 bash -c '
set -e
k=$0; arm=$1; step=$2; cp=$3; panel=$4; i=$5
"$k" -m klab eval "mol-receipt-pointer-$arm-619-b70" --runs-dir "$PWD/$arm/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/$arm/$panel.$i.json" > "$arm/$panel.$step.$i.eval.part" 2> "$arm/$panel.$step.$i.eval.log"
mv "$arm/$panel.$step.$i.eval.part" "$arm/$panel.$step.$i.eval.json"
' "$PY"
cat > collect.py <<'PYCODE'
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import json

def read(p): return json.loads(Path(p).read_text())
def digest(p): return sha256(Path(p).read_bytes()).hexdigest()
protocol = read("protocol.json")
result = dict(schema_version=1, seed=protocol["seed"], protocol_sha256=digest("protocol.json"),
              packing_sha256=digest("pack-audit.json"), lab_commit="6b488cbdbc7796ed57d0d386e35608e60de0acbe",
              starting_weights_sha256=Path("initial.sha256").read_text().strip(), arms={})
def collect(arm, panel, step):
    scores, scored, labels, predictions = {}, {}, {}, {}
    reports=[]
    for i, sha in enumerate(protocol["held_shard_sha256"][panel if panel=="flip" else arm]):
        declaration=Path(arm)/f"{panel}.{i}.json"
        observed=Path(arm)/f"{panel}.{step}.{i}.eval.json"
        assert digest(declaration)==sha
        d,r=read(declaration),read(observed)
        assert r["answers"]["sha256"]==sha
        ident=r["identity"]
        assert ident["step"]==step and ident["tokens_seen"]==step*96
        assert ident["run_id"]==f"mol-receipt-pointer-{arm}-619-b70"
        assert ident["training_runtime"]["backend"]=="xpu" and ident["runtime"]["backend"]=="cpu"
        assert ident["config"]["seed"]==619 and ident["tokenizer_sha256"]==protocol["tokenizer_sha256"]
        if reports: assert ident==reports[-1]["identity"]
        reports.append(r)
        native={row["id"]:row for row in r["answers"]["items"]}
        assert len(native)==len(r["answers"]["items"])==len(d["items"])==1024
        for row in d["items"]:
            i=row["id"]
            assert i not in scored and row["accepted"]==native[i]["accepted"] and row["category"]==native[i]["category"]
            labels[i]=row["accepted"][0]
            predictions[i]=native[i]["normalized_answer"]
            scored[i]=predictions[i]==labels[i]
            assert scored[i]==native[i]["correct"]
        scores[observed.name]=digest(observed)
    group_path=Path(arm)/"groups.json"
    assert digest(group_path)==protocol["groups_sha256"]
    groups=read(group_path)
    ids=[i for group in groups for i in group["items"]]
    assert len(ids)==len(set(ids))==4096 and set(ids)==set(scored)
    by_scope={}
    for scope in ("agree","opposite"):
        g=[x["items"] for x in groups if x["scope"]==scope]
        assert len(g)==64 and all(len(x)==32 for x in g)
        by_scope[scope]={"items_correct":sum(scored[i] for x in g for i in x), "strict":sum(all(scored[i] for i in x) for x in g), "worlds":64,"items":2048}
    order={}
    for o in ("0","1"):
        g=[[i for i in x["items"] if i.split(":")[1]==o] for x in groups if x["scope"]=="opposite"]
        assert all(len(x)==16 for x in g)
        order[o]={"strict": sum(all(scored[i] for i in x) for x in g), "items_correct":sum(scored[i] for x in g for i in x)}
    return dict(by_scope=by_scope, opposite_by_display_order=order, evaluation_sha256=scores,
                checkpoint_sha256=reports[0]["identity"]["checkpoint_sha256"],
                supervised_targets=step*96),scored,labels,predictions

for a in ("valid","sham"):
    result["arms"][a]={"checkpoints":{},"run_id":f"mol-receipt-pointer-{a}-619-b70"}
    for step in protocol["steps"]:
        assert read(f"{a}/{step}.verify.json")["valid"]
        summary,scored,labels,predictions=collect(a,"held",step)
        result["arms"][a]["checkpoints"][str(step)]=summary
        if a=="valid" and step==1536:
            normal=(scored,labels,predictions)
switched, s_ok,s_labels,s_pred=collect("valid","flip",1536)
ok,labels,pred=normal
groups=[g["items"] for g in read("valid/groups.json") if g["scope"]=="opposite"]
assert all(labels[i]!=s_labels[i] for g in groups for i in g)
result["flip"]=dict(switched, original_and_flipped_strict=sum(all(ok[i] and s_ok[i] for i in g) for g in groups),
                   changed_toward_marked_row=sum(ok[i] and s_ok[i] for g in groups for i in g))
result["gate_passed"]=all(x["strict"]>=58 for x in result["arms"]["valid"]["checkpoints"]["1536"]["by_scope"].values()) and result["flip"]["original_and_flipped_strict"]>=58
Path("result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
for a, item in result["arms"].items():
    print(a, {s:r["by_scope"] for s,r in item["checkpoints"].items()})
print("SWITCH",switched["by_scope"],result["flip"]["original_and_flipped_strict"],result["flip"]["changed_toward_marked_row"])
print("GATE",result["gate_passed"])
PYCODE
"$PY" collect.py
~~~

The runtime reports are local: keep the generated JSONL, packed arrays,
weights and per-item reports in the scratch directory. The compact
[results](results/result.json) bind the run IDs, checkpoint digests and
exact evaluation receipts. To compare outcomes, use the per-group
counts and the switched-marker panel. The latter is scored against the
marked receipt with the checkpoint ID unchanged.
