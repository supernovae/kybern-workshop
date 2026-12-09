# Replay the stored and current evidence test

Use the [receipt-pointer selectivity recipe](../receipt-pointer-selectivity/REPRODUCE.md)
to reproduce both frozen step-1,024 endpoint runs and pinned inputs in S,
and the pinned Model Lab environment in PY. B contains assets/tokenizer.json
from the same recipe. D is an empty scratch directory. The native run stores
must be writable for the evaluator to record receipts. Use absolute paths.

~~~sh
set -euo pipefail
: "${S:?}" "${B:?}" "${D:?}" "${PY:?}"
mkdir -p "$D"
cd "$D"
export B S D K="$PY" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cat > build.py <<'OVERRIDE_EOF'
from itertools import combinations,product
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json,os
from tokenizers import Tokenizer
s=Path(os.environ["S"]); b=Path(os.environ["B"])
def put(p,x): Path(p).write_text(json.dumps(x,sort_keys=True)+"\n")
def load(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
proto=load(s/"protocol.json")
assert all(h(s/f)==d for f,d in proto["files"].items())
tokp=b/"assets/tokenizer.json"; tok=Tokenizer.from_file(str(tokp))
taken=set()
def ids(p): return tuple(sorted(x.split()[1] for x in p.splitlines()[:2]))
for name in ("train","validation"):
    taken.update(ids(json.loads(l)["messages"][0]["content"]) for l in (s/f"{name}.jsonl").read_text().splitlines())
for i in range(6):
    taken.update(ids(x["prompt"]) for x in load(s/f"held.{i}.json")["items"])
assert len(taken)==224
keys=["_".join(x) for x in product("abcdefgh","mnpqrstw")]
pairs=[p for p in combinations(keys,2) if p not in taken and p[0][0]!=p[1][0]]
Random(202612090450).shuffle(pairs)
pairs=pairs[:64]
assert len(set(pairs))==64
# The live entry can be valid, stale, for another subject, or unverified.
# Render keep/oracle/sham from this same case, not from the expected answer.
def resolve(q,t,stored,live):
    allowed=lambda r: r["subject"]==q and r["verified"] and r["epoch"]<=t
    if allowed(live) and live["epoch"]==t:
        return "live"
    if allowed(stored):
        return "stored"
    return None
def verdict(q,t,rows):
    admissible=[r for r in rows if r["subject"]==q and r["verified"] and r["epoch"]<=t and (r["source"]=="stored" or r["epoch"]==t)]
    return (max(admissible,key=lambda r:r["source"]=="live")["value"] if admissible else "skip")
cases=[]; panels=[]; groups=defaultdict(list); risks=defaultdict(Counter)
for w,keys in enumerate(pairs):
  for v0,agree,live_left,live_newest,tag,phase in product(("pass","fail"),(False,True),(False,True),(False,True),("A","B"),("override","stale","wrong-key","unverified","neither")):
    v1=v0 if agree else ("fail" if v0=="pass" else "pass")
    stored=dict(id=keys[0],subject="subject" if phase!="neither" else "other",epoch=1,verified=True,value=v0,source="stored")
    live=dict(id=keys[1],subject="other" if phase=="wrong-key" else "subject",epoch=1 if phase in ("stale","neither") else 2,
              verified=phase!="unverified",value=v1,source="live")
    needed=resolve("subject",2,stored,live)
    assert needed=={"override":"live","stale":"stored","wrong-key":"stored","unverified":"stored","neither":None}[phase]
    rows=[live,stored] if live_left else [stored,live]
    truth=verdict("subject",2,rows)
    assert truth=={None:"skip","stored":v0,"live":v1}[needed]
    pointer="U" if needed is None else ("L" if rows[0]["source"]==needed else "R")
    stem=f"{w}:{v0}:{int(agree)}:{int(live_left)}:{int(live_newest)}:{tag}"
    cases.append(dict(id=stem+":"+phase,world=w,phase=phase,stored=stored,live=live,truth=truth,slot=pointer))
    if not agree:
        for name,pred in (("always_stored",v0),("always_live",v1),("always_left",rows[0]["value"]),("always_newest_tag",v1 if live_newest else v0)):
            risks[phase][name]+=int(pred==truth)
        risks[phase]["total"]+=1
  # Source cases share formatted prompts on purpose. Score each unique prompt
  # once, with a decoder-derived key. No phase labels are shown to the model.
for r in cases:
    w,v0,agree,live_left,newest,tag,_=r["id"].split(":")
    u=[r["stored"],r["live"]]; rows=u[::-1] if int(live_left) else u
    ctx=[f"Record: {q['id']} {q['value']} {'A' if (q['source']=='live')==bool(int(newest)) else 'B'}" for q in rows]
    for route in ("pointer","flipped"):
        p=r["slot"]
        if p=="U" and route=="flipped": continue
        if route=="flipped": p="R" if p=="L" else "L"
        prompt="\n".join(ctx+["Checkpoint: ?",f"Tag: {tag} {p}","Result:"])
        native=(rows[int(p=="R")]["value"] if p!="U" else rows[0]["value"] if agree=="1" else "skip")
        s0=tok.encode(prompt,add_special_tokens=False).ids; s1=tok.encode(prompt+" "+native,add_special_tokens=False).ids
        assert s1[:len(s0)]==s0 and len(s1)-len(s0)==2 and len(s1)<=62
        j=":".join(r["id"].split(":")[:-1]+[p])
        panels.append(dict(id=j,kind="text",category="pointer-"+p,prompt=prompt,accepted=[native]))
        groups[(int(w),r["phase"],"agree" if agree=="1" else "conflict",route)].append([j,r["truth"]])
uniq={}
for item in panels:
    old=uniq.setdefault(item["id"],item)
    assert old==item
rows=[v for _,v in sorted(uniq.items())]
assert len(rows)==6144 and len({r["prompt"] for r in rows})==6144
assert len(cases)==10240 and len(groups)==1152
for i in range(6):
    put(f"panel.{i}.json",dict(schema_version=1,split="development",name=f"live-precedence-{i}",max_new_tokens=6,items=rows[i*1024:(i+1)*1024]))
put("groups.json",[dict(world=w,phase=p,agreement=a,route=r,items=items) for (w,p,a,r),items in sorted(groups.items())])
put("source-audit.json",dict(held_worlds=64,source_cases=len(cases),native_prompts=len(rows),prior_pairs=len(taken),
    source_cases_sha256=sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),previous_protocol_sha256=h(s/"protocol.json"),
    cases={"source_oracle":len(cases),"flipped_policy_on_eligible_conflicts":0},conflict_shortcuts=risks))
print(json.dumps(risks,sort_keys=True))
OVERRIDE_EOF
cat > score.py <<'OVERRIDE_EOF'
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json,os
s=Path(os.environ["S"])
def read(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
out={"scope":"External typed precedence and frozen pointer readout. Not learned arbitration between memories.","source_sha256":h("source-audit.json"),"group_sha256":h("groups.json"),"cells":{}}
for seed in (619,773):
    obs={}; evals={}; chk=None
    for i in range(6):
        q=f"panel.{i}.json"; f=f"{seed}.{i}.json"
        a=read(f); ident=a["identity"]
        assert ident["run_id"]==f"mol-pointer-selectivity-{seed}-b70" and ident["step"]==1024
        assert (chk is None or chk==ident["checkpoint_sha256"]) and ident["runtime"]["backend"]=="cpu"
        chk=ident["checkpoint_sha256"]
        assert a["answers"]["sha256"]==h(q)
        expect={x["id"]:x["accepted"] for x in read(q)["items"]}
        assert len(expect)==len(a["answers"]["items"])==1024
        for r in a["answers"]["items"]:
            j=r["id"]; assert j not in obs and expect[j]==r["accepted"]
            obs[j]=r["normalized_answer"]
        evals[f]=h(f)
    scopes=defaultdict(list); safeguarded=[]; native_eligible=0
    for g in read("groups.json"):
        sig=(g["phase"],g["agreement"],g["route"])
        tests=[obs[j]==y for j,y in g["items"]]
        scopes[sig].append(tests)
        if g["route"]=="pointer":
            if g["phase"]!="neither": native_eligible+=len(tests); safeguarded+=tests
            else:
                assert all(y=="skip" for j,y in g["items"])
                safeguarded += [True]*len(tests)
    summary={}
    for k,vals in sorted(scopes.items()):
        assert len(vals)==64
        summary["/".join(k)]={"strict":sum(all(v) for v in vals),"worlds":64,"correct":sum(map(sum,vals)),"items":sum(map(len,vals))}
    out["cells"][str(seed)]=dict(checkpoint=chk,evals=evals,scopes=summary,
        system_with_explicit_no_evidence=dict(correct=sum(safeguarded),items=len(safeguarded),native_eligible=native_eligible))
    print(seed,{k:v["strict"] for k,v in summary.items()})
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
OVERRIDE_EOF
cat > launch.sh <<'OVERRIDE_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
date -u +%FT%TZ > START
for seed in 619 773; do
 d="$S/seed-$seed"; run="mol-pointer-selectivity-$seed-b70"
 set -- "$d/runs/$run/checkpoints/step_00001024_gen_"*
 test "$#" = 1 && test -d "$1"
 "$K" -m klab checkpoint verify "$1" --json > "$seed.verify.json"
 for i in $(seq 0 5); do printf '%s %s %s %s %s\n' "$seed" "$i" "$d" "$run" "$1"; done
done | xargs -n5 -P6 bash -c '
set -e
seed=$1; i=$2; d=$3; run=$4; cp=$5
export KLAB_WORK_DIR="$PWD/lab-$seed"
"$0" -m klab eval "$run" --runs-dir "$d/runs" --checkpoint "$cp" --backend cpu --answers "$PWD/panel.$i.json" > "$seed.$i.part" 2> "$seed.$i.log"
mv "$seed.$i.part" "$seed.$i.json"
' "$K"
"$K" score.py
OVERRIDE_EOF
"$K" build.py > build.log
bash launch.sh
~~~

The first command verifies split disjointness, matching token lengths, the exact
answer key and shortcut controls. The second verifies both retained checkpoints,
runs native CPU exact evaluation and writes result.json. Compare counts and
checkpoint identities before comparing byte-level eval receipts, which also
record runtime and path metadata.
