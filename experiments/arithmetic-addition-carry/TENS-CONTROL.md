# Replay the frozen tens-column check

Run from the earlier replay scratch root `$D`. Use the same `$P`, Lab,
and verified reverse checkpoints. Do not train on this panel.

~~~sh
mkdir "$D/tens-control"; cd "$D/tens-control"
"$P" - <<'PY'
from collections import defaultdict, Counter
from itertools import combinations_with_replacement
from pathlib import Path
from random import Random
import json,hashlib

# Reconstruct only source-family membership; never load/scored previous confirmation answers.
def mask(a,b):
    k=c=0
    for i in range(3):
        c=int(a%10+b%10+c>=10); k|=c<<i;a,b=a//10,b//10
    return k
bins=defaultdict(list)
for a,b in combinations_with_replacement(range(100,1000),2):
    if a!=b:bins[mask(a,b)].append((a,b))
seen=set()
for i in range(8):
    pool=bins[i]; Random(34830+i).shuffle(pool)
    seen.update(pool[:1440])
assert len(seen)==11520
def key(a,b):return tuple(sorted((a,b)))
rnd=Random(4300751)
def expr(a,b):return f"Add: {' '.join(str(a))} + {' '.join(str(b))}\nResult:"
items=[]; groups={}
for label in range(10):
    for group in range(8):
        for _ in range(10000):
            tens1=rnd.randrange(10);tens2=(label-tens1)%10
            hb=rnd.randrange(1,10);ha=rnd.randrange(1,10)
            ha2=(ha+rnd.randrange(1,9)-1)%9+1
            ub=rnd.randrange(1,10)
            u=(rnd.randrange(10-ub),rnd.randrange(10-ub,10))
            b=100*hb+10*tens2+ub
            family=[(100*h+10*tens1+u[c],b,c,z) for c in range(2) for z,h in enumerate((ha,ha2))]
            ks={key(a,b) for a,b,c,z in family}
            if len(ks)!=4 or any(a==b for a,b,c,z in family) or ks&seen:continue
            seen.update(ks); break
        else:raise RuntimeError("failed to reserve fresh family")
        assert {(c,z):((a+b)//10)%10 for a,b,c,z in family}=={(c,z):(label+c)%10 for c in range(2) for z in range(2)}
        gid=f"tens-{label}-{group}"
        groups[gid]=[]
        for a,b,c,z in family:
            if group%2:a,b=b,a
            full=" ".join(f"{a+b:04d}"[::-1])
            k=f"{gid}-{c}-{z}";groups[gid].append(k)
            items.append(dict(id=k, kind="text",category=f"carry-{c}-sham-{z}",prompt=expr(a,b),accepted=[full]))
assert len(items)==320 and len(set(i["prompt"] for i in items))==320
def write(f,x):Path(f).write_text(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n")
write("panel.json",dict(schema_version=1,name="fresh-tens-carry-control",split="development",max_new_tokens=6,items=items))
write("groups.json",groups)
print(hashlib.sha256(Path("panel.json").read_bytes()).hexdigest())
PY
cat > tens-gate.json <<'JSON'
{"min_worlds_at_cutoff":72,"max_worlds":80,"each_world":"both carry states and both irrelevant edits score exactly on the tens digit","need_both_starts":true,"contrast_allowed_only_if":"both qualified at cutoff and at least one earlier checkpoint below cutoff criterion"}
JSON
for s in 937 941; do
  cell="$D/reverse-$s"; run="mol-addition-reverse-$s"; export KLAB_WORK_DIR="$cell/state"
  for n in 3072 4096; do
    stem=$(printf 'step_%08d_gen_' "$n")
    set -- "$cell/runs/$run/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1"
    "$P" -m klab checkpoint verify "$1" --json > "$s-$n.verify.json"
    "$P" -m klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu --answers "$PWD/panel.json" > "$s-$n.eval.json"
  done
done
"$P" - <<'PY'
import json,hashlib,re
from pathlib import Path
def read(f):return json.loads(Path(f).read_text())
h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
panel={x["id"]:x for x in read("panel.json")["items"]}
groups=read("groups.json")
assert len(panel)==4*80 and len(groups)==80
g=read("tens-gate.json"); out={}
for s in (937,941):
 out[str(s)]={}
 for n in (3072,4096):
  p=f"{s}-{n}.eval.json";v=read(p);a=v["answers"];u=v["identity"]
  assert read(f"{s}-{n}.verify.json")["valid"] and u["step"]==n
  assert u["run_id"]==f"mol-addition-reverse-{s}" and a["sha256"]==h("panel.json")
  z={}
  for i in a["items"]:
   assert panel[i["id"]]["accepted"]==i["accepted"]
   value=i["normalized_answer"]
   z[i["id"]]=value[2] if re.fullmatch(r"[0-9](?: [0-9]){3}",value) else None
  assert set(z)==set(panel)
  exact={k:y==panel[k]["accepted"][0][2] for k,y in z.items()}
  strict=sum(all(exact[k] for k in v) for v in groups.values())
  out[str(s)][str(n)]=dict(worlds=strict,tens_correct=sum(exact.values()),complete_sums=a["overall"]["correct"],eval_sha256=h(p))
ok=all(s["4096"]["worlds"]>=g["min_worlds_at_cutoff"] for s in out.values())
progress=any(s["3072"]["worlds"]<g["min_worlds_at_cutoff"] for s in out.values())
o=dict(readout=out,fresh_panel_sha256=h("panel.json"),gate_sha256=h("tens-gate.json"),cutoff_qualified=ok,earlier_non_saturated=progress)
Path("tens-summary.json").write_text(json.dumps(o,sort_keys=True,indent=2)+"\n")
print(json.dumps(o,sort_keys=True))
PY
~~~
