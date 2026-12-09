# Replay the explicit carry-in comparison

Use the completed materialization of [addition](REPRODUCE.md) and the
[fresh tens-column panel](TENS-CONTROL.md). Neither source depends on
the model predicting an answer. Use the pinned Model Lab interpreter
`$P`, authorized B70 `$PROFILE`, and scratch root from those instructions.
Set `RECIPE` to this experiment directory, and keep confirmation unscored.
This test starts from fresh weights; it does not continue the previous
addition weights.

~~~sh
D="$D/carry-bit"
mkdir "$D"; cd "$D"
export D P B PROFILE
cp "$RECIPE/carry-gate.json" gate.json
cat > source.py <<'PY'
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json,os,re
from tokenizers import Tokenizer
def j(x):return json.dumps(x,sort_keys=True,separators=(",",":"))+"\n"
def save(f,x): Path(f).write_text(j(x))
def sha(f):return sha256(Path(f).read_bytes()).hexdigest()
S=Path("..")
t=Tokenizer.from_file(os.environ["TOKENIZER"])
def dec(a,b):
 c=m=0
 for i in range(3):
  c=int(a%10+b%10+c>=10);m|=c<<i;a,b=a//10,b//10
 return m
def pair(p):
 a,b=re.findall(r"\d \d \d",p)
 return int(a.replace(" ","")),int(b.replace(" ",""))
def flag(p,v):return p+"\nCarry cue: "+"AB"[v]
def verify(p0,p1,answer):
 x=t.encode(p0+"\nResult: "+answer,add_special_tokens=False).ids
 y=t.encode(p1+"\nResult: "+answer,add_special_tokens=False).ids
 assert len(x)==len(y) and x[-4:]==y[-4:] and len(x)<31
 assert sum(a!=b for a,b in zip(x,y,strict=True))<=1
raw_manifest={}
for split in ("train","validation"):
 p=S/f"reverse.{split}.jsonl"
 rows=list(map(json.loads,p.read_text().splitlines()))
 ids=defaultdict(list)
 for i,row in enumerate(rows):
  x,y=[m["content"] for m in row["messages"]]
  a,b=pair(x)
  assert int(y.replace(" ","")[::-1])==a+b
  ids[dec(a,b)].append(i)
 sham={}
 for m in range(8):
  pool=ids[m]; assert len(pool)%2==0
  Random(3847+m).shuffle(pool)
  sham.update({i:p%2 for p,i in enumerate(pool)})
 data=defaultdict(list)
 for i,row in enumerate(rows):
  x,y=[m["content"] for m in row["messages"]]
  a,b=pair(x); v=dec(a,b)&1
  p0,p1=flag(x,v),flag(x,sham[i])
  verify(p0,p1,y)
  for arm,prompt in (("cue",p0),("sham",p1)):
   data[arm].append(dict(row,messages=[dict(role="user",content=prompt),row["messages"][1]]))
 for arm,it in data.items():
  name=f"{arm}.{split}.jsonl";Path(name).write_text("".join(map(j,it)))
  raw_manifest[name]={"rows":len(it),"sha256":sha(name)}
panel=json.loads((S/"tens-control/panel.json").read_text())
for arm in ("cue","sham"):
 rows=[]
 for item in panel["items"]:
  p=item["prompt"].removesuffix("\nResult:")
  gid,c,z=item["id"].rsplit("-",2)
  b=int(c) if arm=="cue" else int(z)^(int(sha256(gid.encode()).hexdigest(),16)%2)
  assert int(c)==dec(*pair(p))&1
  rows.append(dict(item,prompt=flag(p,b)+"\nResult:"))
 name=f"{arm}.development.answers.json"
 save(name,dict(panel,name=f"tens-carry-{arm}",items=rows))
 raw_manifest[name]={"rows":len(rows),"sha256":sha(name)}
save("source.json",dict(raw_manifest=raw_manifest,training_labels_equal_per_item=True,prior_confirmation_scored=False))
print(Path("source.json").read_text())
PY
"$P" source.py
cmp source.json "$RECIPE/results/carry-bit-source.json"
klab() { "$P" -m klab "$@"; }
for arm in cue sham; do
  for s in 937 941; do
    cell="$D/$arm-$s"; mkdir -p "$cell"; export KLAB_WORK_DIR="$cell/state"
    klab config derive "$D/../reverse-$s/run.yaml" --set "name=\"mol-carrybit-$arm-$s\"" \
       --set "dataset.train_path=\"$D/$arm.train.jsonl\"" --set "dataset.validation_path=\"$D/$arm.validation.jsonl\"" \
       --set "dataset.cache_dir=\"$D/prepared\"" --set "logging.root_dir=\"$cell/runs\"" --output "$cell/run.yaml" >/dev/null
    klab config validate "$cell/run.yaml" --kind run > "$cell/validate.log"
    if [ "$s" = 937 ]; then
      klab data prepare "$cell/run.yaml" > "$cell/prepare.log" 2>&1
      tail -n1 "$cell/prepare.log" > "$cell/cache.txt"
    fi
  done
done
cat > native.py <<'PY'
from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer
import os,json,numpy as np
def h(f):return sha256(Path(f).read_bytes()).hexdigest()
tok=Tokenizer.from_file(os.environ["TOKENIZER"])
assert tok.token_to_id("<pad>")==0
records={}
results={}
for arm in ("cue","sham"):
    cache=Path(Path(f"{arm}-937/cache.txt").read_text().strip())
    results[arm]={}
    for k,n in (("train",10240),("validation",256)):
        p=cache/f"{k}.npy"; g=cache/f"{k}_supervision.npy"
        x=np.load(p);m=np.load(g)
        assert x.shape==m.shape==(n*32+1,) and m.sum()==n*5
        b=np.lib.stride_tricks.sliding_window_view(x,33)[::32]; a=np.lib.stride_tricks.sliding_window_view(m,33)[::32]
        for i,(row,mask,src) in enumerate(zip(b[:,:-1],a[:,:-1],Path(f"{arm}.{k}.jsonl").read_text().splitlines(),strict=True)):
            pr,y=[z["content"] for z in json.loads(src)["messages"]]
            tokens=tok.encode(pr+"\nResult: "+y,add_special_tokens=False).ids
            assert row[:len(tokens)].tolist()==tokens and row[len(tokens)]==3
            assert np.flatnonzero(mask).tolist()==list(range(len(tokens)-4,len(tokens)+1))
        records[arm,k]=(b,a)
        results[arm][k]={"tokens_sha256":h(p),"mask_sha256":h(g)}
for k in ("train","validation"):
    (b,m),(o,j)=(records[arm,k] for arm in ("cue","sham"))
    assert np.array_equal(m,j)
    assert np.array_equal(b[:,:-1]==0,o[:,:-1]==0)
    delta=b[:,:-1]!=o[:,:-1]
    assert np.max(delta.sum(axis=1))==1 and not np.any(delta&m[:,:-1].astype(bool))
    assert 0<int(delta.sum())<len(b)
    a0=b[:,:-1][m[:,:-1].astype(bool)].reshape(-1,5)
    a1=o[:,:-1][j[:,:-1].astype(bool)].reshape(-1,5)
    assert np.array_equal(a0[:,:4],a1[:,:4])
    assert np.array_equal(a0[:,4],a1[:,4])
Path("native.json").write_text(json.dumps({"records":results,"source_sha256":h("source.json"),"targets_update":320,"arm_change":"only source-derived or irrelevant cue differs; identical answer tokens"},sort_keys=True)+"\n")
print("NATIVE_OK",h("native.json"))
PY
"$P" native.py
cp "$D/../trace.py" trace.py
cat > work.sh <<'SH'
set -euo pipefail
cd "$D"
trap 'x=$?; printf "%s\n" "$x" > "$D/work.exit"' EXIT
status=0
idx=0
for arm in cue sham; do
  for s in 937 941; do
    (
      cell="$D/$arm-$s"; run="mol-carrybit-$arm-$s"
      export KLAB_WORK_DIR="$cell/state" ARITH_SEED="$s" ARITH_TRACE="$cell/observed.jsonl" ARITH_CACHE="$D/$arm-937/cache.txt"
      export ZE_AFFINITY_MASK="$idx"
      "$P" trace.py train "$cell/run.yaml" --require-prepared --run-id "$run" --runtime-profile "$PROFILE"
    ) > "$arm-$s/train.log" 2>&1 &
    pids="${pids-} $!"
    idx=$((idx+1))
  done
done
for pid in $pids; do wait "$pid" || status=$?; done
printf '%s\n' "$status" > "$D/training.exit"
test "$status" = 0
unset pids
for arm in cue sham; do
  for s in 937 941; do
    (
      cell="$D/$arm-$s"; run="mol-carrybit-$arm-$s"
      export KLAB_WORK_DIR="$cell/state"
      for step in 0 256 512 1024 1536 2048 3072 4096; do
        stem=$(printf 'step_%08d_gen_' "$step")
        set -- "$cell/runs/$run/checkpoints/$stem"*
        test "$#" = 1 && test -d "$1" || exit 77
        "$P" -m klab checkpoint verify "$1" --json > "$cell/$step.verify.json"
        "$P" -m klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu \
           --answers "$D/$arm.development.answers.json" > "$cell/$step.eval.json"
        echo "SCORED $arm $s $step"
      done
    ) > "$arm-$s/score.log" 2>&1 &
    pids="${pids-} $!"
  done
done
for pid in $pids; do wait "$pid" || status=$?; done
printf '%s\n' "$status" > "$D/scoring.exit"
exit "$status"
SH
bash work.sh
cat > readout.py <<'PY'
import json,hashlib,re
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
g=read("gate.json"); groups=read("../tens-control/groups.json")
assert len(groups)==80
assert len({x for ls in groups.values() for x in ls})==320
results={}
for arm in g["arms"]:
 spec=Path(f"{arm}.development.answers.json")
 gold={x["id"]:x["accepted"][0] for x in read(spec)["items"]}
 assert set(gold)=={x for ls in groups.values() for x in ls}
 for s in g["seeds"]:
  d=Path(f"{arm}-{s}"); run=f"mol-carrybit-{arm}-{s}"
  zero=list((d/"runs"/run/"checkpoints").glob("step_00000000_gen_*/weights-00001.safetensors"))
  assert len(zero)==1
  trace=[json.loads(l) for l in (d/"observed.jsonl").read_text().splitlines()]
  assert len(trace)==4096 and all(t[:2]==[i,320] for i,t in enumerate(trace,1))
  history=[]
  for n in g["steps"]:
   ep=d/f"{n}.eval.json";e=read(ep);a=e["answers"]
   assert read(d/f"{n}.verify.json")["valid"] and e["identity"]["run_id"]==run
   assert e["identity"]["step"]==n and e["identity"]["tokens_seen"]==320*n
   assert a["sha256"]==sha(spec)
   pred={}
   for i in a["items"]:
    k=i["id"];assert i["accepted"]==[gold[k]]
    p=i["normalized_answer"] or ""
    pred[k]=[p[j]==gold[k][j] for j in (0,2,4,6)] if re.fullmatch(r"[0-9](?: [0-9]){3}",p) else [False]*4
   assert set(pred)==set(gold)
   w=sum(all(pred[k][1] for k in keys) for keys in groups.values())
   summ=[sum(p[k] for p in pred.values()) for k in range(4)]
   history.append(dict(step=n,tens_strict_worlds=w,correct_digits_in_generation_order=summ,complete_sums=a["overall"]["correct"],eval_sha=sha(ep)))
  sustain=next((x["step"] for x,y in zip(history,history[1:]) if min(x["tens_strict_worlds"],y["tens_strict_worlds"])>=72),None)
  results[d.name]=dict(start_sha=sha(zero[0]),trace_sha=sha(d/"observed.jsonl"),arm=arm,seed=s,first_sustained=sustain,
     retained=history[-1]["tens_strict_worlds"]>=72,history=history)
by_seed={}
for s in g["seeds"]:
 cue,sham=[results[f"{a}-{s}"] for a in ("cue","sham")]
 assert cue["start_sha"]==sham["start_sha"]
 ca,sh=cue["first_sustained"],sham["first_sustained"]
 delta=sum(cue["history"][-1]["correct_digits_in_generation_order"][i]-sham["history"][-1]["correct_digits_in_generation_order"][i] for i in (0,2,3))
 by_seed[s]=dict(cue_first_sustained=ca,sham_first_sustained=sh,cue_retained=cue["retained"],sham_retained=sham["retained"],non_tens_digit_count_delta=delta,
    clear_lead=ca is not None and (sh is None or ca<sh) and cue["retained"] and delta/960>=-0.02)
out=dict(gate_sha=sha("gate.json"),source_sha=sha("source.json"),native_sha=sha("native.json"),results=results,matched=by_seed,both_qualified_lead=all(z["clear_lead"] for z in by_seed.values()))
Path("result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
print(sha("result.json"))
for k,v in results.items(): print(k,v["first_sustained"],[(x["step"],x["tens_strict_worlds"],x["complete_sums"]) for x in v["history"]])
print(by_seed)
PY
test "$(cat work.exit)" = 0
python3 readout.py
~~~

Use verified free cards, or run separate cells sequentially on fewer cards.
The optimizer observer only verifies the data the trainer is about to use.
The measured native audit SHA-256 is
`bb6c957a6525cc1776172b330a7db362bd9cedadb4eb780a116c5175d1ce60d6`.
The unpacked data source and gate use exact hashes. On independent runs
compare scientific outcomes, not timestamp-bearing evaluator JSON bytes.

## Source check independent of any model

The carry-in bit is `((a % 10) + (b % 10)) // 10`. With the operands'
tens digits fixed, adding that carry and reducing mod 10 gives the
tens digit. Check the actual units formula against total-sum arithmetic:

~~~python
counts = [[0] * 10 for _ in range(2)]
for a in range(100, 1000):
    for b in range(100, 1000):
        carry = ((a % 10) + (b % 10)) // 10
        reference = (a + b) // 10 - a // 10 - b // 10
        tens = (a // 10 % 10 + b // 10 % 10 + carry) % 10
        assert carry == reference
        assert tens == (a + b) // 10 % 10
        counts[carry][tens] += 1
assert counts == [[44550] * 10, [36450] * 10]
~~~

On this declared domain, the bit alone cannot predict the tens digit
above 10% when ordered operand pairs are uniform. That is an exact source
property, not a claim about the sampled data or about a model. The packing
receipt verifies the emitted slot, mask and target jointly. Model scoring
checks the trained consumer. A new checkpoint does not require repeating
the exhaustive proof if source and tokenizer are unchanged.

## Optional frozen cue-use intervention

In the prepared `$D/carry-bit` scratch, change only the cue token on the
development panel. Do not score confirmation. The gold arithmetic remains
unchanged; use the separate directional tally below.

~~~sh
mkdir -p swap-readout
"$P" - <<'PY'
import json,re
from pathlib import Path
def write(p,x):Path(p).write_text(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n")
for arm in ("cue","sham"):
 a=json.loads(Path(f"{arm}.development.answers.json").read_text())
 for row in a["items"]:
  prompt,n=re.subn(r"(?<=Carry cue: )[AB](?=\nResult:$)",lambda m:"B" if m[0]=="A" else "A",row["prompt"])
  assert n==1 and len(prompt)==len(row["prompt"])
  row["prompt"]=prompt
 write(f"{arm}.swapped.answers.json",dict(a,name=f"{arm}-development-cue-swap"))
PY
for arm in cue sham; do
  for s in 937 941; do
    c="$PWD/$arm-$s"; run="mol-carrybit-$arm-$s"; export KLAB_WORK_DIR="$c/state"
    set -- "$c/runs/$run/checkpoints/"step_00004096_gen_*
    test "$#" = 1 && test -d "$1"
    "$P" -m klab eval "$run" --runs-dir "$c/runs" --checkpoint "$1" --backend cpu \
      --answers "$PWD/$arm.swapped.answers.json" > "swap-readout/$arm-$s.eval.json"
  done
done
"$P" - <<'PY'
from collections import Counter
from pathlib import Path
import hashlib,json,re
def read(p):return json.loads(Path(p).read_text())
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digit(x):
 p=x["normalized_answer"] or ""
 return int(p[2]) if re.fullmatch(r"[0-9](?: [0-9]){3}",p) else None
out={}
for arm in ("cue","sham"):
 spec=f"{arm}.swapped.answers.json"; base=f"{arm}.development.answers.json"
 for s in (937,941):
  item=f"{arm}-{s}"; after=f"swap-readout/{item}.eval.json"; before=f"{item}/4096.eval.json"
  a,b=read(before),read(after)
  assert a["identity"]["checkpoint_sha256"]==b["identity"]["checkpoint_sha256"]
  assert a["answers"]["sha256"]==h(base) and b["answers"]["sha256"]==h(spec)
  qa={x["id"]:x for x in a["answers"]["items"]}
  qb={x["id"]:x for x in b["answers"]["items"]}
  assert len(qa)==320 and set(qa)==set(qb)
  cc=Counter()
  for k,x in qa.items():
   y=qb[k]
   assert x["accepted"]==y["accepted"] and x["prompt_tokens"]==y["prompt_tokens"]
   c=int(k.split("-")[-2]); gold=int(x["accepted"][0][2])
   if digit(x)!=gold:continue
   curr=digit(y)
   remote=(gold+1-2*c)%10
   cc["baseline_tens_exact"]+=1
   if curr==remote:cc["followed_inverted_carry"]+=1
   elif curr==gold:cc["kept_arithmetic_tens"]+=1
   else:cc["other_output"]+=1
  out[item]=dict(counts=cc,eval_sha_after=h(after),eval_sha_before=h(before))
Path("swap-readout/result.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
print(json.dumps(out,sort_keys=True))
PY
~~~

## Whole-output counterfactual from the same saved files

Run in the same `carry-bit` directory after the preceding frozen swap.
This compares existing predictions; it makes no new inference calls.

~~~sh
python3 - <<'PY'
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,re
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def val(x):
    s=x or ""
    return int(s[::-1].replace(" ","")) if re.fullmatch(r"[0-9](?: [0-9]){3}",s) else None
out={}
for arm in ("cue","sham"):
    ps=f"{arm}.development.answers.json"; qs=f"{arm}.swapped.answers.json"
    q={i["id"]:i for i in read(ps)["items"]}
    qalt={i["id"]:i for i in read(qs)["items"]}
    assert len(q)==320
    def sources(k):
        i=q[k]
        assert i["accepted"]==qalt[k]["accepted"] and i["prompt"]!=qalt[k]["prompt"]
        assert re.sub(r"(?<=Carry cue: )[AB](?=\nResult:$)",lambda m:"B" if m[0]=="A" else "A",i["prompt"])==qalt[k]["prompt"]
        a,b=(int(t.replace(" ","")) for t in re.findall(r"[0-9] [0-9] [0-9]",i["prompt"]))
        gold=val(i["accepted"][0]); assert gold==a+b
        c=int(k.split("-")[-2]); assert c==(a%10+b%10)//10
        alt=gold+10*(1-2*c)
        old_tens=gold//10%10
        local=gold+10*((old_tens+1-2*c)%10-old_tens)
        return c,gold,alt,local
    assert sum(alt!=tens for c,gold,alt,tens in map(sources,q))==32
    for s in (937,941):
        before=f"{arm}-{s}/4096.eval.json"; after=f"swap-readout/{arm}-{s}.eval.json"
        x0,x1=read(before),read(after)
        assert x0["answers"]["sha256"]==sha(ps) and x1["answers"]["sha256"]==sha(qs)
        assert x0["identity"]["checkpoint_sha256"]==x1["identity"]["checkpoint_sha256"]
        a0,a1=({x["id"]:x for x in r["answers"]["items"]} for r in (x0,x1))
        assert set(a0)==set(q)==set(a1)
        ctr=defaultdict(Counter)
        for k in q:
            i,j=a0[k],a1[k]
            assert i["prompt_tokens"]==j["prompt_tokens"]
            assert i["accepted"]==j["accepted"]==q[k]["accepted"]
            c,gold,alt,local=sources(k)
            if not i["correct"]:continue
            assert val(i["normalized_answer"])==gold
            p=val(j["normalized_answer"])
            label="both" if p==alt==local else "propagated" if p==alt else "local_only" if p==local else "unchanged" if p==gold else "malformed" if p is None else "other"
            metrics=["scope_n"]
            if p is not None:
                if p%10==gold%10:metrics.append("units_unchanged")
                if (p//10)%10==(alt//10)%10:metrics.append("tens_as_if_injected")
                if p//100==alt//100:metrics.append("upper_block_coherent")
                if p//100!=gold//100:metrics.append("upper_block_changed")
            for tag in ("boundary" if alt!=local else "nonboundary",f'{"boundary" if alt!=local else "nonboundary"}_{c}_to_{1-c}',"all"):
                ctr[tag][label]+=1
                ctr[tag].update(metrics)
        out[f"{arm}-{s}"]={"counts":ctr,"native_eval_sha_before":sha(before),"native_eval_sha_after":sha(after)}
print(json.dumps(out,sort_keys=True,indent=2))
PY
~~~
