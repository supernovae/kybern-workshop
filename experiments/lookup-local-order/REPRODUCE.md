# Replay the local batch-order test

Use Model Lab commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe, a pinned
B70 runtime profile PROFILE, its Python K, and two unused physical B70
indices GPU0 and GPU1. The original run used 0 and 2. Keep the profile's
logical device index 0 with ZE_AFFINITY_MASK applied. Set all paths to
absolute paths. B is the original lookup bridge working directory; D
is empty scratch; CAL is the committed
[early-choice calibration directory](../lookup-order-confirmation/assets/early-choice/)
with answers.json, pairs.json and contract.json.

If the B70 bridge is not retained, follow the source rebuild and
start-103 donor section of [the lookup recipe](../lookup-order-confirmation/REPRODUCE.md).
Generate the one donor, the inputs, and the prepared arrays. In the
working copy B, derive xpu-113.yaml and xpu-127.yaml from run.yaml,
setting seed 113 or 127 and runtime.backend to "xpu". Run on B70 with
the same start-103 donor via --promote, retaining the original full
4,096-update schedule, then verify each step-512 checkpoint. Do not
change training.max_steps to 512: that changes the learning-rate
schedule leading to the parent. The observer below reproduces the
required source batch ledger if used during those two bridge runs:
set MOL_BATCH_TRACE to work/audit/b70-103-113.ndjson or
work/audit/b70-103-127.ndjson and invoke observe.py train with run IDs
b70-103-113 and b70-103-127, --require-prepared, and --runtime-profile
"$PROFILE". B should therefore contain xpu-113.yaml, the original
work/inputs files and work/runs and work/audit. Existing valid parents
do not need to be rerun.

~~~sh
set -euo pipefail
: "${B:?}" "${D:?}" "${CAL:?}" "${K:?}" "${PROFILE:?}" "${GPU0:?}" "${GPU1:?}"
test "$GPU0" != "$GPU1"
export B K PROFILE GPU0 GPU1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$D"
cd "$D"
cp "$CAL"/{answers,pairs,contract}.json .
cat > prepare.py <<'ABBA_EOF'
from hashlib import sha256
from pathlib import Path
import json, os
from klab.data.packing import epoch_order
from tokenizers import Tokenizer
b=Path(os.environ["B"])
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def r(p): return json.loads(Path(p).read_text())
def put(p,x): Path(p).write_text(json.dumps(x,sort_keys=True)+"\n")
seq=(b/"work/inputs/train.jsonl").read_bytes().splitlines(keepends=True)
assert len(seq)==65536
ordered=epoch_order(len(seq),113,0).tolist()
a=[seq[i] for i in ordered[512*32:513*32]]; z=[seq[i] for i in ordered[513*32:514*32]]
assert len(set(a+z))==64
perm=epoch_order(64,113,0).tolist()
val=(b/"work/inputs/validation.jsonl").read_bytes().splitlines(keepends=True)
assert len(val)>=64
Path("validation.jsonl").write_bytes(b"".join(val[:64]))
for name,batches in (("ab",a+z),("ba",z+a)):
    raw=[b""]*64
    for j,i in enumerate(perm): raw[i]=batches[j]
    assert [raw[i] for i in perm]==batches
    Path(name+".jsonl").write_bytes(b"".join(raw))
audit=[json.loads(l) for l in (b/"work/audit/b70-103-113.ndjson").read_text().splitlines()]
assert [x[0] for x in audit[512:514]]==[513,514]
assert {x[1] for x in audit[512:514]}=={192}
p=r("contract.json")
assert h("answers.json")==p["calibration_answer_sha256"] and h("pairs.json")==p["calibration_pairs_sha256"]
ans={x["id"]:x for x in r("answers.json")["items"]}
tok=Tokenizer.from_file(str(b/"assets/tokenizer.json")); items=[]; tasks={}
for g in r("pairs.json"):
    m=g["members"]; assert len(m)==2
    for j,k in enumerate(m):
        q=ans[k]; right=q["accepted"][0]; wrong=ans[m[1-j]]["accepted"][0]
        assert right!=wrong and right in q["prompt"] and wrong in q["prompt"]
        prefix=q["prompt"]
        ids=tok.encode(prefix,add_special_tokens=False).ids
        parts=[tok.encode(prefix+" "+answer,add_special_tokens=False).ids for answer in (right,wrong)]
        assert all(segment[:len(ids)]==ids for segment in parts) and len(parts[0])==len(parts[1])
        items.append(dict(id=k,prefix=prefix,answer=right,candidates=[right,wrong],category=g["task"]))
        tasks[k]=g["task"]
assert len(items)==len(tasks)==128
put("calibration.ranking.json",dict(schema_version=1,name="abba-lookup-margin",items=items))
put("protocol.json",dict(seeds_control="two histories from common initialization, not independent seeds",
    parents=["b70-103-113","b70-103-127"],parent_step=512,parent_optimizer="new AdamW in all arms; historical moments not imported",
    native_lrs=[0.001,0.001],unordered_targets=384,order_113_original_batch_numbers=[513,514],expected=[x[2] for x in audit[512:514]],
    first_pass="Compare AB versus BA mean correct-minus-foil margin in each history to AB replay; require >=1e-5 nats/score-token and >=10x replay discrepancy in both, with both original parents and each child verified. Report sign and exact pair scores separately. Two-update effect does not imply later learning.",
    hashes={f:h(f) for f in ("ab.jsonl","ba.jsonl","validation.jsonl","calibration.ranking.json","answers.json","pairs.json","contract.json")}))
ABBA_EOF
cat > observe.py <<'ABBA_EOF'
"""Observe accepted batch bytes at the native optimizer boundary; never change an update."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from klab.engines.pytorch import PyTorchEngine
from klab.cli.entry import main

train = PyTorchEngine.train_update
path=Path(os.environ["MOL_BATCH_TRACE"])
with path.open("x",encoding="utf-8") as audit:
    def audited(self, microbatches, step, valid_targets):
        assert len(microbatches)==1
        mb=microbatches[0]
        assert mb.inputs.shape==mb.targets.shape==(32,64)
        assert mb.loss_weights is None and mb.decision_targets is None
        assert mb.position_mask is not None
        digest=hashlib.sha256()
        for array,dtype in [(mb.inputs,"<i8"),(mb.targets,"<i8"),(mb.position_mask,"u1")]:
            digest.update(np.ascontiguousarray(array,dtype=dtype).tobytes())
        result=train(self,microbatches,step,valid_targets)
        if result.outcome=="APPLIED":
            assert valid_targets==result.committed_targets==192
            audit.write(json.dumps([step,valid_targets,digest.hexdigest()])+"\n")
        return result
    PyTorchEngine.train_update=audited
    try:
        main()
    finally:
        PyTorchEngine.train_update=train
ABBA_EOF
cat > launch.sh <<'ABBA_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
if pgrep -af '[k]lab (train|stage)|[t]orchrun|[t]ensorfold' > owners.txt || fuser -s /dev/dri/renderD*; then
 echo "GPU resources may be busy"; exit 11
fi
date -u +%FT%TZ > START
pids=()
for history in 113 127; do
 (
  set -euo pipefail
  if [ "$history" = 113 ]; then export ZE_AFFINITY_MASK="$GPU0"; else export ZE_AFFINITY_MASK="$GPU1"; fi
  base_run="b70-103-$history"
  set -- "$B/work/runs/$base_run/checkpoints/step_00000512_gen_"*
  test "$#" = 1 && test -d "$1"
  parent="$1"
  export KLAB_WORK_DIR="$PWD/lab-$history"
  "$K" -m klab checkpoint verify "$parent" --json > "$history.parent.verify.json"
  for cell in ab ba ab-replay; do
   arm=${cell%-replay}
   d="$PWD/$history-$cell"
   run="mol-local-abba-$history-$cell"
   mkdir "$d"
   "$K" -m klab config derive "$arm.yaml" --set "logging.root_dir=\"$d/runs\"" \
     --set "training.parent_checkpoint=\"$parent\"" --output "$d/run.yaml" > "$d/derive.log"
   MOL_BATCH_TRACE="$d/batches.ndjson" "$K" observe.py train "$d/run.yaml" \
     --require-prepared --run-id "$run" --runtime-profile "$PROFILE" > "$d/train.log" 2>&1
   for i in 0 1 2; do
    step=$(printf 'step_%08d_gen_' "$i")
    set -- "$d/runs/$run/checkpoints/$step"*
    test "$#" = 1 && test -d "$1"
    "$K" -m klab checkpoint verify "$1" --json > "$d/step-$i.verify.json"
    if [ "$i" = 0 ]; then
      cmp "$parent/weights-00001.safetensors" "$1/weights-00001.safetensors"
      if [ "$cell" != ab ]; then continue; fi
    fi
    if [ "$i" = 1 ]; then continue; fi
    "$K" -m klab eval "$run" --runs-dir "$d/runs" --checkpoint "$1" --backend cpu \
      --ranking "$PWD/calibration.ranking.json" > "$d/step-$i.ranking.json" 2> "$d/step-$i.ranking.log"
    "$K" -m klab eval "$run" --runs-dir "$d/runs" --checkpoint "$1" --backend cpu \
      --answers "$PWD/answers.json" > "$d/step-$i.exact.json" 2> "$d/step-$i.exact.log"
   done
  done
 ) > "$history.work.log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
ABBA_EOF
cat > score.py <<'ABBA_EOF'
from pathlib import Path
from hashlib import sha256
from statistics import mean
import json,torch
def rd(p): return json.loads(Path(p).read_text())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
p=rd("protocol.json")
assert all(h(f)==d for f,d in p["hashes"].items())
groups=rd("pairs.json")
ranks=rd("calibration.ranking.json"); truth={x["id"]:x for x in ranks["items"]}
assert len(groups)==64 and set(truth)=={j for g in groups for j in g["members"]}
root={"protocol_sha256":h("protocol.json"),"cells":{}}
for hist in (113,127):
    pv=rd(f"{hist}.parent.verify.json")
    assert pv["valid"]
    pw=next(x["sha256"] for x in pv["files"] if x["name"].endswith(".safetensors"))
    margins={}; paircounts={}; evidence={}; weights={}
    for cell in ("ab","ba","ab-replay"):
        d=Path(f"{hist}-{cell}"); run=f"mol-local-abba-{hist}-{cell}"
        trace=[json.loads(l) for l in (d/"batches.ndjson").read_text().splitlines()]
        assert trace==[[i+1,192,p["expected"][i if cell!="ba" else 1-i]] for i in range(2)]
        wt={}; fingerprints={}; slot_counts=[]
        for step in (0,1,2):
            f=d/f"step-{step}.verify.json"; v=rd(f)
            assert v["valid"] and v["resume_level"]=="full"
            hashes={q["name"]:q["sha256"] for q in v["files"]}
            wt[step]=hashes["weights-00001.safetensors"]
            cp,=(d/"runs"/run/"checkpoints").glob(f"step_{step:08d}_gen_*")
            state=cp/"training_state.pt"
            assert h(state)==hashes[state.name]
            o=torch.load(state,map_location="cpu",weights_only=False)
            assert o["step"]==step and o["tokens_seen"]==step*192
            params=o["optimizer"]
            assert all(g["lr"]==0.001 for g in params["param_groups"])
            slot_counts.append(len(params["state"]))
            assert not step or all(float(row["step"])==step for row in params["state"].values())
            fingerprints[str(f)]=h(f)
        assert slot_counts==[0,47,47] and wt[0]==pw
        weights[cell]=wt[2]
        for step in ([0,2] if cell=="ab" else [2]):
            key=cell if step else "parent"
            f=d/f"step-{step}.ranking.json"; t=d/f"step-{step}.exact.json"
            rr=rd(f); ee=rd(t)
            a0,b0=rr["identity"],ee["identity"]
            assert {k:v for k,v in a0.items() if k not in ("training_state_hashed","run_data_hashed")}=={k:v for k,v in b0.items() if k not in ("training_state_hashed","run_data_hashed")}
            assert a0["training_state_hashed"] and a0["run_data_hashed"]
            ident=rr["identity"]
            assert ident["run_id"]==run and ident["step"]==step and ident["tokens_seen"]==step*192
            assert ident["runtime"]["backend"]=="cpu" and ident["training_runtime"]["backend"]=="xpu"
            assert rr["ranking"]["sha256"]==h("calibration.ranking.json") and ee["answers"]["sha256"]==h("answers.json")
            r={x["id"]:x for x in rr["ranking"]["items"]}; a={x["id"]:x for x in ee["answers"]["items"]}
            assert set(r)==set(a)==set(truth) and len(a)==128
            m={}
            for j,z in truth.items():
                x=r[j]; sc=x["scores"]; yes,no=z["candidates"]
                assert x["answer"]==yes==a[j]["accepted"][0] and set(sc)=={yes,no}
                m[j]=sc[yes]-sc[no]
            margins[key]=m
            paircounts[key]=sum(all(a[j]["correct"] for j in g["members"]) for g in groups)
            fingerprints[str(f)]=h(f); fingerprints[str(t)]=h(t)
        evidence[cell]={"fingerprints":fingerprints,"batch_trace":trace,"weight_sha256":wt,"optimizer_slots":slot_counts}
    z={k:mean(v.values()) for k,v in margins.items()}
    delta=z["ab"]-z["ba"]; floor=abs(z["ab"]-z["ab-replay"])
    maxdiff=max(abs(margins["ab"][j]-margins["ab-replay"][j]) for j in truth)
    subsets={}
    for task in sorted({v["category"] for v in truth.values()}):
        ids=[j for j,v in truth.items() if v["category"]==task]
        subsets[task]=dict(mean_delta=mean(margins["ab"][j]-margins["ba"][j] for j in ids),items=len(ids))
    root["cells"][str(hist)]=dict(mean_margin=z,exact_pairs=paircounts,ab_minus_ba=delta,ab_replay_discrepancy=floor,
        max_item_replay_difference=maxdiff,passed=abs(delta)>=max(1e-5,10*floor),replay_weight_match=weights["ab"]==weights["ab-replay"],
        sign_flips=sum((margins["ab"][j]>0)!=(margins["ba"][j]>0) for j in truth),by_task=subsets,receipts=evidence)
    print(hist,root["cells"][str(hist)]["passed"],delta,floor,paircounts,subsets)
root["both_passed"]=all(x["passed"] for x in root["cells"].values())
Path("result.json").write_text(json.dumps(root,indent=2,sort_keys=True)+"\n")
ABBA_EOF
cat > frozen.py <<'ABBA_EOF'
from hashlib import sha256
from pathlib import Path
import json,math,torch
from safetensors.torch import load_file
from klab.evaluation.inference import load_run
from klab.evaluation.rankings import read_ranking,score_ranking
from statistics import mean
def margins(r):
    return {j["id"]:j["scores"][j["answer"]]-next(v for k,v in j["scores"].items() if k!=j["answer"]) for j in r["items"]}
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(Path(p).read_text())
out={"scope":"Offline optimizer-only counterfactual, using each native first-step moment to reconstruct post-clip gradients. No training or functional claim from weight error.","source_result_sha256":h("result.json"),"histories":{}}
for hist in (113,127):
    parts={}
    for name in ("ab","ba"):
      d=Path(f"{hist}-{name}")
      for i in (0,1,2):
        ver=rd(d/f"step-{i}.verify.json"); assert ver["valid"]
        cp,=(d/"runs"/f"mol-local-abba-{hist}-{name}"/"checkpoints").glob(f"step_{i:08d}_gen_*")
        proof={r["name"]:r["sha256"] for r in ver["files"]}
        wf=cp/"weights-00001.safetensors"; of=cp/"training_state.pt"
        assert h(wf)==proof[wf.name] and h(of)==proof[of.name]
        parts[name,i]=(load_file(str(wf)),torch.load(of,map_location="cpu",weights_only=False))
    base,s0=parts["ab",0]
    a,sA=parts["ab",1]; b,sB=parts["ba",1]
    ab, _=parts["ab",2]; ba, _=parts["ba",2]
    assert all(torch.equal(x,parts["ba",0][0][n]) for n,x in base.items())
    actual_sq=approx_sq=dot=first_diff=first_move=variance_resid=variance_meas=0.
    npar=0; predicted={"ab":{},"ba":{}}
    def sumsq(z): return float(z.double().square().sum())
    def update(w,m,v,lr,wd,betas,eps,i):
        u,vv=betas
        return w.mul(1-lr*wd).addcdiv(m,v.sqrt().div(math.sqrt(1-vv**i)).add(eps),value=-lr/(1-u**i))
    for grp in s0["optimizer"]["param_groups"]:
      lr=grp["lr"]; wd=grp["weight_decay"]; eps=grp["eps"]; betas=grp["betas"]; u,v=betas
      assert lr==0.001
      for j in grp["params"]:
        n=s0["optimizer_parameter_names"][j]
        w=base[n]
        x=sA["optimizer"]["state"][j]; y=sB["optimizer"]["state"][j]
        mA=x["exp_avg"]; mB=y["exp_avg"]; vA=x["exp_avg_sq"]; vB=y["exp_avg_sq"]
        gA=mA/(1-u); gB=mB/(1-u)
        variance_resid+=sumsq(vA-(1-v)*gA.square())+sumsq(vB-(1-v)*gB.square())
        variance_meas+=sumsq(vA)+sumsq(vB)
        wA=update(w,mA,vA,lr,wd,betas,eps,1)
        wB=update(w,mB,vB,lr,wd,betas,eps,1)
        first_diff+=sumsq(wA-a[n])+sumsq(wB-b[n])
        first_move+=sumsq(w-a[n])+sumsq(w-b[n])
        wab=update(wA,u*mA+(1-u)*gB,v*vA+(1-v)*gB.square(),lr,wd,betas,eps,2)
        wba=update(wB,u*mB+(1-u)*gA,v*vB+(1-v)*gA.square(),lr,wd,betas,eps,2)
        predicted["ab"][n]=wab; predicted["ba"][n]=wba
        dx=ab[n].double()-ba[n].double()
        df=wab.double()-wba.double()
        actual_sq+=sumsq(dx); approx_sq+=sumsq(df); dot+=float((dx*df).sum())
        npar+=dx.numel()
    assert npar>4_000_000
    o=dict(num_parameters=npar,native_weight_delta_l2=math.sqrt(actual_sq),frozen_weight_delta_l2=math.sqrt(approx_sq),
      frozen_to_native_delta_cos=dot/math.sqrt(actual_sq*approx_sq),
      frozen_residual_rel_l2=math.sqrt(max(0.,actual_sq+approx_sq-2*dot)/actual_sq),
      first_step_formula_rel_l2=math.sqrt(first_diff/first_move),moment_consistency_rel_l2=math.sqrt(variance_resid/variance_meas))
    run=f"mol-local-abba-{hist}-ab"
    d=Path(f"{hist}-ab"); root=d/"runs"
    cp,=(root/run/"checkpoints").glob("step_00000000_gen_*")
    loaded=load_run(run,root,str(cp.resolve()),"cpu")
    panel=read_ranking(Path("calibration.ranking.json"))
    original=margins(rd(d/"step-0.ranking.json")["ranking"])
    measured=margins(score_ranking(loaded,*panel)["ranking"])
    assert original.keys()==measured.keys()
    o["native_parent_max_margin_error"]=max(abs(original[j]-measured[j]) for j in original)
    assert o["native_parent_max_margin_error"]<=1e-8
    m={}
    pm=dict(loaded.model.named_parameters())
    assert set(predicted["ab"])==set(pm)
    for name in ("ab","ba"):
      with torch.no_grad():
        for k,t in predicted[name].items(): pm[k].copy_(t)
      m[name]=margins(score_ranking(loaded,*panel)["ranking"])
    o["frozen_margin_ab"]=mean(m["ab"].values())
    o["frozen_margin_ba"]=mean(m["ba"].values())
    o["frozen_margin_ab_minus_ba"]=mean(m["ab"][j]-m["ba"][j] for j in m["ab"])
    o["frozen_sign_and_size_not_native_measurement"]=True
    out["histories"][str(hist)]=o
    print(hist,o)
Path("frozen-result.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
ABBA_EOF

"$K" prepare.py
for arm in ab ba; do
 "$K" -m klab config derive "$B/xpu-113.yaml" --set 'name="mol-local-abba"' \
  --set "dataset.cache_dir=\"$PWD/prepared\"" --set "dataset.train_path=\"$PWD/$arm.jsonl\"" \
  --set "dataset.validation_path=\"$PWD/validation.jsonl\"" \
  --set dataset.train_max_documents=64 --set dataset.validation_max_documents=64 \
  --set dataset.train_max_tokens=4097 --set dataset.validation_max_tokens=4097 \
  --set training.max_steps=2 --set optimizer.peak=0.001 --set optimizer.floor=0.001 \
  --set optimizer.warmup_steps=0 --set evaluation.every_steps=2 --set checkpoint.every_steps=1 \
  --set logging.every_steps=1 --output "$arm.yaml" >"$arm.derive.log"
 KLAB_WORK_DIR="$PWD/prep-lab" "$K" -m klab data prepare "$arm.yaml" --cold-verify >"$arm.prep.log" 2>&1
done
"$K" - <<'PYTHON_EOF'
from pathlib import Path
import json,numpy as np,hashlib
from klab.data.packing import TokenBlockDataset,epoch_order
p=json.loads(Path("protocol.json").read_text())
for arm in ("ab","ba"):
    d=Path(Path(f"{arm}.prep.log").read_text().splitlines()[-1])
    ds=TokenBlockDataset(np.load(d/"train.npy"),64,supervision=np.load(d/"train_supervision.npy"))
    assert len(ds)==64
    ids=epoch_order(64,113,0).tolist()
    obs=[]
    for j in range(0,64,32):
        v=[ds.numpy_microblock(i) for i in ids[j:j+32]]
        x=np.stack([t[0] for t in v]).astype("<i8")
        y=np.stack([t[1] for t in v]).astype("<i8")
        assert np.count_nonzero(y!=-100)==192
        obs.append(hashlib.sha256(x.tobytes()+y.tobytes()+(x!=0).astype("u1").tobytes()).hexdigest())
    assert obs==p["expected"][::1 if arm=="ab" else -1]
PYTHON_EOF

# Stop here if only reproducing source and packed inputs.
bash launch.sh
test "$(cat EXIT)" = 0
"$K" score.py
"$K" frozen.py
~~~

Compare protocol.json and the two compact summaries to the repository
receipts. The frozen-gradient readout loads only the verified local
checkpoint states, computes counterfactual weights in RAM, and passes
the original and both counterfactual models through the native CPU
ranking function. Its hypothetical parameters are not saved as
trained checkpoints. Relocated runs may change receipt metadata and
therefore receipt hashes; check the pinned input/batch digests,
checkpoint weights, named metrics, and interpretation separately.
