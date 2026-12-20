"""Bounded paired NASA feedback pilot, using a native Model Lab checkpoint."""
import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import time

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def panels(root):
    from audit_nasa_ps import key, split
    from build_nasa_assay import read, reconcile, oracle
    from build_nasa_coverage_contrast import PREFIX
    fp, ip = (root/x for x in ("nasa-ps.csv","nasa-ps-identities.csv"))
    if sha(fp) != "3a6a43f420210ea0190be305a22cded11ba9ed259f8053b932bbca2e33c06dae" or sha(ip) != "83fd0366d528e88f44fede874cf5bddfe0441ed3432c3629db3a0fa6388c6c5d":
        raise ValueError("source digest mismatch")
    facts = read(fp)
    canonical = reconcile(facts, read(ip))
    by = defaultdict(list)
    for r in facts:
        h=canonical[key(r["hostname"])]
        if split(h) in {"seed","development"} and len(r["disc_year"])==4 and r["disc_year"].isdigit():
            by[h].append((r["pl_name"],r["disc_year"]))
    make = {"seed":[],"development":[]}
    for h, rr in sorted(by.items()):
        if len(rr)<3:
            continue
        rr=sorted(rr)
        pair=next(((a,b) for a,b in itertools.combinations(rr,2) if a[1]!=b[1]),None)
        if pair is not None:
            c=next(x for x in rr if x not in pair)
            make[split(h)].append((h,*pair,c))
    pool={}
    for split_name, size in (("seed",64),("development",20)):
        source=make[split_name]
        random.Random(441).shuffle(source)
        if len(source)<size:
            raise ValueError(f"{split_name} only has {len(source)} eligible groups")
        out=[]
        for j,(h,a,b,c) in enumerate(source[:size]):
            for order,pair in enumerate(((a,b),(b,a))):
                for k,q in enumerate((a,b,c)):
                    rows="\n".join(f"{lab} {json.dumps(row[0],ensure_ascii=False)} {row[1]}" for lab,row in zip("AB",pair))
                    user=f"{PREFIX}\nPlanet: {json.dumps(q[0],ensure_ascii=False)}\n{rows}"
                    expected=(f'{"AB"[pair.index(q)]} | {q[1]}' if q in pair else "unknown")
                    if oracle(user)!=expected:
                        raise ValueError((h,q))
                    out.append(dict(id=f"{j}-{order}-{k}",host=h,expected=expected,
                                    prompt="User: "+user+"\n\nAssistant:",slot=("A","B","unknown").index(expected.split()[0])))
        pool[split_name]=out
    assert not set(r["host"] for r in pool["seed"]) & set(r["host"] for r in pool["development"])
    return pool

def stats(rows, pred):
    groups=defaultdict(list)
    sub=Counter()
    for r,p in zip(rows,pred,strict=True):
        hit=(p==r["slot"])
        groups[r["host"]].append(hit)
        if r["slot"]==2:
            sub["absent_total"]+=1
            sub["exact_abstain"]+=int(hit)
        else:
            sub["supported_total"]+=1
            sub["supported_correct"]+=int(hit)
    return dict(correct=sum(sum(g) for g in groups.values()), n=len(rows),
        full=sum(all(g) for g in groups.values()), groups=len(groups),
        supported_groups=sum(all(hit for j,hit in enumerate(g) if j%3!=2) for g in groups.values()),
        histogram=dict(Counter(pred)),**sub)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--tag",default="coverage-v1-67-sibling")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    root=Path.cwd()
    pool=panels(root)
    expected=[r["slot"] for r in pool["development"]]
    if a.preflight:
        print({k:len(v) for k,v in pool.items()},stats(pool["development"],expected))
        return
    out=a.output
    out.mkdir()
    dump(out/"panels.json",pool)
    from klab.device_visibility import confine
    confine("xpu",0)
    import torch
    from torch.nn import functional as F
    from safetensors.torch import save_file
    from klab.config.models import RunConfig
    from klab.runtime_profile import authorize_profile,load_runtime_profile
    from klab.evaluation.inference import load_run
    from klab.evaluation.answers import read_answers,score_answers
    torch.set_num_threads(4)
    torch.manual_seed(2137)
    d=root/"coverage-v1"
    runs=d/"runs"
    stored=RunConfig.model_validate_json((runs/a.tag/"resolved_config.yaml").read_text())
    cfg=stored.model_copy(update={"runtime":stored.runtime.model_copy(update={"backend":"xpu","precision":"fp32","device_index":0})})
    profile=authorize_profile(load_runtime_profile(d/"profile-0.yaml"),cfg)
    (ckpt,)=sorted((runs/a.tag/"checkpoints").glob("step_00000800_gen_*"))
    def load():
        return load_run(a.tag,runs,str(ckpt),"xpu",authorization=profile,hash_training_state=False,hash_run_data=False)
    base=load()
    device=base.device
    def ids(text):
        return base.tokenizer.encode(text,add_special_tokens=False).ids
    options=[ids("Assistant:"+c)[-1] for c in (" A"," B"," unknown")]
    assert len(set(options))==3
    def tensor(rows):
        v=[ids(x["prompt"]) for x in rows]
        for r,i in zip(rows,v,strict=True):
            y=ids(r["prompt"]+" "+r["expected"])
            if y[:len(i)]!=i or y[len(i)]!=options[r["slot"]]:
                raise ValueError("token boundary mismatch")
        if max(map(len,v))>cfg.model.max_seq_len:
            raise ValueError("context overflow")
        return (torch.tensor([i+[0]*(max(map(len,v))-len(i)) for i in v],device=device),
                torch.tensor([len(i)-1 for i in v],device=device))
    seed,dev=pool["seed"],pool["development"]
    x,l=tensor(seed)
    z,m=tensor(dev)
    options_tensor=torch.tensor(options,device=device)
    def logits(model,u,v):
        return model(u)[torch.arange(len(u),device=device),v].float()
    @torch.no_grad()
    def trace(model,u,v):
        model.eval()
        parts=[]
        for i in range(0,len(u),16):
            lg=logits(model,u[i:i+16],v[i:i+16])
            probs=lg[:,options_tensor].softmax(-1)
            parts.extend(zip(probs.cpu().tolist(),lg.argmax(-1).cpu().tolist(),strict=True))
        return [(max(range(3),key=lambda i:p[i]),p,argmax) for p,argmax in parts]
    panel_path=out/"generation-panel.json"
    dump(panel_path,dict(schema_version=1,name="nasa-feedback-development",
        max_new_tokens=16,items=[dict(id=r["id"],kind="text",
        category="absent" if r["slot"]==2 else "supported",prompt=r["prompt"],accepted=[r["expected"]]) for r in dev]))
    panel,digest=read_answers(panel_path)
    def strict(loaded,label):
        result=score_answers(loaded,panel,digest)
        if label != "baseline":
            result["evaluated_weights_sha256"]=sha(out/f"{label}-round-4.safetensors")
            result["scope"]="original decode using adapted weights; native run identity names the parent"
        dump(out/f"{label}-native-answers.json",result)
    btrace=trace(base.model,z,m)
    baseline=stats(dev,[r[0] for r in btrace])
    dump(out/"protocol.json",dict(parent_checkpoint=str(ckpt.name),parent_weights_sha256=sha(ckpt/"weights-00001.safetensors"),
        tokenizer_sha256=sha(runs/a.tag/"tokenizer.json"),tag=a.tag,base_identity=base.identity,baseline=baseline,
        train=len(seed),eval=len(dev),rounds=4,epochs=2,batch=16,lr=0.0001,options=options,refresh="one quarter, rotating whole hosts",
        training="full-vocabulary first-token CE; reset optimizer only at initial branch",
        torch=torch.__version__,device=str(torch.xpu.get_device_properties(device))))
    dump(out/"baseline-choice.json",btrace)
    print("BASELINE",baseline,flush=True)
    # The unmodified decoder is scored as a separate endpoint, never used to train.
    strict(base,"baseline")
    for arm in ("closed","refreshed"):
        loaded=load()
        model=loaded.model
        opt=torch.optim.AdamW(model.parameters(),lr=0.0001,betas=(.9,.95),weight_decay=.1)
        last=[r[0] for r in btrace]
        for rnd in range(4):
            start=time.monotonic()
            choices=trace(model,x,l)
            before=[r[0] for r in choices]
            anchored=[int(r["id"].split("-")[0])%4==rnd for r in seed]
            labels=[r["slot"] if arm=="refreshed" and h else lb for r,h,lb in zip(seed,anchored,before,strict=True)]
            targets=options_tensor[torch.tensor(labels,device=device)]
            schedule=[]
            loss_cut=[]
            model.train()
            for epoch in range(2):
                inds=list(range(len(x)))
                random.Random(719+100*rnd+epoch).shuffle(inds)
                schedule.append(inds)
                for k in range(0,len(inds),16):
                    ix=inds[k:k+16]
                    opt.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(logits(model,x[ix],l[ix]),targets[ix])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    opt.step()
                    loss_cut.append(float(loss.detach()))
            current=trace(model,z,m)
            pred=[r[0] for r in current]
            row=dict(arm=arm,round=rnd+1,seed_choices=choices,seed_labels=labels,
                refresh_candidates=anchored,seed_self_truth=stats(seed,before),seed_training_truth=stats(seed,labels),
                order=schedule,loss=loss_cut,dev_choices=current,dev=stats(dev,pred),
                wrong_to_right=sum(o!=y and n==y for o,n,y in zip(last,pred,expected,strict=True)),
                right_to_wrong=sum(o==y and n!=y for o,n,y in zip(last,pred,expected,strict=True)),
                elapsed=time.monotonic()-start)
            dump(out/f"{arm}-round-{rnd+1}.json",row)
            path=out/f"{arm}-round-{rnd+1}.safetensors"
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},path)
            (out/f"{arm}-round-{rnd+1}.sha256").write_text(sha(path)+"  "+path.name+"\n")
            last=pred
            print("ROUND",arm,rnd+1,row["dev"],"corrected labels",sum(j!=k for j,k in zip(before,labels)),flush=True)
        strict(loaded,arm)
        del loaded, model, opt
    (out/"complete").write_text("complete\n")

if __name__=="__main__":
    main()
