import hashlib, json, math, statistics, sys
from pathlib import Path

root=Path(sys.argv[1])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(seed):
    f=root/f"eval-{seed}.json"
    data=json.loads(f.read_text())
    old=json.loads(Path(sys.argv[2]).read_text())["seeds"][str(seed)]
    assert set(data["identity"]) >= {"checkpoint_sha256"}
    assert data["identity"]["checkpoint_sha256"]==old["identity"]["checkpoint_sha256"]
    assert data["ranking"]["sha256"]==sha(root/"ranking.json")
    rows={}
    for r in data["ranking"]["items"]:
        n,tag=r["id"].split("/")
        scores=list(r["scores"].values())
        assert len(scores)==2 and all(map(math.isfinite,scores))
        rows.setdefault(int(n),{})[tag]=(abs(scores[0]-scores[1]),r["credit"]==1,max(scores))
    assert set(rows)==set(range(96))
    return data,rows

summary={}
for seed in (43,47):
    data,rows=load(seed)
    tags=("base","target","sham_a","sham_b")
    even=[r for n,r in rows.items() if n%2==0]
    odd=[r for n,r in rows.items() if n%2]
    record={}
    for key,idx in (("margin",0),("max_logprob",2)):
        cal=sorted((r[t][idx] for r in even for t in tags),reverse=True)
        threshold=cal[math.ceil(.90*len(cal))-1]
        kept=[r[t] for r in odd for t in tags if r[t][idx]>=threshold]
        sham=[r[t] for r in odd for t in tags[2:]]
        unknown=[r["hidden"] for r in odd]
        record[key]=dict(threshold=threshold,calibration_total=len(cal),known_total=len(odd)*len(tags),
            known_accepted=len(kept),known_wrong=sum(not v[1] for v in kept),
            hidden_total=len(unknown),hidden_rejected=sum(v[idx]<threshold for v in unknown),
            sham_total=len(sham),sham_rejected=sum(v[idx]<threshold for v in sham),
            hidden_below_both_shams=sum(r["hidden"][idx]<min(r[t][idx] for t in tags[2:]) for r in odd),
            medians={t:statistics.median(r[t][idx] for r in odd) for t in (*tags,"hidden")})
    record.update(complete_pairs=sum(r["base"][1] and r["target"][1] for r in odd),
        sham_pairs=sum(r["sham_a"][1] and r["sham_b"][1] for r in odd),check_groups=len(odd),
        identity={k:data["identity"][k] for k in ("checkpoint_sha256","run_id")},result_sha256=sha(root/f"eval-{seed}.json"))
    summary[str(seed)]=record
print(json.dumps(dict(panel_sha256=sha(root/"ranking.json"),seeds=summary),indent=2,sort_keys=True))
