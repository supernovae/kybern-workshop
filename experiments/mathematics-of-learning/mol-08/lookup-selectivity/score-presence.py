import ast, hashlib, json, math, re, sys
from pathlib import Path

root=Path(sys.argv[1])
pres=root/"presence.json"
panel=json.loads(pres.read_text())
sha=hashlib.sha256(pres.read_bytes()).hexdigest()
expected=json.loads(Path(sys.argv[2]).read_text())
for item in panel["items"]:
    q=item["prefix"]
    v=ast.literal_eval(q.splitlines()[0].split(" = ",1)[1])
    k=int(re.search(r"# Given index ([0-3]),",q)[1])
    assert all(ast.literal_eval(c) in v for c in item["candidates"])
    assert (v[k]=="?_?")== (item["category"]=="hidden")
    assert item["category"]=="hidden" or repr(v[k])==item["answer"]
out={}
for seed in ("43","47"):
    r=expected["seeds"][seed]
    path=root/f"presence-eval-{seed}.json"
    x=json.loads(path.read_text())
    assert x["identity"]["checkpoint_sha256"]==r["identity"]["checkpoint_sha256"]
    assert x["ranking"]["sha256"]==sha
    threshold=r["margin"]["threshold"]
    groups={}
    absolute={}
    for i in x["ranking"]["items"]:
        n,tag=i["id"].split("/")
        s=list(i["scores"].values())
        assert len(s)==2 and all(map(math.isfinite,s))
        absolute.setdefault(n,{})[tag]=max(s),i["credit"]==1
        groups.setdefault(n,{})[tag]=abs(s[0]-s[1]),i["credit"]==1
    assert set(i["id"] for i in panel["items"])=={f"{g}/{t}" for g,v in groups.items() for t in v}
    use=[v for g in groups.values() for t,v in g.items() if t!="hidden" and v[0]>=threshold]
    out[seed]=dict(groups=len(groups),
        sham_pairs=sum(g["sham_a"][1] and g["sham_b"][1] for g in groups.values()),
        known_total=2*len(groups),known_accepted=len(use),known_wrong=sum(not v[1] for v in use),
        hidden_total=len(groups),hidden_rejected=sum(g["hidden"][0]<threshold for g in groups.values()),
        hidden_below_both_shams=sum(g["hidden"][0]<min(g["sham_a"][0],g["sham_b"][0]) for g in groups.values()),
        result_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    alt=r["max_logprob"]["threshold"]
    kept=[v for g in absolute.values() for t,v in g.items() if t!="hidden" and v[0]>=alt]
    out[seed]["secondary_max_logprob"]={
        "known_accepted":len(kept), "known_wrong":sum(not q[1] for q in kept),
        "hidden_rejected":sum(g["hidden"][0]<alt for g in absolute.values())}
print(json.dumps(dict(panel_sha256=sha,seeds=out),indent=2,sort_keys=True))
