import ast, hashlib, json, re, sys
from pathlib import Path
from tokenizers import Tokenizer

source, tokenizer, output = map(Path, sys.argv[1:4])
assert hashlib.sha256(source.read_bytes()).hexdigest() == "15a976779f270e9ea9c2a5eaa2360978a3c4929259b08f8894bb67a19d823908"
t = Tokenizer.from_file(str(tokenizer))
def ids(s):
    return t.encode(s, add_special_tokens=False).ids

records = {i["id"]: i for i in json.loads(source.read_text())["items"]}
def build(marker):
    rows = []
    for n in range(96):
        a,b,near = [records[f"{n}/{c}"] for c in ("base","target","near")]
        p,q = a["prompt"], b["prompt"]
        line, rest = p.split("\n",1)
        name, values = line.split(" = ",1)
        xs = ast.literal_eval(values)
        ys = ast.literal_eval(q.split("\n",1)[0].split(" = ",1)[1])
        ns = ast.literal_eval(near["prompt"].split("\n",1)[0].split(" = ",1)[1])
        k = int(re.search(r"# Given index ([0-3]),", p)[1])
        diff = [j for j in range(4) if xs[j] != ns[j]]
        assert len(diff)==1 and diff[0]!=k
        j=diff[0]
        assert [i for i in range(4) if xs[i]!=ys[i]]==[k]
        assert all(marker not in v for v in (xs,ys)) and q.split("\n",1)[1]==rest
        def render(v, at):
            w=v.copy()
            w[at]=marker
            return name+" = "+repr(w)+"\n"+rest
        hidden=render(xs,k)
        assert hidden==render(ys,k)
        cases=[("base",p,xs[k]),("target",q,ys[k]),("sham_a",render(xs,j),xs[k]),("sham_b",render(ys,j),ys[k]),("hidden",hidden,xs[k])]
        choices=sorted([repr(xs[k]),repr(ys[k])])
        starts={len(ids(x)) for _,x,_ in cases}
        tails=[]
        for _,x,_ in cases:
            prefix=ids(x)
            for c in choices:
                both=ids(x+" "+c)
                if both[:len(prefix)]!=prefix: break
                tails.append(tuple(both[len(prefix):]))
        if len(starts)!=1 or len(tails)!=10 or len({len(c) for c in tails})!=1 or len(set(tails))!=2 or not all(tails):
            continue
        for tag, context, answer in cases:
            rows.append(dict(id=f"{n}/{tag}",category=tag,prefix=context,candidates=choices,answer=repr(answer)))
    return rows

markers=["?_?","x_x","0_0","9_9","~_~"]
panels=[build(m) for m in markers]
index=max(range(len(markers)),key=lambda i:len(panels[i]))
rows=panels[index]
assert len(rows)>=5*48
print(dict(marker=markers[index], eligible={m:len(p)//5 for m,p in zip(markers,panels)}, splits={p:sum(int(r["id"].split("/")[0])%2==p for r in rows)//5 for p in (0,1)}))
output.write_text(json.dumps(dict(schema_version=1,name="lookup-evidence-sufficiency",items=rows),sort_keys=True)+"\n")
