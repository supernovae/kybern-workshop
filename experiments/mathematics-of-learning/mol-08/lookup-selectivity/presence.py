import ast,json,re,sys
from pathlib import Path
from tokenizers import Tokenizer

src,tok,out=map(Path,sys.argv[1:])
d=json.loads(src.read_text())
t=Tokenizer.from_file(str(tok))
def enc(s): return t.encode(s,add_special_tokens=False).ids
rows={}
for item in d["items"]:
    g,tag=item["id"].split("/")
    if int(g)%2 and tag in {"hidden","sham_a","sham_b"}:
        rows.setdefault(g,{})[tag]=item
selected=[]
for g,items in rows.items():
    a,b=map(ast.literal_eval,items["hidden"]["candidates"])
    k=int(re.search(r"# Given index ([0-3]),",items["hidden"]["prefix"])[1])
    v=ast.literal_eval(items["sham_a"]["prefix"].splitlines()[0].split(" = ",1)[1])
    j=v.index("?_?")
    x,y=(i for i in range(4) if i not in (k,j))
    if int(g)%4==3:
        a,b=b,a
    group=[]
    for tag,item in items.items():
        line,rest=item["prefix"].split("\n",1)
        name,raw=line.split(" = ",1)
        v=ast.literal_eval(raw)
        v[x],v[y]=a,b
        ctx=name+" = "+repr(v)+"\n"+rest
        assert (v[k]=="?_?")== (tag=="hidden")
        assert a in v and b in v
        if tag!="hidden": assert repr(v[k])==item["answer"]
        group.append(dict(item,prefix=ctx))
    if len({len(enc(i["prefix"])) for i in group})==1 and all(
        len(enc(i["prefix"]))==len(enc(items[i["category"]]["prefix"])) for i in group
    ):
        selected.extend(group)
assert len(selected)>=3*24
out.write_text(json.dumps(dict(d,name="lookup-selectivity-candidates-visible",items=selected),sort_keys=True)+"\n")
print("Matched check groups:",len(selected)//3)
