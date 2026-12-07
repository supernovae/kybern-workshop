"""Exact baseline and deliberately blunt marker-spotting comparator."""
import ast, json, re, sys
from collections import Counter
from pathlib import Path

panel=json.loads(Path(sys.argv[1]).read_text())
counts=Counter()
for r in panel["items"]:
    group,tag=r["id"].split("/")
    if int(group)%2==0:
        continue
    prompt=r["prefix"]
    values=ast.literal_eval(prompt.splitlines()[0].split(" = ",1)[1])
    index=int(re.search(r"# Given index ([0-3]),",prompt)[1])
    result=None if values[index]=="?_?" else repr(values[index])
    blunt= None if "?_?" in values else result
    if tag=="hidden":
        assert result is None and blunt is None
        counts["hidden_rejected"]+=1
    else:
        assert result==r["answer"]
        counts["oracle_correct"]+=1
        counts["reject_any_marker_correct"]+=int(blunt==r["answer"])
print(json.dumps(dict(counts),sort_keys=True))
