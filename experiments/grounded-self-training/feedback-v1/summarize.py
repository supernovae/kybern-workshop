"""Audit matched budgets and summarize the already-declared NASA dev cohort."""
import json
from collections import Counter
from pathlib import Path
import sys
p=Path(sys.argv[1])
read=lambda n:json.loads((p/n).read_text())
def exact(which):
    d=read(f"{which}-native-answers.json")
    return {r["id"]:r for r in d["answers"]["items"]} if "answers" in d else {r["id"]:r for r in d["items"]}
plan=read("protocol.json")
panels=read("panels.json")
print("plan",plan["baseline"])
for rnd in range(1,5):
    c,r=(read(f"{arm}-round-{rnd}.json") for arm in ("closed","refreshed"))
    assert c["order"]==r["order"]
    for inds in c["order"]:
        assert sorted(inds)==list(range(plan["train"]))
    assert len(c["loss"])==len(r["loss"])==48
    assert c["refresh_candidates"]==r["refresh_candidates"]
    assert sum(r["refresh_candidates"])==96
    if rnd==1:
        assert c["seed_choices"]==r["seed_choices"]
    for a in (c,r):
        assert all(lb==(q["slot"] if a["arm"]=="refreshed" and marked else pred[0])
                   for marked,q,pred,lb in zip(a["refresh_candidates"],panels["seed"],a["seed_choices"],a["seed_labels"],strict=True))
        print(a["arm"],rnd,"eval",a["dev"],"labels from correct",a["seed_training_truth"]["correct"],
              "teacher correct",a["seed_self_truth"]["correct"],"updates",len(a["loss"]))
for which in ("baseline","closed","refreshed"):
    items=exact(which)
    groups={}
    for r in panels["development"]:
        it=items[r["id"]]
        assert it["expected"]==[r["expected"]] if "expected" in it else True
        groups.setdefault(r["host"],[]).append(bool(it["correct"]))
    print("native",which,"correct",sum(sum(v) for v in groups.values()),"full",sum(all(v) for v in groups.values()))
