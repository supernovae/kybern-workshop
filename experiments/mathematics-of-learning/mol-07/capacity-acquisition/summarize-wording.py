"""Summarize wording runs after their native evaluation and verification."""
import hashlib, json
from pathlib import Path
from summarize import score

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()

w = Path("work")
arms = ("repetition", "coverage")
splits = ("development", "confirmation")
steps = (256,512,1024)
out = {"input_audit":load(w/"input-audit.json"), "arms":{}}
starts = []
for arm in arms:
    loc = w/arm
    weights, = (w/"runs"/f"capacity-wording-{arm}-43"/"checkpoints").glob("step_00000000_*/*.safetensors")
    starts.append(sha(weights))
    dst = out["arms"][arm] = {"train_invocation_seconds":float((loc/"train-wall-seconds.txt").read_text()),
                            "initial_weights_sha256":starts[-1],
                            "training_declarations_sha256":sha(w/"panels"/f"{arm}.decisions.jsonl")}
    for split in splits:
        p=w/"panels"/f"{split}.decisions.jsonl"
        rows={r["id"]:r for r in map(json.loads,p.read_text(encoding="utf-8").splitlines())}
        dst[split+"_sha256"] = sha(p)
        dst[split] = []
        for step in steps:
            ver=load(loc/f"verify-{step}.json")
            assert ver["valid"] and ver["resume_level"]=="full"
            native=load(loc/f"{split}-{step}.json")
            s=score(native,rows)
            assert s["supervised_targets"]==step*128 and s["step"]==step
            s["checkpoint_verified"]=True
            assert native["identity"]["training_runtime"]["backend"]=="xpu"
            dst["source_identity_sha256"]=native["identity"]["source_identity_sha256"]
            dst["tokenizer_sha256"]=native["identity"]["tokenizer_sha256"]
            dst[split].append(s)
assert starts[0]==starts[1]
assert len({out["arms"][a]["source_identity_sha256"] for a in arms})==1
assert len({out["arms"][a]["tokenizer_sha256"] for a in arms})==1
print(json.dumps(out,indent=2))
